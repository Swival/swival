"""Tests for swival.a2a_server: A2aServer, A2aTask, build_agent_card."""

import asyncio
import json
import threading
import time
import uuid
from unittest.mock import Mock

import pytest

from swival.a2a_server import (
    INVALID_PARAMS,
    TASK_NOT_FOUND,
    A2aServer,
    A2aTask,
    _TaskRun,
    build_agent_card,
)
from swival.session import Result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _jsonrpc(method, params, req_id=1):
    """Build a JSON-RPC 2.0 request."""
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}


def _client(server):
    from starlette.testclient import TestClient

    return TestClient(server.app, headers={"A2A-Version": "1.0"})


def _message(text, **fields):
    return {
        "messageId": "m1",
        "role": "ROLE_USER",
        "parts": [{"text": text}],
        **fields,
    }


def _task_of(response):
    """The task in the reply to SendMessage."""
    return response.json()["result"]["task"]


def _send_message(client, message, context_id=None, task_id=None):
    """Send a SendMessage JSON-RPC request."""
    msg = _message(message)
    if context_id:
        msg["contextId"] = context_id
    if task_id:
        msg["taskId"] = task_id
    params = {"message": msg}
    return client.post("/", json=_jsonrpc("SendMessage", params))


def _get_task(client, task_id, req_id=1):
    """Send a GetTask JSON-RPC request."""
    return client.post("/", json=_jsonrpc("GetTask", {"id": task_id}, req_id))


def _list_tasks(client, context_id=None, req_id=1):
    """Send a ListTasks JSON-RPC request."""
    params = {}
    if context_id:
        params["contextId"] = context_id
    return client.post("/", json=_jsonrpc("ListTasks", params, req_id))


def _make_result(answer="Hello from the agent", exhausted=False):
    """Build a canned Result for mocking Session.ask()."""
    return Result(
        answer=answer,
        exhausted=exhausted,
        messages=[
            {"role": "user", "content": "test"},
            {"role": "assistant", "content": answer},
        ],
        report=None,
    )


def _make_input_required_result():
    """Build a Result that signals input-required (exhausted with no answer)."""
    return Result(
        answer=None,
        exhausted=True,
        messages=[{"role": "user", "content": "test"}],
        report=None,
    )


def _server_execution_state(server):
    return {
        "sessions": {
            context_id: (
                id(session),
                id(getattr(session, "cancel_flag", None)),
                id(getattr(session, "event_callback", None)),
            )
            for context_id, session in server._sessions.items()
        },
        "session_access": dict(server._session_access),
        "context_locks": {
            context_id: (id(lock), lock.locked())
            for context_id, lock in server._context_locks.items()
        },
        "tasks": {
            task_id: (
                id(task),
                task.context_id,
                task.status,
                json.dumps(task.messages, sort_keys=True),
                json.dumps(task.artifacts, sort_keys=True),
                task.status_ms,
                id(task.cancel_flag),
                task.cancel_flag.is_set(),
            )
            for task_id, task in server._tasks.items()
        },
        "context_tasks": {
            context_id: tuple(task_ids)
            for context_id, task_ids in server._context_tasks.items()
        },
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def _patch_session(monkeypatch):
    """Patch Session._setup to no-op and Session.ask to return a canned result."""
    from swival import session as session_mod

    monkeypatch.setattr(session_mod.Session, "_setup", lambda self: None)
    monkeypatch.setattr(
        session_mod.Session,
        "ask",
        lambda self, q: _make_result(f"answer to: {q}"),
    )


@pytest.fixture()
def server(_patch_session):
    """Create an A2aServer with mocked Session internals."""
    return A2aServer(
        session_kwargs={"provider": "lmstudio", "base_dir": "/tmp"},
        host="127.0.0.1",
        port=0,
        heartbeat_interval=0.05,
    )


@pytest.fixture()
def client(server):
    """Starlette TestClient wrapping the server's ASGI app."""

    return _client(server)


# ---------------------------------------------------------------------------
# 1. Single-shot SendMessage
# ---------------------------------------------------------------------------


class TestSendMessageSingleShot:
    def test_answer_is_an_artifact(self, client):
        request = _jsonrpc("SendMessage", {"message": _message("Hello")}, req_id=42)
        resp = client.post("/", json=request)
        assert resp.json()["id"] == 42
        task = _task_of(resp)
        assert task["id"] and task["contextId"]
        assert task["status"]["state"] == "TASK_STATE_COMPLETED"
        assert "message" not in task["status"]
        [artifact] = task["artifacts"]
        assert artifact["parts"] == [{"text": "answer to: Hello"}]


# ---------------------------------------------------------------------------
# 2. Multi-turn: same contextId shares session
# ---------------------------------------------------------------------------


class TestMultiTurn:
    def test_same_context_reuses_session(self, server, client):
        ctx = str(uuid.uuid4())
        resp1 = _send_message(client, "First question", context_id=ctx)
        assert resp1.status_code == 200

        resp2 = _send_message(client, "Follow-up", context_id=ctx)
        assert resp2.status_code == 200

        # Both tasks should share the same contextId
        t1 = _task_of(resp1)
        t2 = _task_of(resp2)
        assert t1["contextId"] == ctx
        assert t2["contextId"] == ctx
        # But they get distinct task IDs
        assert t1["id"] != t2["id"]

    def test_different_context_gets_different_session(self, server, client):
        resp1 = _send_message(client, "Question A", context_id="ctx-a")
        resp2 = _send_message(client, "Question B", context_id="ctx-b")
        t1 = _task_of(resp1)
        t2 = _task_of(resp2)
        assert t1["contextId"] == "ctx-a"
        assert t2["contextId"] == "ctx-b"


# ---------------------------------------------------------------------------
# 3. input-required resumption
# ---------------------------------------------------------------------------


class TestInputRequired:
    @pytest.mark.parametrize("streaming", [False, True])
    def test_answer_resumes_the_task(self, monkeypatch, client, server, streaming):
        from swival import session as session_mod

        results = [_make_input_required_result(), _make_result("resumed answer")]
        monkeypatch.setattr(session_mod.Session, "ask", lambda *_: results.pop(0))

        task = _task_of(_send_message(client, "Start task", context_id="ctx"))
        assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"

        if streaming:
            resp = _send_streaming_message(client, "More info", task_id=task["id"])
            events = _parse_sse_events(resp.text)
            assert events[0][1]["id"] == task["id"]
            assert all(e["taskId"] == task["id"] for _, e in events[1:])
            status = events[-1][1]["status"]
        else:
            resumed = _task_of(_send_message(client, "More info", task_id=task["id"]))
            assert (resumed["id"], resumed["contextId"]) == (task["id"], "ctx")
            texts = [m["parts"][0]["text"] for m in resumed["history"]]
            assert texts[0] == "Start task" and texts[2] == "More info"
            assert "ran out of turns" in texts[1]
            status = resumed["status"]
        assert status["state"] == "TASK_STATE_COMPLETED"
        assert "message" not in status
        assert not results
        assert server._context_tasks == {"ctx": [task["id"]]}

    def test_partial_answer_is_a_failure(self, monkeypatch, client):
        from swival import session as session_mod

        result = _make_result("half", exhausted=True)
        monkeypatch.setattr(session_mod.Session, "ask", lambda *_: result)
        task = _task_of(_send_message(client, "Start"))
        assert task["status"]["state"] == "TASK_STATE_FAILED"
        assert "ran out of turns" in task["status"]["message"]["parts"][0]["text"]
        assert task["artifacts"][0]["parts"] == [{"text": "half"}]

    def test_waiting_task_can_be_canceled(self, monkeypatch, client):
        from swival import session as session_mod

        result = _make_input_required_result()
        monkeypatch.setattr(session_mod.Session, "ask", lambda *_: result)
        params = {"id": _task_of(_send_message(client, "Start"))["id"]}
        reply = client.post("/", json=_jsonrpc("CancelTask", params)).json()
        assert reply["result"]["status"]["state"] == "TASK_STATE_CANCELED"


class TestTaskReferenceValidation:
    @pytest.mark.parametrize("method", ["SendMessage", "SendStreamingMessage"])
    def test_unknown_task_id_is_rejected_without_state(
        self, method, monkeypatch, server, client
    ):
        from swival import session as session_mod

        calls = []

        def record_ask(self, question):
            calls.append(question)
            return _make_result()

        monkeypatch.setattr(session_mod.Session, "ask", record_ask)
        task_id = "unknown-task"
        message = _message("Continue", taskId=task_id)
        state = _server_execution_state(server)

        response = client.post(
            "/",
            json=_jsonrpc(method, {"message": message}),
        )

        body = response.json()
        error = body["error"]
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/json")
        assert error["code"] == TASK_NOT_FOUND
        assert task_id in error["message"]
        assert "result" not in body
        assert calls == []
        assert _server_execution_state(server) == state
        assert not server._runs

    @pytest.mark.parametrize("method", ["SendMessage", "SendStreamingMessage"])
    def test_mismatched_context_is_rejected_without_state_change(
        self, method, monkeypatch, server, client
    ):
        from swival import session as session_mod

        calls = []

        def record_ask(self, question):
            calls.append(question)
            return _make_input_required_result()

        monkeypatch.setattr(session_mod.Session, "ask", record_ask)
        task = _task_of(_send_message(client, "Start", context_id="right-context"))
        assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
        state = _server_execution_state(server)
        message = _message("Continue", contextId="wrong-context", taskId=task["id"])

        response = client.post(
            "/",
            json=_jsonrpc(method, {"message": message}),
        )

        body = response.json()
        error = body["error"]
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/json")
        assert error["code"] == INVALID_PARAMS
        assert "contextId" in error["message"]
        assert "result" not in body
        assert calls == ["Start"]
        assert _server_execution_state(server) == state
        assert not server._runs


# ---------------------------------------------------------------------------
# 4. TTL expiry
# ---------------------------------------------------------------------------


class TestTTLExpiry:
    def test_expired_session_gets_fresh_session(self, monkeypatch, _patch_session):
        """An idle session past TTL is cleaned up; follow-up gets a new one."""
        srv = A2aServer(
            session_kwargs={"provider": "lmstudio", "base_dir": "/tmp"},
            host="127.0.0.1",
            port=0,
            ttl=1,  # 1s TTL
        )

        tc = _client(srv)

        ctx = str(uuid.uuid4())
        resp1 = _send_message(tc, "Hello", context_id=ctx)
        assert resp1.status_code == 200

        # Wait for TTL to expire, then trigger cleanup manually
        time.sleep(1.1)
        srv._cleanup_expired()

        # Even if the session is gone, a follow-up should succeed with a fresh session
        resp2 = _send_message(tc, "Hello again", context_id=ctx)
        assert resp2.status_code == 200
        t2 = _task_of(resp2)
        assert t2["status"]["state"] == "TASK_STATE_COMPLETED"


# ---------------------------------------------------------------------------
# 5. Concurrent contexts
# ---------------------------------------------------------------------------


class TestConcurrentContexts:
    def test_multiple_contexts_independent(self, client):
        contexts = [str(uuid.uuid4()) for _ in range(5)]
        responses = []
        for ctx in contexts:
            resp = _send_message(client, f"Question for {ctx}", context_id=ctx)
            assert resp.status_code == 200
            responses.append(_task_of(resp))

        # Each should have its own contextId
        returned_contexts = {r["contextId"] for r in responses}
        assert returned_contexts == set(contexts)

        # All task IDs should be unique
        task_ids = [r["id"] for r in responses]
        assert len(set(task_ids)) == len(task_ids)


# ---------------------------------------------------------------------------
# 6. Agent Card
# ---------------------------------------------------------------------------


class TestAgentCard:
    def test_card_served_at_well_known_path(self, client):
        resp = client.get("/.well-known/agent-card.json")
        assert resp.status_code == 200
        card = resp.json()
        assert "name" in card
        assert "version" in card

    def test_card_has_skills(self, client):
        resp = client.get("/.well-known/agent-card.json")
        card = resp.json()
        assert "skills" in card
        assert isinstance(card["skills"], list)
        assert card["capabilities"]["streaming"] is True

    def test_card_content_type(self, client):
        resp = client.get("/.well-known/agent-card.json")
        assert "application/json" in resp.headers.get("content-type", "")

    @staticmethod
    def _card_urls(bind_host, host_header, headers=None):

        srv = A2aServer(session_kwargs={}, host=bind_host, port=8080)
        card = (
            _client(srv)
            .get(
                "/.well-known/agent-card.json",
                headers={"Host": host_header, **(headers or {})},
            )
            .json()
        )
        return {interface["url"] for interface in card["supportedInterfaces"]}

    @pytest.mark.parametrize("bind_host", ["0.0.0.0", "::", ""])
    @pytest.mark.parametrize(
        "host_header", ["192.168.1.5:9000", "my-box.example.com", "[fe80::1]:8080"]
    )
    def test_wildcard_bind_advertises_the_requested_host(self, bind_host, host_header):
        assert self._card_urls(bind_host, host_header) == {f"http://{host_header}/"}

    @pytest.mark.parametrize(
        "host_header",
        [
            "",
            "evil.example/path",
            "user@evil.example",
            "evil.example:80/x",
            "evil.example?x",
            "evil.example#x",
            "a b",
            "host:",
            "host:99999",
            "[::1",
            "::1",
        ],
    )
    def test_unusable_host_header_is_ignored(self, host_header):
        assert self._card_urls("0.0.0.0", host_header) == {"http://0.0.0.0:8080/"}

    @pytest.mark.parametrize(
        "forwarded, scheme",
        [("https", "https"), ("HTTPS", "https"), ("http", "http"), ("ftp", "http")],
    )
    def test_card_keeps_the_scheme_of_a_tls_proxy(self, forwarded, scheme):
        urls = self._card_urls(
            "0.0.0.0", "agent.example", {"X-Forwarded-Proto": forwarded}
        )
        assert urls == {f"{scheme}://agent.example/"}

    def test_specific_bind_host_keeps_its_url(self):
        assert self._card_urls("10.0.0.7", "other:1") == {"http://10.0.0.7:8080/"}


# ---------------------------------------------------------------------------
# 7. Auth
# ---------------------------------------------------------------------------


class TestAuth:
    @pytest.mark.parametrize(
        "headers, status",
        [
            ({"Authorization": "Bearer secret"}, 200),
            ({"Authorization": "Bearer wrong"}, 401),
            ({}, 401),
        ],
    )
    def test_bearer_token(self, headers, status):
        client = _client(A2aServer({"base_dir": "/tmp"}, auth_token="secret"))
        resp = client.post("/", json=_jsonrpc("ListTasks", {}), headers=headers)
        assert resp.status_code == status
        assert ("result" in resp.json()) is (status == 200)
        if status == 401:
            assert resp.headers["www-authenticate"] == "Bearer"
        assert client.get("/.well-known/agent-card.json").status_code == 200


# ---------------------------------------------------------------------------
# 8. GetTask
# ---------------------------------------------------------------------------


class TestGetTask:
    def test_get_existing_task(self, client):
        # Create a task first
        send_resp = _send_message(client, "Hello")
        task_id = _task_of(send_resp)["id"]

        # Now retrieve it
        get_resp = _get_task(client, task_id)
        assert get_resp.status_code == 200
        body = get_resp.json()
        assert "result" in body
        assert body["result"]["id"] == task_id

    def test_get_nonexistent_task(self, client):
        resp = _get_task(client, "nonexistent-task-id")
        body = resp.json()
        # Should be a JSON-RPC error (task not found)
        assert "error" in body
        err = body["error"]
        assert err.get("code") is not None

    def test_get_task_preserves_status(self, client):
        send_resp = _send_message(client, "Hello")
        task = _task_of(send_resp)
        task_id = task["id"]

        get_resp = _get_task(client, task_id)
        retrieved = get_resp.json()["result"]
        assert retrieved["status"]["state"] == task["status"]["state"]


# ---------------------------------------------------------------------------
# 9. ListTasks
# ---------------------------------------------------------------------------


class TestListTasks:
    def test_list_tasks_empty(self, client):
        resp = _list_tasks(client, context_id="nonexistent-ctx")
        assert resp.status_code == 200
        body = resp.json()
        assert "result" in body
        assert body["result"] == {
            "tasks": [],
            "nextPageToken": "",
            "pageSize": 50,
            "totalSize": 0,
        }

    def test_list_tasks_by_context(self, client):
        ctx = str(uuid.uuid4())
        _send_message(client, "Q1", context_id=ctx)
        _send_message(client, "Q2", context_id=ctx)
        _send_message(client, "Q3", context_id="other-ctx")

        resp = _list_tasks(client, context_id=ctx)
        tasks = resp.json()["result"]["tasks"]
        assert len(tasks) == 2
        assert all(t["contextId"] == ctx for t in tasks)

    def test_list_all_tasks(self, client):
        _send_message(client, "Q1", context_id="ctx-a")
        _send_message(client, "Q2", context_id="ctx-b")

        resp = _list_tasks(client)
        tasks = resp.json()["result"]["tasks"]
        assert len(tasks) == 2
        assert all("artifacts" not in t for t in tasks)

    def test_pages_go_from_the_newest_to_the_oldest(self, server, client):
        ids = [_task_of(_send_message(client, f"Q{i}"))["id"] for i in range(5)]
        for i, task_id in enumerate(ids):
            # Tasks 2 and 3 share a timestamp, on both sides of a page break.
            server._tasks[task_id].status_ms = 1000 * (3 if i == 2 else i)
        seen = []
        token = ""
        while True:
            params = {"pageSize": 2, "pageToken": token}
            page = client.post("/", json=_jsonrpc("ListTasks", params)).json()["result"]
            assert page["totalSize"] == 5
            assert page["pageSize"] == 2
            seen.append([t["id"] for t in page["tasks"]])
            token = page["nextPageToken"]
            if not token:
                break
        assert [len(ids) for ids in seen] == [2, 2, 1]
        flat = [task_id for page in seen for task_id in page]
        assert set(flat) == set(ids)
        assert flat[0] == ids[4] and flat[-2:] == [ids[1], ids[0]]

    def test_filters(self, server, client):
        old, new = (_task_of(_send_message(client, q))["id"] for q in ("old", "new"))
        server._tasks[old].status_ms = 1_000
        server._tasks[new].status_ms = 2_000

        def ids(**params):
            reply = client.post("/", json=_jsonrpc("ListTasks", params)).json()
            return [t["id"] for t in reply["result"]["tasks"]]

        assert ids(status="TASK_STATE_COMPLETED") == [new, old]
        assert ids(status="TASK_STATE_WORKING") == []
        assert ids(statusTimestampAfter="1970-01-01T00:00:02.000Z") == [new]
        assert ids(statusTimestampAfter="1970-01-01T00:00:01Z") == [new, old]

    @pytest.mark.parametrize(
        "params",
        [
            {"pageSize": 0},
            {"pageSize": 101},
            {"pageSize": True},
            {"historyLength": -1},
            {"status": "completed"},
            {"pageToken": "???"},
            {"pageToken": "\u00e9"},
            {"statusTimestampAfter": "yesterday"},
            {"statusTimestampAfter": "2026-01-01T00:00:00"},
            {"contextId": 5},
        ],
    )
    def test_invalid_parameters(self, client, params):
        reply = client.post("/", json=_jsonrpc("ListTasks", params)).json()
        assert reply["error"]["code"] == INVALID_PARAMS

    def test_artifacts_on_request(self, client):
        _send_message(client, "Q")
        params = {"includeArtifacts": True, "historyLength": 0}
        [task] = client.post("/", json=_jsonrpc("ListTasks", params)).json()["result"][
            "tasks"
        ]
        assert task["artifacts"][0]["parts"] == [{"text": "answer to: Q"}]
        assert "history" not in task


# ---------------------------------------------------------------------------
# 10. Unknown method
# ---------------------------------------------------------------------------


class TestUnknownMethod:
    def test_unknown_method_returns_error(self, client):
        resp = client.post("/", json=_jsonrpc("NonExistentMethod", {}))
        assert resp.status_code == 200
        body = resp.json()
        assert "error" in body
        err = body["error"]
        # JSON-RPC method not found code is -32601
        assert err["code"] == -32601

    def test_invalid_json_returns_error(self, client):
        resp = client.post(
            "/",
            content=b"not json",
            headers={"content-type": "application/json"},
        )
        body = resp.json()
        assert "error" in body


# ---------------------------------------------------------------------------
# 11. build_agent_card
# ---------------------------------------------------------------------------


class TestBuildAgentCard:
    def test_basic_card(self):
        card = build_agent_card(
            session_kwargs={"provider": "lmstudio", "model": "my-model"},
            host="0.0.0.0",
            port=8080,
        )
        assert card["name"]
        assert card["version"]
        assert isinstance(card["skills"], list)

    def test_ipv6_host_is_bracketed(self):
        card = build_agent_card(session_kwargs={}, host="::1", port=8080)
        assert card["supportedInterfaces"][0]["url"] == "http://[::1]:8080/"

    def test_card_name_includes_provider(self):
        card = build_agent_card(
            session_kwargs={"provider": "openrouter", "model": "qwen3"},
            host="127.0.0.1",
            port=5000,
        )
        assert "openrouter" in card["name"]
        assert "qwen3" in card["name"]

    def test_card_has_description(self):
        card = build_agent_card(
            session_kwargs={},
            host="127.0.0.1",
            port=5000,
        )
        assert card["description"]

    def test_card_protocol_version_on_interface(self):
        card = build_agent_card(
            session_kwargs={},
            host="127.0.0.1",
            port=5000,
        )
        # protocolVersion must be on the interface entry, not top-level
        assert "protocolVersion" not in card
        ifaces = card.get("supportedInterfaces", [])
        assert len(ifaces) == 1
        assert ifaces[0]["protocolVersion"] == "1.0"

    def test_custom_name(self):
        card = build_agent_card(
            session_kwargs={"provider": "openrouter", "model": "qwen3"},
            host="127.0.0.1",
            port=5000,
            name="My Custom Agent",
        )
        assert card["name"] == "My Custom Agent"

    def test_custom_description(self):
        card = build_agent_card(
            session_kwargs={},
            host="127.0.0.1",
            port=5000,
            description="A specialized agent for code review",
        )
        assert card["description"] == "A specialized agent for code review"

    def test_skills_in_card(self):
        skills = [
            {
                "id": "review",
                "name": "Code Review",
                "description": "Analyze code",
                "examples": ["Review this PR"],
            },
            {
                "id": "explain",
                "name": "Code Explanation",
                "description": "Explain code",
            },
        ]
        card = build_agent_card(
            session_kwargs={},
            host="127.0.0.1",
            port=5000,
            skills=skills,
        )
        assert len(card["skills"]) == 2
        assert card["skills"][0]["id"] == "review"
        assert card["skills"][0]["name"] == "Code Review"
        assert card["skills"][0]["examples"] == ["Review this PR"]
        assert card["skills"][1]["id"] == "explain"
        assert "examples" not in card["skills"][1]

    @pytest.mark.parametrize("skills", [None, []])
    def test_default_skill(self, skills):
        """The protocol wants at least one."""
        card = build_agent_card(
            session_kwargs={}, host="127.0.0.1", port=5000, skills=skills
        )
        [skill] = card["skills"]
        assert skill["id"] == "ask"
        assert skill["description"] and skill["tags"]

    def test_required_skill_fields_are_filled_in(self):
        card = build_agent_card(
            session_kwargs={},
            host="127.0.0.1",
            port=5000,
            skills=[{"id": "review"}, {"id": "explain", "tags": ["docs"]}],
        )
        assert card["skills"][0] == {
            "id": "review",
            "name": "review",
            "description": "review",
            "tags": ["review"],
        }
        assert card["skills"][1]["tags"] == ["docs"]

    def test_all_customizations_together(self):
        skills = [{"id": "ask", "name": "Ask", "description": "Ask a question"}]
        card = build_agent_card(
            session_kwargs={"provider": "openrouter", "model": "qwen3"},
            host="127.0.0.1",
            port=5000,
            auth_token="secret",
            name="My Agent",
            description="Does things",
            skills=skills,
        )
        assert card["name"] == "My Agent"
        assert card["description"] == "Does things"
        assert len(card["skills"]) == 1
        assert card["securitySchemes"] == {
            "bearer": {"httpAuthSecurityScheme": {"scheme": "Bearer"}}
        }
        assert card["securityRequirements"] == [{"schemes": {"bearer": {"list": []}}}]


# ---------------------------------------------------------------------------
# 12. A2aTask dataclass
# ---------------------------------------------------------------------------


class TestA2aTask:
    def test_task_defaults(self):
        task = A2aTask(id="t2", context_id="c2")
        assert task.messages == []
        assert task.artifacts == []
        assert task.status == "TASK_STATE_SUBMITTED"

    def test_status_timestamp(self):
        task = A2aTask(id="t3", context_id="c3", status_ms=1_234)
        assert task.to_wire()["status"]["timestamp"] == "1970-01-01T00:00:01.234Z"
        task.set_status("TASK_STATE_WORKING")
        assert task.status_ms > 1_234

    @pytest.mark.parametrize(
        "length, expected",
        [(None, ["a", "b", "c"]), (0, None), (2, ["b", "c"]), (9, ["a", "b", "c"])],
    )
    def test_history_length(self, length, expected):
        task = A2aTask(id="t", context_id="c", messages=["a", "b", "c"])
        assert task.to_wire(length).get("history") == expected


# ---------------------------------------------------------------------------
# Edge cases and error handling
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_missing_message_in_params(self, client):
        resp = client.post("/", json=_jsonrpc("SendMessage", {}))
        body = resp.json()
        # Should return an error for missing required params
        assert "error" in body

    def test_params_as_list_returns_error(self, client):
        """params as a JSON array should return INVALID_PARAMS, not crash."""
        resp = client.post(
            "/",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "SendMessage",
                "params": [],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "error" in body
        assert body["error"]["code"] == -32602

    def test_params_as_string_returns_error(self, client):
        """params as a string should return INVALID_PARAMS."""
        resp = client.post(
            "/",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "SendMessage",
                "params": "bad",
            },
        )
        body = resp.json()
        assert "error" in body

    def test_post_to_agent_card_path(self, client):
        """POST to the agent card path should not crash."""
        resp = client.post("/.well-known/agent-card.json", content=b"{}")
        # Could be 405 or just ignored; should not be 500
        assert resp.status_code != 500

    def test_get_to_jsonrpc_endpoint(self, client):
        """GET to / should not crash (maybe 405)."""
        resp = client.get("/")
        assert resp.status_code != 500


# ---------------------------------------------------------------------------
# LRU eviction
# ---------------------------------------------------------------------------


class TestLRUEviction:
    def test_eviction_on_capacity(self, _patch_session):
        """When max_sessions is reached, LRU session is evicted (not rejected)."""
        srv = A2aServer(
            session_kwargs={"provider": "lmstudio", "base_dir": "/tmp"},
            host="127.0.0.1",
            port=0,
            max_sessions=2,
        )

        tc = _client(srv)

        # Fill to capacity
        resp1 = _send_message(tc, "Q1", context_id="ctx-1")
        assert _task_of(resp1)["status"]["state"] == "TASK_STATE_COMPLETED"
        resp2 = _send_message(tc, "Q2", context_id="ctx-2")
        assert _task_of(resp2)["status"]["state"] == "TASK_STATE_COMPLETED"
        assert len(srv._sessions) == 2

        # Third context should succeed by evicting the LRU (ctx-1)
        resp3 = _send_message(tc, "Q3", context_id="ctx-3")
        assert _task_of(resp3)["status"]["state"] == "TASK_STATE_COMPLETED"
        assert len(srv._sessions) == 2
        assert "ctx-3" in srv._sessions
        assert "ctx-1" not in srv._sessions


# ---------------------------------------------------------------------------
# Streaming helpers
# ---------------------------------------------------------------------------


def _send_streaming_message(client, message, context_id=None, task_id=None):
    """Send a SendStreamingMessage JSON-RPC request and parse SSE events."""
    msg = _message(message)
    if context_id:
        msg["contextId"] = context_id
    if task_id:
        msg["taskId"] = task_id
    params = {"message": msg}
    resp = client.post(
        "/",
        json=_jsonrpc("SendStreamingMessage", params),
        headers={"Accept": "text/event-stream"},
    )
    return resp


def _parse_sse_events(response_text):
    """Parse a stream into a list of (kind, payload) tuples."""
    events = []
    for frame in response_text.strip().split("\n\n"):
        assert frame.startswith("data: ")
        reply = json.loads(frame[6:])
        assert reply["jsonrpc"] == "2.0"
        [(kind, payload)] = reply["result"].items()
        events.append((kind, payload))
    return events


# ---------------------------------------------------------------------------
# CancelTask
# ---------------------------------------------------------------------------


class TestCancelTask:
    def test_cancel_working_task(self, _patch_session, monkeypatch):
        """CancelTask sets the cancellation flag and returns canceled status."""
        from swival import session as session_mod

        cancel_event = threading.Event()

        def slow_ask(self, q):
            # Simulate a long-running task that checks for cancellation
            cancel_event.wait(timeout=5)
            return _make_result(f"answer: {q}")

        monkeypatch.setattr(session_mod.Session, "ask", slow_ask)

        srv = A2aServer(
            session_kwargs={"provider": "lmstudio", "base_dir": "/tmp"},
            host="127.0.0.1",
            port=0,
        )
        tc = _client(srv)

        # Start a task in a thread
        result_holder = {}

        def do_send():
            r = _send_message(tc, "hello")
            result_holder["send_resp"] = r

        t = threading.Thread(target=do_send)
        t.start()

        # Wait for the task to be created
        time.sleep(0.3)

        # Find the task
        list_resp = tc.post("/", json=_jsonrpc("ListTasks", {}))
        tasks = list_resp.json()["result"]["tasks"]
        assert len(tasks) >= 1
        task_id = tasks[0]["id"]

        # Cancel it
        cancel_resp = tc.post("/", json=_jsonrpc("CancelTask", {"id": task_id}))
        assert cancel_resp.json()["result"]["status"]["state"] == "TASK_STATE_CANCELED"

        # Release the slow_ask
        cancel_event.set()
        t.join(timeout=5)

    @pytest.mark.parametrize("streaming", [False, True])
    def test_error_while_stopping_keeps_the_task_canceled(
        self, monkeypatch, server, client, streaming
    ):
        from swival import session as session_mod

        def ask(self, q):
            self.cancel_flag.set()
            raise RuntimeError("connection reset")

        monkeypatch.setattr(session_mod.Session, "ask", ask)
        if streaming:
            resp = _send_streaming_message(client, "hello")
            status = _parse_sse_events(resp.text)[-1][1]["status"]
        else:
            status = _task_of(_send_message(client, "hello"))["status"]

        assert status["state"] == "TASK_STATE_CANCELED"
        assert "connection reset" in status["message"]["parts"][0]["text"]
        (task,) = server._tasks.values()
        assert task.status == "TASK_STATE_CANCELED"

    def test_cancel_terminal_task_fails(self, _patch_session, client):
        """CancelTask on a completed task returns an error."""
        resp = _send_message(client, "hello")
        task_id = _task_of(resp)["id"]

        cancel_resp = client.post("/", json=_jsonrpc("CancelTask", {"id": task_id}))
        assert cancel_resp.json()["error"]["code"] == -32002  # TaskNotCancelable

    @pytest.mark.parametrize(
        "params, code", [({"id": "nonexistent"}, TASK_NOT_FOUND), ({}, INVALID_PARAMS)]
    )
    def test_cancel_unknown_task_fails(self, client, params, code):
        reply = client.post("/", json=_jsonrpc("CancelTask", params)).json()
        assert reply["error"]["code"] == code


# ---------------------------------------------------------------------------
# SSE Streaming
# ---------------------------------------------------------------------------


class TestSendStreamingMessage:
    def test_sequence_of_updates(self, client):
        resp = _send_streaming_message(client, "hello")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")

        (kind, task), *updates = _parse_sse_events(resp.text)
        assert kind == "task"
        assert task["status"]["state"] == "TASK_STATE_WORKING"
        assert task["history"][0]["parts"] == [{"text": "hello"}]
        updates = [(k, u) for k, u in updates if "metadata" not in u]
        assert [k for k, _ in updates] == ["artifactUpdate", "statusUpdate"]
        assert updates[0][1]["artifact"]["parts"] == [{"text": "answer to: hello"}]
        assert updates[1][1]["status"]["state"] == "TASK_STATE_COMPLETED"
        for _, update in updates:
            assert update["taskId"] == task["id"]
            assert update["contextId"] == task["contextId"]

    def test_stream_ends_as_soon_as_the_answer_is_ready(self, monkeypatch, server):
        """The end must not wait for a heartbeat, nor overtake queued events."""
        from swival import session as session_mod

        def ask(self, q):
            self.event_callback("text_chunk", {"text": "one"})
            time.sleep(0.1)
            self.event_callback("text_chunk", {"text": "two"})
            self.event_callback("text_chunk", {"text": "three"})
            time.sleep(0.1)
            return _make_result("three")

        monkeypatch.setattr(session_mod.Session, "ask", ask)
        server.heartbeat_interval = 2
        resp = _send_streaming_message(_client(server), "hello")
        events = [data for _, data in _parse_sse_events(resp.text)]

        assert not [e for e in events if e.get("metadata", {}).get("type")]
        seen = [
            e["artifact"]["parts"][0]["text"]
            if "artifact" in e
            else e["status"]["state"]
            for e in events
        ]
        assert seen == [
            "TASK_STATE_WORKING",
            "one",
            "two",
            "three",
            "TASK_STATE_COMPLETED",
        ]
        artifacts = [e["artifact"] for e in events if "artifact" in e]
        assert len({a["artifactId"] for a in artifacts}) == 1
        [task] = server._tasks.values()
        assert task.artifacts == [artifacts[-1]]

    def test_heartbeats_while_the_agent_is_silent(self, monkeypatch, client):
        from swival import session as session_mod

        def ask(self, q):
            time.sleep(0.3)
            return _make_result()

        monkeypatch.setattr(session_mod.Session, "ask", ask)
        events = _parse_sse_events(_send_streaming_message(client, "hello").text)
        beats = [e["metadata"] for _, e in events if "metadata" in e]
        assert {b["type"] for b in beats} == {"heartbeat"}
        idle = [b["idle"] for b in beats]
        assert idle == sorted(idle) and idle[-1] > 0

    def test_agent_events_are_sent_as_metadata(self, monkeypatch, server):
        from swival import session as session_mod

        def ask(self, q):
            self.event_callback("tool_start", {"name": "read_file"})
            self.event_callback("tool_finish", {"name": "read_file", "elapsed": 0.1})
            self.event_callback("status_update", {"turn": 1, "type": "reasoning"})
            return _make_result()

        monkeypatch.setattr(session_mod.Session, "ask", ask)
        server.heartbeat_interval = 5
        resp = _send_streaming_message(_client(server), "do something")
        updates = [update for _, update in _parse_sse_events(resp.text)]
        assert [u["metadata"] for u in updates if "metadata" in u] == [
            {"type": "tool_start", "tool": "read_file"},
            {"type": "tool_finish", "tool": "read_file", "elapsed": 0.1},
            {"type": "reasoning", "turn": 1},
        ]


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


class TestRateLimiting:
    def test_unverified_bearer_header_cannot_bypass_ip_limit(self, tmp_path):

        srv = A2aServer(
            session_kwargs={"base_dir": str(tmp_path)},
            max_requests_per_minute=2,
        )
        with _client(srv) as client:
            statuses = [
                client.post(
                    "/", json=_jsonrpc("ListTasks", {}), headers=headers
                ).status_code
                for headers in (
                    {},
                    {"Authorization": "Bearer unverified-one"},
                    {"Authorization": "Bearer unverified-two"},
                )
            ]
        assert statuses == [200, 200, 429]

    def test_expired_client_keys_are_pruned(self, monkeypatch):
        from swival.a2a_server import _RateLimiter

        now = 0.0
        monkeypatch.setattr("swival.a2a_server.time.monotonic", lambda: now)
        limiter = _RateLimiter(max_requests=1, window=10)
        for i in range(12):
            assert limiter.allow(f"old-{i}")
        now = 9.0
        assert limiter.allow("recent")
        now = 11.0
        assert limiter.allow("current")
        assert set(limiter._hits) == {"recent", "current"}
        assert not limiter.allow("recent")

    def test_rate_limit_rejects_excess_requests(self, _patch_session):
        """Requests over the rate limit get a 429 response."""
        srv = A2aServer(
            session_kwargs={"provider": "lmstudio", "base_dir": "/tmp"},
            host="127.0.0.1",
            port=0,
            max_requests_per_minute=3,
        )

        tc = _client(srv)

        # Send 3 requests (within limit)
        for _ in range(3):
            resp = _send_message(tc, "hello")
            assert resp.status_code == 200

        # 4th should be rate limited
        resp = _send_message(tc, "hello")
        assert resp.status_code == 429
        assert "Rate limit" in resp.json()["error"]["message"]


# ---------------------------------------------------------------------------
# Request size validation
# ---------------------------------------------------------------------------


class TestRequestSizeValidation:
    @pytest.mark.parametrize("oversized", [False, True])
    def test_chunked_body_stops_at_size_limit(self, oversized):
        from starlette.requests import Request

        raw = json.dumps(_jsonrpc("ListTasks", {})).encode()
        srv = A2aServer(
            session_kwargs={"provider": "lmstudio", "base_dir": "/tmp"},
            max_request_size=len(raw),
        )
        chunks = [raw, b" "] if oversized else [raw[:10], raw[10:]]
        received = 0

        async def receive():
            nonlocal received
            received += 1
            assert received <= len(chunks), "read past oversized body"
            return {
                "type": "http.request",
                "body": chunks[received - 1],
                "more_body": oversized or received < len(chunks),
            }

        scope = {
            "type": "http",
            "headers": [(b"a2a-version", b"1.0")],
            "query_string": b"",
        }
        request = Request(scope, receive=receive)
        response = asyncio.run(srv._handle_jsonrpc(request))
        assert response.status_code == (413 if oversized else 200)
        assert received == 2

    def test_oversized_body_rejected(self, _patch_session):
        """Request body larger than max_request_size gets 413."""
        srv = A2aServer(
            session_kwargs={"provider": "lmstudio", "base_dir": "/tmp"},
            host="127.0.0.1",
            port=0,
            max_request_size=100,  # very small for testing
        )

        tc = _client(srv)

        # Build a request larger than 100 bytes
        big_text = "x" * 200
        msg = _message(big_text)
        resp = tc.post("/", json=_jsonrpc("SendMessage", {"message": msg}))
        assert resp.status_code == 413


# ---------------------------------------------------------------------------
# Concurrency limit
# ---------------------------------------------------------------------------


class TestConcurrencyLimit:
    @pytest.mark.parametrize("send", [_send_message, _send_streaming_message])
    def test_too_many_running_tasks(self, monkeypatch, server, send):
        server._max_concurrent = 1
        gate = _Gate(monkeypatch)
        with _client(server) as client:
            params = _params("one", immediately=True)
            client.post("/", json=_jsonrpc("SendMessage", params))
            assert send(client, "two").status_code == 429
            gate.release.set()


# ---------------------------------------------------------------------------
# Malformed Content-Length
# ---------------------------------------------------------------------------


class TestMalformedContentLength:
    def test_non_numeric_content_length(self, _patch_session, client):
        """Non-numeric Content-Length returns 400, not a raw ValueError."""
        resp = client.post(
            "/",
            content=b'{"jsonrpc":"2.0","id":1,"method":"GetTask","params":{}}',
            headers={
                "content-type": "application/json",
                "content-length": "abc",
            },
        )
        assert resp.status_code == 400
        assert "Content-Length" in resp.json()["error"]["message"]


# ---------------------------------------------------------------------------
# Cancel mid-tool-batch
# ---------------------------------------------------------------------------


class TestCancelMidToolBatch:
    def test_cancel_flag_checked_between_tools(self, tmp_path, monkeypatch):
        """cancel_flag is checked before each tool call, not just between turns."""
        import types

        from swival.agent import run_agent_loop
        from swival.a2a_types import EVENT_STATUS_UPDATE

        events = []
        cancel = threading.Event()

        def _make_msg(content=None, tool_calls=None):
            msg = types.SimpleNamespace()
            msg.content = content
            msg.tool_calls = tool_calls
            return msg

        def _make_tc(name, args_json, call_id="c1"):
            fn = types.SimpleNamespace()
            fn.name = name
            fn.arguments = args_json
            tc = types.SimpleNamespace()
            tc.id = call_id
            tc.type = "function"
            tc.function = fn
            return tc

        call_count = 0

        def fake_call_llm(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                import json as _json

                # Return two tool calls; cancel after first should prevent second
                tc1 = _make_tc(
                    "think",
                    _json.dumps({"thought": "a"}),
                    call_id="c1",
                )
                tc2 = _make_tc(
                    "think",
                    _json.dumps({"thought": "b"}),
                    call_id="c2",
                )
                # Set cancel flag — it should be checked before tc2
                cancel.set()
                return _make_msg(tool_calls=[tc1, tc2]), "tool_calls", []
            return _make_msg(content="done"), "stop", []

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)

        from swival.thinking import ThinkingState
        from swival.todo import TodoState

        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "go"},
        ]
        answer, exhausted = run_agent_loop(
            messages,
            [],
            api_base="http://x",
            model_id="m",
            max_turns=5,
            max_output_tokens=4096,
            temperature=0.0,
            top_p=None,
            seed=None,
            context_length=None,
            base_dir=str(tmp_path),
            thinking_state=ThinkingState(),
            todo_state=TodoState(),
            resolved_commands={},
            skills_catalog={},
            skill_read_roots=[],
            extra_write_roots=[],
            files_mode="some",
            verbose=False,
            llm_kwargs={"provider": "test", "api_key": None},
            cancel_flag=cancel,
            event_callback=lambda k, d: events.append((k, d)),
        )

        assert exhausted is True
        assert answer is None
        # The cancellation status_update should have been emitted
        cancel_events = [
            (k, d) for k, d in events if k == EVENT_STATUS_UPDATE and d.get("cancelled")
        ]
        assert len(cancel_events) == 1


class _Gate:
    """Session.ask() stand-in that answers when told to."""

    def __init__(self, monkeypatch):
        from swival import session as session_mod

        self.started = threading.Semaphore(0)
        self.release = threading.Event()
        self.questions = []
        gate = self

        def ask(self, question):
            gate.questions.append(question)
            gate.started.release()
            while not (gate.release.wait(0.01) or self.cancel_flag.is_set()):
                pass
            return _make_result(f"answer: {question}")

        monkeypatch.setattr(session_mod.Session, "ask", ask)

    async def wait_started(self):
        assert await asyncio.to_thread(self.started.acquire, timeout=5)


def _params(text, *, immediately=False, **fields):
    return {
        "message": _message(text, **fields),
        "configuration": {"returnImmediately": immediately},
    }


async def _drain(response):
    text = "".join([frame async for frame in response.body_iterator])
    return _parse_sse_events(text)


async def _settle(server):
    """Wait until every background run is over."""
    while server._background:
        await asyncio.wait(server._background, timeout=5)


class TestReturnImmediately:
    def test_returns_while_the_agent_works(self, monkeypatch, server):
        gate = _Gate(monkeypatch)

        async def run():
            reply = await server._handle_send_message(_params("hi", immediately=True))
            assert reply["task"]["status"]["state"] == "TASK_STATE_WORKING"
            task_id = {"id": reply["task"]["id"]}
            await gate.wait_started()
            gate.release.set()
            await _settle(server)
            done = await server._handle_get_task(task_id)
            assert done["status"]["state"] == "TASK_STATE_COMPLETED"
            assert done["artifacts"][0]["parts"] == [{"text": "answer: hi"}]
            assert not server._runs

        asyncio.run(run())

    def test_does_not_wait_for_a_busy_context(self, monkeypatch, server):
        gate = _Gate(monkeypatch)

        async def run():
            send = server._handle_send_message
            await send(_params("one", immediately=True, contextId="c"))
            await gate.wait_started()
            canceled = await asyncio.wait_for(
                send(_params("two", immediately=True, contextId="c")), 1
            )
            canceled = {"id": canceled["task"]["id"]}
            queued = await send(_params("three", immediately=True, contextId="c"))
            assert queued["task"]["status"]["state"] == "TASK_STATE_SUBMITTED"

            await server._handle_cancel_task(canceled)
            stream = await server._handle_subscribe({"id": queued["task"]["id"]}, 1)
            gate.release.set()
            events = await _drain(stream)
            states = [e["status"]["state"] for _, e in events if "status" in e]
            assert states == [
                "TASK_STATE_SUBMITTED",
                "TASK_STATE_WORKING",
                "TASK_STATE_COMPLETED",
            ]
            await _settle(server)
            assert gate.questions == ["one", "three"]
            status = (await server._handle_get_task(canceled))["status"]
            assert status["state"] == "TASK_STATE_CANCELED"
            assert not server._runs

        asyncio.run(run())

    @pytest.mark.parametrize("method", ["send_message", "send_streaming_message"])
    def test_waiting_in_a_busy_context_can_be_canceled(
        self, monkeypatch, server, method
    ):
        """Streams start right away, and nobody waits for a canceled task."""
        gate = _Gate(monkeypatch)

        async def run():
            await server._handle_send_message(
                _params("one", immediately=True, contextId="c")
            )
            await gate.wait_started()
            params = _params("two", contextId="c")
            if method == "send_message":
                waiting = asyncio.ensure_future(server._handle_send_message(params))
                while len(server._tasks) < 2:
                    await asyncio.sleep(0)
            else:
                stream = await asyncio.wait_for(
                    server._handle_send_streaming_message(params, 1), 1
                )
                assert "TASK_STATE_SUBMITTED" in await anext(stream.body_iterator)
                waiting = asyncio.ensure_future(_drain(stream))
            _, task_id = server._tasks
            await server._handle_cancel_task({"id": task_id})
            assert "TASK_STATE_CANCELED" in str(await asyncio.wait_for(waiting, 1))
            assert len(server._runs) == 1
            gate.release.set()
            await _settle(server)
            assert gate.questions == ["one"]

        asyncio.run(run())

    def test_queued_answer_no_longer_asks_for_input(self, monkeypatch, server):
        from swival import session as session_mod

        async def run():
            monkeypatch.setattr(
                session_mod.Session, "ask", lambda *_: _make_input_required_result()
            )
            send = server._handle_send_message
            task_id = (await send(_params("start", contextId="c")))["task"]["id"]
            gate = _Gate(monkeypatch)
            await send(_params("other", immediately=True, contextId="c"))
            await gate.wait_started()
            reply = await send(_params("answer", immediately=True, taskId=task_id))
            assert reply["task"]["status"]["state"] == "TASK_STATE_SUBMITTED"
            gate.release.set()
            await _settle(server)
            assert gate.questions == ["other", "answer"]

        asyncio.run(run())

    def test_queued_runs_count_and_keep_their_context(self, monkeypatch, server):
        gate = _Gate(monkeypatch)
        server.max_sessions = 1

        async def run():
            send = server._handle_send_message
            for text in ("one", "two"):
                await send(_params(text, immediately=True, contextId="c"))
            await gate.wait_started()
            assert len(server._runs) == 2
            server._evict_lru()
            server._session_access["c"] -= server.ttl + 1
            server._cleanup_expired()
            assert set(server._sessions) == {"c"}
            assert len(server._tasks) == 2
            gate.release.set()
            await _settle(server)

        asyncio.run(run())

    @pytest.mark.parametrize("error", [ValueError, RuntimeError])
    def test_queued_task_that_cannot_start_fails(self, monkeypatch, server, error):
        gate = _Gate(monkeypatch)

        async def run():
            send = server._handle_send_message
            await send(_params("one", immediately=True, contextId="c"))
            await gate.wait_started()
            queued = await send(_params("two", immediately=True, contextId="c"))
            monkeypatch.setattr(
                server,
                "_get_or_create_session",
                Mock(side_effect=error("bad config")),
            )
            gate.release.set()
            await _settle(server)
            task = await server._handle_get_task({"id": queued["task"]["id"]})
            assert task["status"]["state"] == "TASK_STATE_FAILED"
            assert "bad config" in task["status"]["message"]["parts"][0]["text"]
            assert not server._runs

        asyncio.run(run())


class TestSubscribe:
    def test_every_stream_gets_every_event(self, monkeypatch, server):
        gate = _Gate(monkeypatch)

        async def run():
            first = await server._handle_send_streaming_message(_params("hi"), 1)
            await gate.wait_started()
            [task_id] = server._tasks
            second = await server._handle_subscribe({"id": task_id}, 2)
            closed = await server._handle_subscribe({"id": task_id}, 3)
            await anext(closed.body_iterator)
            await closed.body_iterator.aclose()
            assert len(server._runs[task_id]._streams) == 2
            gate.release.set()
            ours, theirs = await asyncio.gather(_drain(first), _drain(second))
            ours = [e for e in ours if "metadata" not in e[1]]
            theirs = [e for e in theirs if "metadata" not in e[1]]
            assert [kind for kind, _ in ours] == [
                "task",
                "artifactUpdate",
                "statusUpdate",
            ]
            assert ours[1:] == theirs[1:]

        asyncio.run(run())

    def test_settled_task_is_refused(self, client):
        task = _task_of(_send_message(client, "hi"))
        reply = client.post("/", json=_jsonrpc("SubscribeToTask", {"id": task["id"]}))
        assert reply.json()["error"]["code"] == -32004

    def test_task_waiting_for_input_only_sends_its_state(self, monkeypatch, client):
        from swival import session as session_mod

        monkeypatch.setattr(
            session_mod.Session, "ask", lambda self, q: _make_input_required_result()
        )
        task = _task_of(_send_message(client, "hi"))
        reply = client.post("/", json=_jsonrpc("SubscribeToTask", {"id": task["id"]}))
        [(kind, state)] = _parse_sse_events(reply.text)
        assert (kind, state) == ("task", task)


class TestProtocolErrors:
    @pytest.mark.parametrize(
        "version, accepted",
        [("1.0", True), ("1.0.2", True), ("", False), ("0.3", False), ("1.1", False)],
    )
    def test_version_header(self, client, version, accepted):
        headers = {"A2A-Version": version}
        reply = client.post("/", json=_jsonrpc("ListTasks", {}), headers=headers).json()
        assert ("result" in reply) is accepted
        if not accepted:
            assert reply["error"]["code"] == -32009
            assert "A2A-Version: 1.0" in reply["error"]["message"]

    def test_version_as_a_query_parameter(self, client):
        del client.headers["A2A-Version"]
        reply = client.post("/?A2A-Version=1.0", json=_jsonrpc("ListTasks", {}))
        assert "result" in reply.json()

    @pytest.mark.parametrize(
        "changes, code",
        [
            ({"messageId": ""}, INVALID_PARAMS),
            ({"messageId": None}, INVALID_PARAMS),
            ({"role": "user"}, INVALID_PARAMS),
            ({"role": "ROLE_AGENT"}, INVALID_PARAMS),
            ({"parts": []}, INVALID_PARAMS),
            ({"parts": "hi"}, INVALID_PARAMS),
            ({"parts": [{"text": "  "}]}, INVALID_PARAMS),
            ({"parts": [{"text": 5}]}, INVALID_PARAMS),
            ({"parts": [{"text": "see"}, {"url": "https://x.example"}]}, -32005),
            ({"contextId": 5}, INVALID_PARAMS),
            ({"taskId": ["t"]}, INVALID_PARAMS),
            ({"taskId": "missing"}, TASK_NOT_FOUND),
        ],
    )
    @pytest.mark.parametrize("method", ["SendMessage", "SendStreamingMessage"])
    def test_invalid_message(self, server, client, method, changes, code):
        params = {"message": _message("hi") | changes}
        reply = client.post("/", json=_jsonrpc(method, params)).json()
        assert reply["error"]["code"] == code
        assert not server._tasks and not server._runs

    @pytest.mark.parametrize(
        "configuration, code",
        [
            ("fast", INVALID_PARAMS),
            ({"historyLength": -1}, INVALID_PARAMS),
            ({"taskPushNotificationConfig": {"url": "https://x.example"}}, -32003),
        ],
    )
    def test_invalid_configuration(self, server, client, configuration, code):
        params = {"message": _message("hi"), "configuration": configuration}
        reply = client.post("/", json=_jsonrpc("SendMessage", params)).json()
        assert reply["error"]["code"] == code
        assert not server._tasks

    @pytest.mark.parametrize(
        "method, code",
        [
            ("CreateTaskPushNotificationConfig", -32003),
            ("GetExtendedAgentCard", -32004),
        ],
    )
    def test_optional_methods(self, client, method, code):
        error = client.post("/", json=_jsonrpc(method, {})).json()["error"]
        assert error["code"] == code
        assert error["data"][0]["domain"] == "a2a-protocol.org"

    def test_only_the_text_of_a_message_is_kept(self, client):
        """What we send back to every client must be valid."""
        message = _message("hi", metadata="odd", extensions=5)
        message["parts"][0] |= {"mediaType": 7}
        task = _task_of(
            client.post("/", json=_jsonrpc("SendMessage", {"message": message}))
        )
        [kept] = task["history"]
        assert kept == {
            "messageId": "m1",
            "role": "ROLE_USER",
            "parts": [{"text": "hi"}],
            "contextId": task["contextId"],
            "taskId": task["id"],
        }

    @pytest.mark.parametrize("bad", ['"\\ud83d"', "NaN"])
    def test_json_we_could_not_send_back(self, server, client, bad):
        text = json.dumps(_jsonrpc("SendMessage", {"message": _message("BAD")}))
        reply = client.post("/", content=text.replace('"BAD"', bad))
        assert reply.json()["error"]["code"] == -32700
        assert not server._tasks

    @pytest.mark.parametrize("method", [["SendMessage"], {"a": 1}, 5])
    def test_method_that_is_not_a_string(self, client, method):
        reply = client.post("/", json=_jsonrpc(method, {}))
        assert reply.json()["error"]["code"] == -32600

    def test_settled_task_takes_no_more_messages(self, server, client):
        task = _task_of(_send_message(client, "hi"))
        reply = _send_message(client, "again", task_id=task["id"]).json()
        assert reply["error"]["code"] == -32004
        assert "without a taskId" in reply["error"]["message"]
        assert len(server._tasks) == 1

    def test_working_task_takes_no_more_messages(self, monkeypatch, server):
        from swival.a2a_server import _RpcError

        gate = _Gate(monkeypatch)

        async def run():
            reply = await server._handle_send_message(_params("hi", immediately=True))
            await gate.wait_started()
            with pytest.raises(_RpcError, match="still working"):
                await server._handle_send_message(
                    _params("more", taskId=reply["task"]["id"])
                )
            gate.release.set()
            await _settle(server)

        asyncio.run(run())


class TestRunLifecycle:
    """A run belongs to its task, not to the request that started it."""

    def test_reply_is_the_task_as_it_settled(self, monkeypatch, server):
        """Another client may resume it before the first one gets its reply."""
        from swival import session as session_mod

        monkeypatch.setattr(
            session_mod.Session, "ask", lambda *_: _make_input_required_result()
        )

        async def run():
            finish = type(server)._work

            async def finish_then_resume(run, session, lock):
                await finish(server, run, session, lock)
                run.task.set_status("TASK_STATE_WORKING")

            monkeypatch.setattr(server, "_work", finish_then_resume)
            reply = await server._handle_send_message(_params("hi"))
            assert reply["task"]["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"

        asyncio.run(run())

    def test_heartbeat_does_not_overtake_events(self, monkeypatch, server):
        gate = _Gate(monkeypatch)

        async def run():
            stream = await server._handle_send_streaming_message(_params("hi"), 1)
            await anext(stream.body_iterator)
            await gate.wait_started()
            [work] = server._runs.values()

            async def time_out_late(awaitable, timeout):
                awaitable.close()
                if not work.finished.is_set():
                    gate.release.set()
                    await work.finished.wait()
                    raise TimeoutError
                return work_queue.get_nowait()

            [work_queue] = work._streams
            monkeypatch.setattr(asyncio, "wait_for", time_out_late)
            events = await _drain(stream)
            assert [kind for kind, _ in events] == ["artifactUpdate", "statusUpdate"]

        asyncio.run(run())

    def test_disconnect_leaves_the_task_running(self, monkeypatch, server):
        gate = _Gate(monkeypatch)

        async def run():
            params = _params("hi", contextId="ctx")
            response = await server._handle_send_streaming_message(params, 1)
            stream = response.body_iterator
            assert "TASK_STATE_WORKING" in await anext(stream)
            await gate.wait_started()
            await stream.aclose()

            [task] = server._tasks.values()
            lock = server._context_locks["ctx"]
            assert not task.cancel_flag.is_set()
            assert lock.locked()
            assert len(server._runs) == 1

            gate.release.set()
            await _settle(server)
            assert task.status == "TASK_STATE_COMPLETED"
            assert task.artifacts
            assert not lock.locked()
            assert not server._runs
            assert server._sessions["ctx"].event_callback is None
            assert server._sessions["ctx"].cancel_flag is None

        asyncio.run(run())

    def test_cancel_ends_the_streams_at_once(self, monkeypatch, server):
        """The agent may need a while to stop, but the task is settled."""
        from swival import session as session_mod

        started, release = threading.Event(), threading.Event()

        def stubborn_ask(self, question):
            started.set()
            release.wait(5)
            self.event_callback("text_chunk", {"text": "too late"})
            return _make_result("too late")

        monkeypatch.setattr(session_mod.Session, "ask", stubborn_ask)

        async def run():
            params = _params("hi", contextId="ctx")
            stream = await server._handle_send_streaming_message(params, 1)
            await asyncio.to_thread(started.wait, 5)
            [task_id] = server._tasks
            canceled = await server._handle_cancel_task({"id": task_id})
            events = await asyncio.wait_for(_drain(stream), 1)
            assert events[-1][1]["status"]["state"] == "TASK_STATE_CANCELED"
            assert len(server._runs) == 1

            await asyncio.sleep(
                0.01
            )  # so that a second ending would change the timestamp
            release.set()
            await _settle(server)
            task = await server._handle_get_task({"id": task_id})
            assert task == canceled
            assert not server._runs

        asyncio.run(run())

    @pytest.mark.parametrize("streaming", [False, True])
    def test_failure_releases_everything(self, monkeypatch, server, client, streaming):
        from swival import session as session_mod

        def ask(self, question):
            raise RuntimeError("boom")

        monkeypatch.setattr(session_mod.Session, "ask", ask)
        if streaming:
            resp = _send_streaming_message(client, "hi", context_id="ctx")
            status = _parse_sse_events(resp.text)[-1][1]["status"]
        else:
            status = _task_of(_send_message(client, "hi", context_id="ctx"))["status"]
        assert status["state"] == "TASK_STATE_FAILED"
        assert "boom" in status["message"]["parts"][0]["text"]
        [task] = server._tasks.values()
        assert task.status == "TASK_STATE_FAILED"
        assert not server._runs
        assert not server._context_locks["ctx"].locked()

    def test_shutdown_stops_the_agents(self, monkeypatch, server):
        gate = _Gate(monkeypatch)
        with _client(server) as client:
            params = _params("hi", immediately=True)
            client.post("/", json=_jsonrpc("SendMessage", params))
            assert gate.started.acquire(timeout=5)
            [task] = server._tasks.values()
            sessions = []
            monkeypatch.setattr(
                server, "_remove_context", lambda _: sessions.append(task.status)
            )
        assert task.cancel_flag.is_set()
        assert sessions == ["TASK_STATE_CANCELED"]


# ---------------------------------------------------------------------------
# Active contexts protected from eviction/expiry
# ---------------------------------------------------------------------------


def _occupy(server, context_id):
    """Make a context look busy."""
    task = A2aTask(id=context_id, context_id=context_id)
    server._runs[task.id] = _TaskRun(task, {}, "")


class TestActiveContextProtection:
    """Contexts with in-flight work are protected from eviction and expiry."""

    def test_evict_lru_skips_active_context(self, _patch_session):
        """LRU eviction skips contexts that are actively processing."""
        srv = A2aServer(
            session_kwargs={"provider": "lmstudio", "base_dir": "/tmp"},
            host="127.0.0.1",
            port=0,
            max_sessions=2,
        )
        # Manually create two sessions
        srv._get_or_create_session("ctx-old")
        srv._session_access["ctx-old"] = time.monotonic() - 1000
        srv._get_or_create_session("ctx-new")
        srv._session_access["ctx-new"] = time.monotonic()

        # Mark the oldest as active
        _occupy(srv, "ctx-old")

        # Eviction should skip ctx-old and evict ctx-new instead
        srv._evict_lru()
        assert "ctx-old" in srv._sessions
        assert "ctx-new" not in srv._sessions

    def test_cleanup_expired_skips_active_context(self, _patch_session):
        """TTL cleanup skips contexts that are actively processing."""
        srv = A2aServer(
            session_kwargs={"provider": "lmstudio", "base_dir": "/tmp"},
            host="127.0.0.1",
            port=0,
            ttl=1,  # 1 second TTL
        )
        srv._get_or_create_session("ctx-active")
        srv._get_or_create_session("ctx-idle")

        # Backdate both sessions past the TTL
        srv._session_access["ctx-active"] = time.monotonic() - 100
        srv._session_access["ctx-idle"] = time.monotonic() - 100

        # Mark one as active
        _occupy(srv, "ctx-active")

        srv._cleanup_expired()

        # Active context should survive, idle should be removed
        assert "ctx-active" in srv._sessions
        assert "ctx-idle" not in srv._sessions

    def test_run_protects_and_refreshes_its_context(self, monkeypatch, server, client):
        from swival import session as session_mod

        active = []

        def ask(self, question):
            active.append(server._busy_contexts())
            server._session_access["ctx"] = time.monotonic() - 9999
            return _make_result()

        monkeypatch.setattr(session_mod.Session, "ask", ask)
        _send_message(client, "hello", context_id="ctx")
        assert active == [{"ctx"}]
        assert time.monotonic() - server._session_access["ctx"] < 60

    @pytest.mark.parametrize("send", [_send_message, _send_streaming_message])
    def test_no_room_for_another_session(self, server, client, send):
        server.max_sessions = 1
        server._get_or_create_session("ctx-occupied")
        _occupy(server, "ctx-occupied")

        error = send(client, "hello").json()["error"]
        assert error["code"] == -32603
        assert "Session limit" in error["message"]
        assert set(server._sessions) == {"ctx-occupied"}
        assert not server._tasks
        assert not server._context_tasks
        assert not server._context_locks
