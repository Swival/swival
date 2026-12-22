"""Swival against the official A2A SDK, in both directions.

The SDK is not one of our dependencies, so these tests are skipped without it:

    uv run --with 'a2a-sdk[http-server]' python -m pytest tests/test_a2a_interop.py
"""

import asyncio
import contextlib
import socket
import threading
import time

import pytest

pytest.importorskip("a2a.client")

import httpx
import uvicorn
from a2a.client import ClientConfig, create_client
from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import a2a_pb2 as pb
from a2a.utils.errors import (
    PushNotificationNotSupportedError,
    TaskNotCancelableError,
    TaskNotFoundError,
    UnsupportedOperationError,
)
from a2a.utils.proto_utils import validate_proto_required_fields
from starlette.applications import Starlette

from swival import session as session_mod
from swival.a2a_client import A2aManager
from swival.a2a_server import A2aServer
from swival.session import Result


@contextlib.contextmanager
def _serve(app, sock):
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
    thread.start()
    try:
        while not server.started:
            time.sleep(0.01)
        yield
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def _listen():
    sock = socket.create_server(("127.0.0.1", 0))
    return sock, f"http://127.0.0.1:{sock.getsockname()[1]}"


# --- Official client, Swival server ---


@pytest.fixture
def swival_server(monkeypatch):
    release = threading.Event()

    def ask(self, question):
        if "slow" in question:
            while not (release.wait(0.02) or self.cancel_flag.is_set()):
                pass
        if "boom" in question:
            raise RuntimeError("provider down")
        if "more" in question:
            return Result(answer=None, exhausted=True, messages=[], report=None)
        self.event_callback("tool_start", {"name": "grep"})
        self.event_callback("text_chunk", {"text": f"answer to {question}"})
        return Result(
            answer=f"answer to {question}", exhausted=False, messages=[], report=None
        )

    monkeypatch.setattr(session_mod.Session, "_setup", lambda self: None)
    monkeypatch.setattr(session_mod.Session, "ask", ask)
    sock, url = _listen()
    server = A2aServer(
        {"base_dir": "/tmp"}, host="127.0.0.1", port=sock.getsockname()[1]
    )
    with _serve(server.app, sock):
        yield url, release
        release.set()


def _message(text, **fields):
    return pb.SendMessageRequest(
        message=pb.Message(
            message_id="m1",
            role=pb.ROLE_USER,
            parts=[pb.Part(text=text)],
            **fields,
        )
    )


def _with_client(url, use, *, streaming=False):
    """Run ``use(client)`` and validate everything the server sent on the way."""

    async def run():
        async with httpx.AsyncClient(timeout=10) as http:
            config = ClientConfig(streaming=streaming, httpx_client=http)
            client = await create_client(url, config)
            return await use(client)

    return asyncio.run(run())


async def _collect(stream):
    events = []
    async for event in stream:
        validate_proto_required_fields(event)
        events.append(event)
    return events


def _kinds(events):
    return [event.WhichOneof("payload") for event in events]


class TestOfficialClient:
    def test_agent_card_is_valid(self, swival_server):
        async def use(client):
            return client._card

        card = _with_client(swival_server[0], use)
        validate_proto_required_fields(card)

    def test_blocking_message(self, swival_server):
        async def use(client):
            [event] = await _collect(client.send_message(_message("hi")))
            return event.task

        task = _with_client(swival_server[0], use)
        assert task.status.state == pb.TASK_STATE_COMPLETED
        assert task.artifacts[0].parts[0].text == "answer to hi"

    def test_streaming_message(self, swival_server):
        async def use(client):
            return await _collect(client.send_message(_message("hi")))

        events = _with_client(swival_server[0], use, streaming=True)
        kinds = _kinds(events)
        assert kinds[0] == "task"
        assert "artifact_update" in kinds
        assert events[-1].status_update.status.state == pb.TASK_STATE_COMPLETED

    def test_return_immediately_then_subscribe(self, swival_server):
        url, release = swival_server

        async def send(client):
            request = _message("slow")
            request.configuration.return_immediately = True
            [event] = await _collect(client.send_message(request))
            return event.task

        task = _with_client(url, send)
        assert task.status.state == pb.TASK_STATE_WORKING

        async def follow(client):
            stream = client.subscribe(pb.SubscribeToTaskRequest(id=task.id))
            first = await anext(stream)
            assert first.task.id == task.id
            release.set()
            events = await _collect(stream)
            with pytest.raises(UnsupportedOperationError):
                await _collect(client.subscribe(pb.SubscribeToTaskRequest(id=task.id)))
            return events

        events = _with_client(url, follow, streaming=True)
        assert events[-1].status_update.status.state == pb.TASK_STATE_COMPLETED

    def test_cancel(self, swival_server):
        async def use(client):
            request = _message("slow")
            request.configuration.return_immediately = True
            [event] = await _collect(client.send_message(request))
            task = await client.cancel_task(pb.CancelTaskRequest(id=event.task.id))
            validate_proto_required_fields(task)
            assert task.status.state == pb.TASK_STATE_CANCELED
            with pytest.raises(TaskNotCancelableError):
                await client.cancel_task(pb.CancelTaskRequest(id=event.task.id))

        _with_client(swival_server[0], use)

    def test_failure_and_resume(self, swival_server):
        async def use(client):
            [event] = await _collect(client.send_message(_message("boom")))
            assert event.task.status.state == pb.TASK_STATE_FAILED
            assert "provider down" in event.task.status.message.parts[0].text
            [event] = await _collect(client.send_message(_message("more")))
            assert event.task.status.state == pb.TASK_STATE_INPUT_REQUIRED
            task_id = event.task.id
            [event] = await _collect(
                client.send_message(_message("hi", task_id=task_id))
            )
            assert event.task.id == task_id
            assert event.task.status.state == pb.TASK_STATE_COMPLETED
            with pytest.raises(UnsupportedOperationError):
                await _collect(client.send_message(_message("hi", task_id=task_id)))

        _with_client(swival_server[0], use)

    def test_get_and_list_tasks(self, swival_server):
        async def use(client):
            for text in ("one", "two", "three"):
                await _collect(client.send_message(_message(text)))
            page = await client.list_tasks(pb.ListTasksRequest(page_size=2))
            validate_proto_required_fields(page.tasks[0])
            assert (len(page.tasks), page.page_size, page.total_size) == (2, 2, 3)
            assert not page.tasks[0].artifacts
            rest = await client.list_tasks(
                pb.ListTasksRequest(page_token=page.next_page_token)
            )
            assert len(rest.tasks) == 1 and rest.next_page_token == ""
            newest = await client.get_task(pb.GetTaskRequest(id=page.tasks[0].id))
            assert newest.history[0].parts[0].text == "three"
            with pytest.raises(TaskNotFoundError):
                await client.get_task(pb.GetTaskRequest(id="missing"))

        _with_client(swival_server[0], use)

    def test_unsupported_features(self, swival_server):
        async def use(client):
            client._card.capabilities.push_notifications = True
            config = pb.TaskPushNotificationConfig(task_id="t", url="https://x.example")
            with pytest.raises(PushNotificationNotSupportedError):
                await client.create_task_push_notification_config(config)

        _with_client(swival_server[0], use)


# --- Swival client, official server ---


class _Executor(AgentExecutor):
    async def execute(self, context, event_queue):
        if context.current_task is None:
            await event_queue.enqueue_event(
                pb.Task(
                    id=context.task_id,
                    context_id=context.context_id,
                    status=pb.TaskStatus(state=pb.TASK_STATE_SUBMITTED),
                    history=[context.message],
                )
            )
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.start_work()
        text = context.get_user_input()
        reply = updater.new_agent_message([pb.Part(text=f"about {text}")])
        if "fail" in text:
            await updater.failed(reply)
        elif "which" in text:
            await updater.requires_input(reply)
        else:
            await updater.add_artifact([pb.Part(text=f"answer to {text}")])
            await updater.complete()

    async def cancel(self, context, event_queue):
        raise NotImplementedError


@pytest.fixture
def manager():
    sock, url = _listen()
    card = pb.AgentCard(
        name="official",
        description="SDK agent",
        version="1",
        capabilities=pb.AgentCapabilities(streaming=True),
        supported_interfaces=[
            pb.AgentInterface(
                url="grpc.example:443", protocol_binding="GRPC", protocol_version="1.0"
            ),
            pb.AgentInterface(
                url=f"{url}/rpc", protocol_binding="JSONRPC", protocol_version="1.0"
            ),
        ],
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[pb.AgentSkill(id="ask", name="Ask", description="Ask", tags=["qa"])],
    )
    handler = DefaultRequestHandler(
        agent_executor=_Executor(), task_store=InMemoryTaskStore(), agent_card=card
    )
    routes = [
        *create_agent_card_routes(card),
        *create_jsonrpc_routes(handler, "/rpc"),
    ]
    with _serve(Starlette(routes=routes), sock):
        manager = A2aManager({"peer": {"url": url, "timeout": 10}})
        manager.start()
        try:
            yield manager
        finally:
            manager.close()


class TestOfficialServer:
    def test_completed(self, manager):
        text, is_error = manager.call_tool("a2a__peer__ask", {"message": "hi"})
        assert not is_error, text
        assert text.endswith("\nanswer to hi")

    def test_failed(self, manager):
        text, is_error = manager.call_tool("a2a__peer__ask", {"message": "fail"})
        assert (text, is_error) == ("error: [failed] about fail", True)

    def test_input_required_then_resumed(self, manager):
        text, is_error = manager.call_tool("a2a__peer__ask", {"message": "which"})
        assert not is_error, text
        header, body = text.split("\n")
        assert body == "about which"
        ids = dict(item.split("=") for item in header.split()[1:])
        text, is_error = manager.call_tool(
            "a2a__peer__ask",
            {"message": "hi", "context_id": ids["contextId"], "task_id": ids["taskId"]},
        )
        assert not is_error, text
        assert text == f"[contextId={ids['contextId']}]\nanswer to hi"

    def test_unknown_task(self, manager):
        text, is_error = manager.call_tool(
            "a2a__peer__ask", {"message": "hi", "task_id": "missing"}
        )
        assert is_error
        assert "rejected the request" in text
