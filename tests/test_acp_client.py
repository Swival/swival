from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import queue
import sys
import textwrap
import time
from pathlib import Path

import pytest
from prompt_toolkit.document import Document

import swival.acp_client as acp_client_mod
from swival import agent
from swival.acp_client import (
    AcpAuthRequiredError,
    AcpClientError,
    AcpCompleter,
    AcpRpcClient,
    _handle_local_command,
    _prompt_permission_interactive,
    _run_turn,
    _TurnView,
    run_acp_client,
)
from swival.acp_types import (
    PERM_ALLOW_ONCE,
    PERM_REJECT_ONCE,
    STOP_CANCELLED,
    STOP_END_TURN,
    TOOL_STATUS_COMPLETED,
    TOOL_STATUS_FAILED,
    UPDATE_PLAN,
    UPDATE_TOOL_CALL,
    UPDATE_TOOL_CALL_UPDATE,
    JsonRpcRequest,
    permission_selected_result,
)
from swival.config import ConfigError, load_config

CANCELLED = {"outcome": {"outcome": "cancelled"}}

_FAKE_ACP_AGENT_SCRIPT = textwrap.dedent(
    """\
    import json
    import os
    import sys

    CHOICES = {
        "model": ["gemini-4-neon", "gemini-4-carbon"],
        "thought_level": ["low", "high", "xhigh"],
        "mode": ["default", "auto", "plan"],
    }
    DEFAULTS = {"model": "gemini-4-neon", "thought_level": "high", "mode": "default"}
    state = dict(DEFAULTS, session_num=0)
    flags = set(sys.argv[1:])
    event_log = sys.argv[sys.argv.index("--event-log") + 1] if "--event-log" in flags else None

    def record(event):
        if event_log:
            with open(event_log, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(event) + "\\n")

    def send(obj):
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **obj}) + "\\n")
        sys.stdout.flush()

    def reply(req_id, result):
        send({"id": req_id, "result": result})

    def fail(req_id, code, message):
        send({"id": req_id, "error": {"code": code, "message": message}})

    def update(sid, body):
        send({"method": "session/update", "params": {"sessionId": sid, "update": body}})

    def chunk(kind, text):
        return {"sessionUpdate": kind, "content": {"type": "text", "text": text}}

    def config_options():
        return [
            {
                "id": key,
                "category": key,
                "type": "select",
                "currentValue": state[key],
                "options": [{"value": v, "name": v.title()} for v in values],
            }
            for key, values in CHOICES.items()
        ]

    for raw in sys.stdin:
        msg = json.loads(raw)
        method, req_id, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        sid = params.get("sessionId")

        if method == "initialize":
            record({"event": "initialize", "pid": os.getpid(), "pgid": os.getpgrp()})
            caps = {"sessionCapabilities": {"close": {}}}
            if "--system-prompt-append" in flags:
                caps["_meta"] = {"antigravity": {"systemPrompt": {"append": True}}}
            reply(req_id, {
                "protocolVersion": 1,
                "agentInfo": {"name": "Fake ACP Agent", "version": "1.2.3"},
                "agentCapabilities": caps,
            })
        elif method == "session/new":
            if "--require-auth" in flags:
                fail(req_id, -32000, "not logged in")
                continue
            record(
                {
                    "event": "session/new",
                    "has_meta": "_meta" in params,
                    "meta": params.get("_meta"),
                }
            )
            # Like the real agy, every new session starts at the agent defaults.
            state.update(DEFAULTS, session_num=state["session_num"] + 1)
            sid = f"sess-{state['session_num']}"
            reply(req_id, {
                "sessionId": sid,
                "configOptions": config_options(),
                "_meta": {"antigravity": {"tier": {"name": "Google AI Ultra"}}},
            })
            update(sid, {
                "sessionUpdate": "available_commands_update",
                "availableCommands": [{"name": "compact", "description": "Compact context"}],
            })
            update(sid, {"sessionUpdate": "usage_update", "used": 1200, "size": 100000})
        elif method == "session/set_config_option":
            key, value = params.get("configId"), params.get("value")
            if value in CHOICES.get(key, ()):
                state[key] = value
                reply(req_id, {"configOptions": config_options()})
            else:
                fail(req_id, -32602, f"invalid {key}: {value}")
        elif method == "session/set_model":
            if params.get("modelId") in ("gemini-4-neon-high", "gemini-4-carbon-low"):
                reply(req_id, {})
            else:
                fail(req_id, -32602, f"unknown model {params.get('modelId')}")
        elif method == "session/close":
            record({"event": "session/close", "sessionId": sid})
            reply(req_id, {})
        elif method == "session/prompt":
            user_text = " ".join(b.get("text", "") for b in params.get("prompt") or [])
            if "--crash-on-prompt" in flags:
                sys.stderr.write("fatal crash during prompt\\n")
                sys.stderr.flush()
                sys.exit(2)

            if flags & {"--slow-cancel", "--ignore-cancel"}:
                update(sid, chunk("agent_message_chunk", "partial "))
                for line in sys.stdin:
                    if json.loads(line).get("method") == "session/cancel":
                        record({"event": "session/cancel", "sessionId": sid})
                        if "--ignore-cancel" in flags:
                            update(sid, chunk("agent_message_chunk", "stale"))
                        else:
                            reply(req_id, {"stopReason": "cancelled"})
                        break
                continue

            update(sid, chunk("agent_thought_chunk", "thinking..."))
            update(sid, {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-1",
                "title": "read_file: README.md",
                "kind": "read",
                "status": "in_progress",
                "rawInput": {"path": "README.md"},
            })

            perm_note = ""
            if "--ask-permission" in flags:
                send({"id": 9001, "method": "session/request_permission", "params": {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "tc-1",
                        "title": "Run shell command: ls",
                        "kind": "execute",
                        "rawInput": {"command": "ls"},
                    },
                    "options": [
                        {"optionId": "allow-once", "name": "Allow once", "kind": "allow_once"},
                        {"optionId": "reject-once", "name": "Reject", "kind": "reject_once"},
                    ],
                }})
                resp = json.loads(sys.stdin.readline())
                record({"event": "permission_response", "response": resp})
                outcome = (resp.get("result") or {}).get("outcome") or {}
                if outcome.get("outcome") == "cancelled":
                    cancel = json.loads(sys.stdin.readline())
                    record({"event": cancel.get("method"), "sessionId": sid})
                    reply(req_id, {"stopReason": "cancelled"})
                    continue
                perm_note = f" [perm:{outcome.get('outcome')}:{outcome.get('optionId', '')}]"

            update(sid, {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-1",
                "status": "completed",
                "content": [{"type": "content", "content": {"type": "text", "text": "ok"}}],
            })
            settings = f"{state['model']}/{state['mode']}/{state['thought_level']}"
            update(sid, chunk("agent_message_chunk", f"echo({settings}): {user_text}{perm_note}"))
            reply(req_id, {"stopReason": "end_turn"})
    """
)


@pytest.fixture
def fake_acp_script(tmp_path: Path) -> Path:
    script = tmp_path / "fake_acp_agent.py"
    script.write_text(_FAKE_ACP_AGENT_SCRIPT, encoding="utf-8")
    return script


@pytest.fixture
def event_log(tmp_path: Path) -> Path:
    return tmp_path / "events.jsonl"


@pytest.fixture
def open_session(fake_acp_script: Path, tmp_path: Path):
    @contextlib.contextmanager
    def _open(*flags: str, **client_kwargs):
        with AcpRpcClient(
            [sys.executable, str(fake_acp_script), *flags],
            cwd=tmp_path,
            **client_kwargs,
        ) as client:
            client.new_session(cwd=tmp_path)
            yield client

    return _open


@pytest.fixture
def tty(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)


@pytest.fixture
def config_home(tmp_path: Path, monkeypatch) -> Path:
    """Point the global config at an empty folder, so the developer's own config can't leak in."""
    home = tmp_path / "global"
    home.mkdir()
    monkeypatch.setattr("swival.config.global_config_dir", lambda: home)
    return home


def run_main(monkeypatch, base_dir: Path, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["swival", "--base-dir", str(base_dir), *argv])
    with pytest.raises(SystemExit) as exc:
        agent.main()
    return exc.value.code


def read_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def interrupt_on_first_chunk(channel: str, _text: str) -> None:
    if channel == "answer":
        raise KeyboardInterrupt


class TestAcpRpcClient:
    def test_handshake_session_and_prompt(
        self, open_session, tmp_path: Path, event_log: Path
    ):
        log_file = tmp_path / "acp.log"
        chunks: list[tuple[str, str]] = []
        updates: list[dict] = []
        with open_session(
            "--event-log", str(event_log), log_path=str(log_file)
        ) as client:
            assert client.agent_info == {"name": "Fake ACP Agent", "version": "1.2.3"}
            assert client.protocol_version == 1
            assert client.is_alive
            assert client.session_id == "sess-1"
            assert client.current_model_label() == "gemini-4-neon"
            assert client.current_mode_label() == "default"
            assert client.current_thought_level() == "high"
            assert client.tier_label() == "Google AI Ultra"

            res = client.prompt(
                "hello world",
                on_chunk=lambda *chunk: chunks.append(chunk),
                on_update=updates.append,
            )
            assert res.stop_reason == STOP_END_TURN
            assert not res.cancelled
            assert res.text == "echo(gemini-4-neon/default/high): hello world"
            assert res.thought == "thinking..."
            assert chunks == [("reasoning", res.thought), ("answer", res.text)]
            assert [u["sessionUpdate"] for u in updates] == [
                UPDATE_TOOL_CALL,
                UPDATE_TOOL_CALL_UPDATE,
            ]
            assert client.context_usage() == (1200, 100000)
            assert client.agent_commands() == [("/compact", "Compact context")]

        log_text = log_file.read_text(encoding="utf-8")
        assert "send:" in log_text
        assert "recv:" in log_text
        assert '"method":"initialize"' in log_text

        init_ev = next(e for e in read_events(event_log) if e["event"] == "initialize")
        if sys.platform != "win32":
            assert init_ev["pgid"] == init_ev["pid"]
            assert init_ev["pgid"] != os.getpgrp()

    def test_each_client_writes_its_own_log(self, open_session, tmp_path: Path):
        first, second = tmp_path / "first.log", tmp_path / "second.log"
        with (
            open_session("--ask-permission", log_path=str(first)),
            open_session(log_path=str(second)),
        ):
            pass
        assert "--ask-permission" in first.read_text(encoding="utf-8")
        assert "--ask-permission" not in second.read_text(encoding="utf-8")

    def test_set_model_falls_back_to_session_set_model(self, open_session):
        with open_session() as client:
            assert client.set_model("gemini-4-neon-high") == "gemini-4-neon-high"
            assert client.models["currentModelId"] == "gemini-4-neon-high"

    def test_permission_request_selected_and_declined(self, open_session):
        seen_params: list[dict] = []

        def approve(params: dict) -> dict:
            seen_params.append(params)
            return permission_selected_result("allow-once")

        with open_session("--ask-permission") as client:
            res = client.prompt("run ls", on_permission=approve)
            assert len(seen_params) == 1
            assert seen_params[0]["toolCall"]["kind"] == "execute"
            assert "[perm:selected:allow-once]" in res.text

            res2 = client.prompt(
                "run ls again",
                on_permission=lambda _p: permission_selected_result("reject-once"),
            )
            assert "[perm:selected:reject-once]" in res2.text

    def test_ctrl_c_at_permission_prompt_resolves_cancelled(
        self, open_session, event_log: Path
    ):
        def interrupt_at_perm(_params: dict) -> dict:
            raise KeyboardInterrupt

        with open_session("--ask-permission", "--event-log", str(event_log)) as client:
            res = client.prompt("run ls", on_permission=interrupt_at_perm)
            assert res.cancelled is True
            assert res.stop_reason == STOP_CANCELLED

        events = read_events(event_log)
        perm_resp = next(e for e in events if e["event"] == "permission_response")
        assert perm_resp["response"]["id"] == 9001
        assert perm_resp["response"]["result"] == CANCELLED
        assert any(e["event"] == "session/cancel" for e in events)

    def test_keyboard_interrupt_sends_session_cancel(
        self, open_session, event_log: Path, monkeypatch
    ):
        monkeypatch.setattr(acp_client_mod, "_CANCEL_DRAIN_TIMEOUT", 1.0)
        with open_session("--slow-cancel", "--event-log", str(event_log)) as client:
            res = client.prompt("slow task", on_chunk=interrupt_on_first_chunk)
            assert res.cancelled is True
            assert res.stop_reason == STOP_CANCELLED
            assert res.text == "partial "
            assert client._abandoned_prompt_id is None

        assert {"event": "session/cancel", "sessionId": "sess-1"} in read_events(
            event_log
        )

    def test_prompt_refused_until_ignored_cancel_settles(
        self, open_session, monkeypatch
    ):
        monkeypatch.setattr(acp_client_mod, "_CANCEL_DRAIN_TIMEOUT", 0.05)
        with open_session("--ignore-cancel") as client:
            res = client.prompt("stuck task", on_chunk=interrupt_on_first_chunk)
            assert res.cancelled is True
            with pytest.raises(AcpClientError, match="still finishing"):
                client.prompt("next task")

    def test_auth_required_error(self, fake_acp_script: Path, tmp_path: Path):
        with AcpRpcClient(
            [sys.executable, str(fake_acp_script), "--require-auth"], cwd=tmp_path
        ) as client:
            with pytest.raises(AcpAuthRequiredError):
                client.new_session(cwd=tmp_path)

    def test_missing_command_raises_clean_error(self, tmp_path: Path):
        missing = str(tmp_path / "definitely-not-a-real-acp-binary-xyz")
        client = AcpRpcClient(missing, cwd=tmp_path)
        with pytest.raises(AcpClientError, match="not found"):
            client.start()

    def test_server_crash_surfaces_stderr_and_restarts_on_new(
        self, open_session, tmp_path: Path, capsys
    ):
        with open_session("--crash-on-prompt") as client:
            with pytest.raises(AcpClientError, match="fatal crash during prompt"):
                client.prompt("boom")
            assert not client.is_alive

            def turn_error(*, repl: bool) -> str:
                rc = _run_turn(
                    client, "again", verbose=False, show_thinking=False, repl=repl
                )
                assert rc == 1
                return capsys.readouterr().err

            assert "/new" not in turn_error(repl=False)
            assert "Type /new to restart it" in turn_error(repl=True)

            assert _handle_local_command("/new", client, tmp_path) == (True, False)
            assert client.is_alive
            assert client.session_id == "sess-1"

    def test_new_session_closes_previous_session(self, open_session, event_log: Path):
        with open_session("--event-log", str(event_log)) as client:
            assert client.session_id == "sess-1"
            client.new_session()
            assert client.session_id == "sess-2"

        assert {"event": "session/close", "sessionId": "sess-1"} in read_events(
            event_log
        )


@pytest.fixture
def repl_backend(monkeypatch):
    """A real REPL front end installed as the live display backend."""
    from conftest import styled_console
    from swival import fmt
    from swival.repl_ui import ReplUI

    monkeypatch.setattr(fmt, "_console", styled_console(io.StringIO()))
    ui = ReplUI(has_conversation=lambda: False)
    fmt.set_live_backend(ui)
    yield ui
    fmt.set_live_backend(None)


def _shown(ui) -> str:
    from rich.text import Text
    from swival.repl_ui import _render_ansi

    (slot,) = ui.slots()
    return Text.from_ansi(_render_ansi(slot.render(80, 5), 80)).plain


def _tool_call(tc_id: str, title: str, **extra) -> dict:
    return {
        "sessionUpdate": UPDATE_TOOL_CALL,
        "toolCallId": tc_id,
        "title": title,
        **extra,
    }


def _tool_done(tc_id: str) -> dict:
    return {
        "sessionUpdate": UPDATE_TOOL_CALL_UPDATE,
        "toolCallId": tc_id,
        "status": TOOL_STATUS_COMPLETED,
    }


class TestTurnView:
    def test_spinner_follows_plan_and_tool_updates(self, monkeypatch):
        from conftest import styled_console
        from swival import fmt

        events: list[tuple[str, tuple]] = []

        class _Backend:
            def __getattr__(self, name):
                @contextlib.contextmanager
                def display(*args):
                    events.append((name, args[:2]))
                    yield lambda *_a, **_kw: None

                return display

        monkeypatch.setattr(fmt, "_console", styled_console(io.StringIO()))
        fmt.set_live_backend(_Backend())
        try:
            with _TurnView(
                verbose=False,
                show_thinking=False,
                live=True,
                prompt_text="fix auth bug",
            ) as view:
                assert events[-1] == (
                    "input_marquee_then_spinner",
                    ("fix auth bug", "Thinking"),
                )
                view.on_update({"sessionUpdate": UPDATE_PLAN, "entries": []})
                assert events[-1] == ("llm_spinner", ("Thinking",))
                view.on_update(_tool_call("tc-1", "Read (notes.md)"))
                assert events[-1] == ("step_spinner", ("Running Read (notes.md)",))
                view.on_update(_tool_done("tc-1"))
                assert events[-1] == ("llm_spinner", ("Thinking",))
                view.on_chunk("answer", "Done.")
                assert events[-1][0] == "stream_channels"
        finally:
            fmt.set_live_backend(None)

    def test_tool_title_survives_spinner_phase_change(self, repl_backend, monkeypatch):
        from swival import fmt

        monkeypatch.setattr(fmt, "animations_enabled", lambda: True)
        with _TurnView(verbose=False, show_thinking=False, live=True) as view:
            view.on_update(_tool_call("tc-1", "Read (notes.md)"))
            (slot,) = repl_backend.slots()
            for age in (0.0, 5.0):
                slot.started = time.monotonic() - age
                shown = _shown(repl_backend)
                assert "Running Read (notes.md)" in shown
                assert "Thinking" not in shown and "Reasoning" not in shown

    def test_odd_tool_status_does_not_break_the_turn(self, repl_backend):
        with _TurnView(verbose=False, show_thinking=False, live=True) as view:
            view.on_update(_tool_call("tc-1", "Read notes", status=["odd"]))
            assert "Running Read notes" in _shown(repl_backend)

    def test_tools_reported_already_finished_never_show_as_running(self, repl_backend):
        with _TurnView(verbose=False, show_thinking=True, live=True) as view:
            for status in (TOOL_STATUS_COMPLETED, TOOL_STATUS_FAILED):
                view.on_update(_tool_call(status, "Read notes", status=status))
                shown = _shown(repl_backend)
                assert "Running Read notes" not in shown and "Thinking" in shown

    def test_reasoning_from_before_a_tool_call_is_dropped(self, repl_backend):
        with _TurnView(verbose=False, show_thinking=True, live=True) as view:
            view.on_chunk("reasoning", "Old pre-tool reasoning.")
            assert "Old pre-tool reasoning." in _shown(repl_backend)
            view.on_update(_tool_call("tc-live", "Read (notes.md)"))
            shown = _shown(repl_backend)
            assert "Old pre-tool reasoning." not in shown
            assert "Running Read (notes.md)" in shown
            view.on_update(_tool_done("tc-live"))
            assert "Thinking" in _shown(repl_backend)
            view.on_chunk("answer", "Final answer.")
            shown = _shown(repl_backend)
            assert "Final answer." in shown and "Old pre-tool reasoning." not in shown

    def test_late_title_update_does_not_revive_a_finished_tool(self, repl_backend):
        with _TurnView(verbose=False, show_thinking=False, live=True) as view:
            view.on_update(_tool_call("tc-1", "Read notes"))
            view.on_update(_tool_done("tc-1"))
            view.on_update(
                {
                    "sessionUpdate": UPDATE_TOOL_CALL_UPDATE,
                    "toolCallId": "tc-1",
                    "title": "Read notes again",
                }
            )
            assert "Running" not in _shown(repl_backend)

    def test_progress_on_a_running_tool_keeps_its_reasoning(self, repl_backend):
        with _TurnView(verbose=False, show_thinking=True, live=True) as view:
            view.on_update(_tool_call("tc-1", "Read notes"))
            view.on_chunk("reasoning", "Looking at the notes. ")
            view.on_update(
                {
                    "sessionUpdate": UPDATE_TOOL_CALL_UPDATE,
                    "toolCallId": "tc-1",
                    "status": "in_progress",
                }
            )
            view.on_chunk("reasoning", "Still going.")
            assert "Looking at the notes. Still going." in _shown(repl_backend)

    def test_plan_update_keeps_the_reasoning_stream(self, repl_backend):
        with _TurnView(verbose=False, show_thinking=True, live=True) as view:
            view.on_chunk("reasoning", "Earlier reasoning. ")
            view.on_update(
                {
                    "sessionUpdate": UPDATE_PLAN,
                    "entries": [{"status": "in_progress", "content": "step"}],
                }
            )
            assert "Earlier reasoning." in _shown(repl_backend)
            view.on_chunk("reasoning", "More reasoning.")
            assert "Earlier reasoning. More reasoning." in _shown(repl_backend)

    def test_tool_finishing_after_the_answer_started_keeps_the_stream(
        self, repl_backend
    ):
        with _TurnView(verbose=False, show_thinking=True, live=True) as view:
            view.on_update(_tool_call("tc-late", "Read notes", status="in_progress"))
            view.on_chunk("answer", "Here are the results.")
            view.on_update(_tool_done("tc-late"))
            shown = _shown(repl_backend)
            assert "Here are the results." in shown and "Thinking" not in shown
            view.on_chunk("answer", " More details.")
            assert "Here are the results. More details." in _shown(repl_backend)


class TestPermissionPromptAndCommands:
    @pytest.mark.parametrize(
        "answer, chosen",
        [
            ("1", "allow-once"),
            ("n", "reject-once"),
            ("", "reject-once"),
            (None, "reject-once"),
        ],
    )
    def test_interactive_permission_prompt(self, answer: str | None, chosen: str):
        params = {
            "toolCall": {"title": "Edit foo.py", "kind": "edit"},
            "options": [
                {
                    "optionId": "allow-once",
                    "name": "Allow once",
                    "kind": PERM_ALLOW_ONCE,
                },
                {"optionId": "reject-once", "name": "Reject", "kind": PERM_REJECT_ONCE},
            ],
        }

        def read_line(_prompt: str) -> str:
            if answer is None:
                raise EOFError
            return answer + "\n"

        assert _prompt_permission_interactive(
            params, input_fn=read_line
        ) == permission_selected_result(chosen)

    def test_local_commands_and_agent_passthrough(
        self, open_session, tmp_path: Path, capsys
    ):
        with open_session() as client:

            def run(line: str) -> tuple[bool, bool]:
                return _handle_local_command(line, client, tmp_path)

            assert run("/help") == (True, False)
            assert run("/status") == (True, False)
            assert run("/model gemini-4-carbon") == (True, False)
            assert client.current_model_label() == "gemini-4-carbon"
            assert run("/mode plan") == (True, False)
            assert client.current_mode_label() == "plan"
            assert run("/effort xhigh") == (True, False)
            assert client.current_thought_level() == "xhigh"
            assert run("/reasoning high") == (True, False)
            assert client.current_thought_level() == "high"
            assert run("/new") == (True, False)
            assert client.session_id == "sess-2"
            # The options picked above survive /new and /clear.
            assert client.current_model_label() == "gemini-4-carbon"
            assert client.current_mode_label() == "plan"
            assert client.current_thought_level() == "high"
            assert run("/clear") == (True, False)
            assert client.session_id == "sess-3"
            assert client.current_model_label() == "gemini-4-carbon"
            assert client.current_mode_label() == "plan"
            assert client.current_thought_level() == "high"
            assert run("/exit") == (True, True)
            # Agent-advertised slash commands are forwarded.
            assert run("/compact") == (False, False)
            assert run("/COMPACT now") == (False, False)
            # Swival commands not advertised by the agent are rejected locally.
            capsys.readouterr()
            assert run("/save") == (True, False)
            assert "not supported in ACP client mode" in capsys.readouterr().err
            # Unrecognized slash commands are rejected locally, not forwarded.
            assert run("/unknown-cmd") == (True, False)
            assert "Unknown command /unknown-cmd" in capsys.readouterr().err
            # Paths and bare "/" stay plain text.
            assert run("/etc/hosts check this") == (False, False)
            assert run("/") == (False, False)

    def test_help_hides_agent_commands_shadowed_by_local(self, capsys, tmp_path: Path):
        client = AcpRpcClient("unused")
        client.available_commands = [
            {"name": "clear", "description": "Remote clear"},
            {"name": "compact", "description": "Compact context"},
        ]
        assert _handle_local_command("/help", client, tmp_path) == (True, False)
        err = capsys.readouterr().err
        assert "Remote clear" not in err
        assert "/compact" in err

    def test_copy_copies_last_answer_and_resets_on_clear(
        self, open_session, tmp_path: Path, monkeypatch
    ):
        copied: list[str | None] = []
        monkeypatch.setattr("swival.acp_client.copy_to_clipboard", copied.append)
        with open_session() as client:
            assert _handle_local_command("/copy", client, tmp_path) == (True, False)
            assert copied == [None]

            result = client.prompt("hello")
            assert result.text
            assert _handle_local_command("/copy", client, tmp_path) == (True, False)
            assert copied[-1] == result.text

            assert _handle_local_command("/clear", client, tmp_path) == (True, False)
            assert _handle_local_command("/copy", client, tmp_path) == (True, False)
            assert copied[-1] is None

    def test_unadvertised_commands_forwarded_until_agent_sends_list(
        self, tmp_path: Path, capsys
    ):
        client = AcpRpcClient("unused")
        assert client.advertised_commands() is None
        # Before any available_commands_update, non-local slash commands pass through.
        assert _handle_local_command("/compact", client, tmp_path) == (False, False)
        assert _handle_local_command("/custom", client, tmp_path) == (False, False)
        # Local commands still run locally.
        assert _handle_local_command("/help", client, tmp_path) == (True, False)

        # Once the agent advertises a list (even empty), unknown commands are rejected.
        client.available_commands = []
        assert client.advertised_commands() == set()
        capsys.readouterr()
        assert _handle_local_command("/compact", client, tmp_path) == (True, False)
        assert "not supported in ACP client mode" in capsys.readouterr().err
        assert _handle_local_command("/custom", client, tmp_path) == (True, False)
        assert "Unknown command /custom" in capsys.readouterr().err

    def test_stale_session_updates_and_permissions_are_ignored(self, monkeypatch):
        client = AcpRpcClient("unused")
        client.session_id = "sess-2"
        client._closed_session_ids.add("sess-1")
        usage = {"sessionUpdate": "usage_update", "used": 99999, "size": 100000}

        client._handle_session_update({"sessionId": "sess-1", "update": usage})
        assert client.usage == {}
        client._handle_session_update({"sessionId": "sess-2", "update": usage})
        assert client.usage == {"used": 99999, "size": 100000}

        sent: list[dict] = []

        async def capture(payload: dict) -> None:
            sent.append(payload)

        monkeypatch.setattr(client, "_send_frame", capture)
        client._turn_queue = queue.Queue()
        request = JsonRpcRequest(
            method="session/request_permission",
            params={"sessionId": "sess-1", "options": []},
            id=7,
        )
        asyncio.run(client._handle_permission_rpc(request))
        assert sent == [{"jsonrpc": "2.0", "id": 7, "result": CANCELLED}]
        assert client._turn_queue.empty()

    def test_completer_offers_local_agent_models_and_modes(self):
        client = AcpRpcClient("unused")
        client.config_options = [
            {
                "id": "model",
                "options": [{"value": "gemini-4-neon"}, {"value": "gemini-4-carbon"}],
            },
            {"id": "mode", "options": [{"value": "default"}, {"value": "auto"}]},
        ]
        client.available_commands = [{"name": "compact"}]
        completer = AcpCompleter(client)

        def complete(text: str) -> list[str]:
            return [c.text for c in completer.get_completions(Document(text), None)]

        assert {"/model", "/mode", "/clear", "/copy", "/reasoning", "/compact"} <= set(
            complete("/")
        )
        assert complete("/model gem") == ["gemini-4-neon", "gemini-4-carbon"]
        assert complete("/mode ") == ["default", "auto"]


class TestRunAcpClientAndCli:
    def test_requires_tty_on_stdin_and_stderr(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
        monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
        rc = run_acp_client(
            command="unused", base_dir=tmp_path, question="hello", verbose=False
        )
        assert rc == 1

    def test_invalid_initial_model_fails_even_when_quiet(
        self, fake_acp_script: Path, tmp_path: Path, tty
    ):
        rc = run_acp_client(
            command=[sys.executable, str(fake_acp_script)],
            base_dir=tmp_path,
            question="hello",
            model="nonexistent-model-xyz",
            verbose=False,
        )
        assert rc == 1

    def test_top_level_acp_agent_is_ignored(self, tmp_path: Path, config_home, capsys):
        (tmp_path / "swival.toml").write_text(
            'acp_agent = "agy acp"\n', encoding="utf-8"
        )
        assert "acp_agent" not in load_config(tmp_path)
        assert "unknown config key 'acp_agent'" in capsys.readouterr().err

    @pytest.mark.parametrize(
        ("global_toml", "project_toml", "error"),
        [
            (
                "",
                'active_profile = "agy"\n[profiles.agy]\nacp_agent = "agy acp"\n',
                "active_profile can't point to the ACP profile",
            ),
            (
                "",
                '[profiles.agy]\nacp_agent = "agy acp"\nprovider = "google"\n',
                "can't also set provider",
            ),
            (
                '[profiles.agy]\nprovider = "google"\n',
                '[profiles.agy]\nacp_agent = "agy acp"\n',
                "can't also set provider",
            ),
            (
                "",
                '[profiles.llm]\nprovider = "google"\nacp_mode = "plan"\n',
                "'acp_mode' only works",
            ),
        ],
        ids=["active-profile", "with-provider", "merged-provider", "acp-mode-on-llm"],
    )
    def test_config_rejects_mixed_acp_profiles(
        self, tmp_path: Path, config_home, global_toml, project_toml, error
    ):
        (config_home / "config.toml").write_text(global_toml, encoding="utf-8")
        (tmp_path / "swival.toml").write_text(project_toml, encoding="utf-8")
        with pytest.raises(ConfigError, match=error):
            load_config(tmp_path)

    def test_cli_launch_ignores_llm_settings_from_config(
        self,
        fake_acp_script: Path,
        tmp_path: Path,
        config_home,
        monkeypatch,
        capsys,
    ):
        # capsys swaps the streams once the test starts, so the terminal can only be faked from here.
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
        # These are meant for Swival's own LLM, so they must neither reach the agent nor block it.
        (config_home / "config.toml").write_text(
            'model = "gpt-top"\nnetwork = "none"\n', encoding="utf-8"
        )
        agent_cmd = f"{sys.executable} {fake_acp_script}"

        assert (
            run_main(monkeypatch, tmp_path, "--acp-agent", agent_cmd, "-q", "hi") == 0
        )
        assert capsys.readouterr().out.strip() == "echo(gemini-4-neon/default/high): hi"

        (tmp_path / "swival.toml").write_text(
            f'[profiles.agy]\nacp_agent = "{agent_cmd}"\nmodel = "gemini-4-carbon"\n'
            'acp_mode = "auto"\nreasoning_effort = "xhigh"\n',
            encoding="utf-8",
        )
        assert run_main(monkeypatch, tmp_path, "--profile", "agy", "-q", "hi") == 0
        assert capsys.readouterr().out.strip() == "echo(gemini-4-carbon/auto/xhigh): hi"

    @pytest.mark.parametrize(
        ("project_toml", "argv", "error"),
        [
            ("", ["--acp-agent", "agy acp", "--acp"], "--acp can't be used"),
            (
                "",
                ["--acp-agent", "agy acp", "--files", "none"],
                "--files can't be used",
            ),
            (
                "",
                ["--acp-agent", "agy acp", "--report", "r.json"],
                "--report can't be used",
            ),
            (
                '[profiles.llm]\nprovider = "google"\n',
                ["--profile", "llm", "--acp-agent", "agy acp"],
                "--profile llm is not an ACP profile",
            ),
            (
                'sandbox = "nono"\n',
                ["--acp-agent", "agy acp"],
                'sandbox = "nono" from your config',
            ),
            ("", ["--acp-agent", ""], "--acp-agent needs a command"),
            ("", ["--acp-mode", "plan", "hi"], "--acp-mode only works"),
            (
                "",
                ["--reviewer-mode", "--acp-agent", "agy acp", "{dir}"],
                "--reviewer-mode can't be used with an ACP agent",
            ),
        ],
        ids=[
            "acp-server",
            "unset-default",
            "none-default",
            "llm-profile",
            "config-nono",
            "empty-command",
            "mode-without-agent",
            "reviewer-mode",
        ],
    )
    def test_cli_rejects_what_an_acp_agent_cannot_use(
        self,
        tmp_path: Path,
        config_home,
        monkeypatch,
        capsys,
        project_toml,
        argv,
        error,
    ):
        (tmp_path / "swival.toml").write_text(project_toml, encoding="utf-8")
        argv = [a.replace("{dir}", str(tmp_path)) for a in argv]
        assert run_main(monkeypatch, tmp_path, *argv) == 2
        assert error in capsys.readouterr().err

    def test_list_profiles_works_with_an_acp_profile_selected(
        self, tmp_path: Path, config_home, monkeypatch, capsys
    ):
        (tmp_path / "swival.toml").write_text(
            '[profiles.agy]\nacp_agent = "agy acp"\n', encoding="utf-8"
        )
        assert (
            run_main(monkeypatch, tmp_path, "--list-profiles", "--profile", "agy") == 0
        )
        assert "agent=agy acp" in capsys.readouterr().out

    @pytest.mark.parametrize("advertised", [True, False])
    def test_instructions_sent_only_when_supported(
        self, open_session, event_log: Path, tmp_path: Path, advertised: bool
    ):
        flags = ["--system-prompt-append"] if advertised else []
        with open_session(
            *flags,
            "--event-log",
            str(event_log),
            system_prompt_append="Always use uv.",
        ) as client:
            assert client.supports_system_prompt_append() is advertised
            client.new_session(cwd=tmp_path)

        new_events = [e for e in read_events(event_log) if e["event"] == "session/new"]
        assert [e["has_meta"] for e in new_events] == [advertised, advertised]
        expected_meta = (
            {"antigravity": {"systemPrompt": {"append": "Always use uv."}}}
            if advertised
            else None
        )
        assert [e["meta"] for e in new_events] == [expected_meta, expected_meta]

    @pytest.mark.parametrize("disable_flag", [False, True])
    def test_cli_forwards_user_and_global_agents_md_without_project(
        self,
        fake_acp_script: Path,
        tmp_path: Path,
        config_home: Path,
        event_log: Path,
        tty,
        monkeypatch,
        disable_flag: bool,
    ):
        (config_home / "AGENTS.md").write_text(
            "<!-- secret comment -->\nPrefer concise answers.\n", encoding="utf-8"
        )
        global_agents = tmp_path / "cross_agent" / "AGENTS.md"
        global_agents.parent.mkdir()
        global_agents.write_text("Use uv everywhere.\n", encoding="utf-8")
        monkeypatch.setattr(
            "swival.instructions.global_agents_md_path", lambda: global_agents
        )
        # Project AGENTS.md is loaded by the agent itself, so Swival must not forward it.
        (tmp_path / "AGENTS.md").write_text("Project only rule.\n", encoding="utf-8")

        cmd = (
            f"{sys.executable} {fake_acp_script} "
            f"--system-prompt-append --event-log {event_log}"
        )
        argv = ["--acp-agent", cmd, "--quiet"]
        if disable_flag:
            argv.append("--no-instructions")
        argv.append("hi")

        assert run_main(monkeypatch, tmp_path, *argv) == 0
        ev = next(e for e in read_events(event_log) if e["event"] == "session/new")
        if disable_flag:
            assert ev["has_meta"] is False
            return
        assert ev["has_meta"] is True
        appended = ev["meta"]["antigravity"]["systemPrompt"]["append"]
        assert "Prefer concise answers." in appended
        assert "Use uv everywhere." in appended
        assert "secret comment" not in appended
        assert "Project only rule." not in appended

    def test_cli_rejects_oversized_user_agents_md(
        self,
        fake_acp_script: Path,
        tmp_path: Path,
        config_home: Path,
        tty,
        monkeypatch,
    ):
        from swival.instructions import MAX_INSTRUCTION_FILE_BYTES

        (config_home / "AGENTS.md").write_bytes(b"a" * (MAX_INSTRUCTION_FILE_BYTES + 1))
        cmd = f"{sys.executable} {fake_acp_script} --system-prompt-append"
        assert run_main(monkeypatch, tmp_path, "--acp-agent", cmd, "--quiet", "hi") == 1

    def test_acp_client_connects_to_swival_acp_server(self, tmp_path: Path):
        swival_bin = str(Path(sys.executable).parent / "swival")
        echo_model = f"{sys.executable} -c \"print('hello from swival server')\""
        with AcpRpcClient(
            [
                swival_bin,
                "--acp",
                "--provider",
                "command",
                "--model",
                echo_model,
                "--commands",
                "none",
                "--files",
                "none",
                "--no-instructions",
                "--no-skills",
                "--no-history",
                "--no-memory",
                "--no-continue",
                "--no-mcp",
                "--no-a2a",
            ],
            cwd=tmp_path,
        ) as client:
            client.new_session(cwd=tmp_path)
            res = client.prompt("say hi")
            assert res.stop_reason == STOP_END_TURN
            assert "hello from swival server" in res.text
