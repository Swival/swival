"""Drive an external ACP agent from Swival's terminal.

Swival spawns the agent (for example `agy acp` or `swival --acp`), keeps one JSON-RPC session open over its stdin and stdout, and shows the agent's answers, thinking and tool activity in its usual UI.
The user answers tool permission requests, and Ctrl-C cancels the current turn.
"""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import contextlib
import functools
import itertools
import json
import logging
import os
import queue
import shlex
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from prompt_toolkit.completion import Completer, Completion, PathCompleter
from prompt_toolkit.document import Document

from . import __version__, fmt
from ._env import child_env
from .acp_types import (
    ERROR_AUTH_REQUIRED,
    ERROR_METHOD_NOT_FOUND,
    LINE_LIMIT,
    METHOD_INITIALIZE,
    METHOD_SESSION_CANCEL,
    METHOD_SESSION_CLOSE,
    METHOD_SESSION_NEW,
    METHOD_SESSION_PROMPT,
    METHOD_SESSION_REQUEST_PERMISSION,
    METHOD_SESSION_SET_CONFIG_OPTION,
    METHOD_SESSION_SET_MODE,
    METHOD_SESSION_SET_MODEL,
    METHOD_SESSION_UPDATE,
    PERM_ALLOW_ALWAYS,
    PERM_ALLOW_ONCE,
    PERM_REJECT_ALWAYS,
    PERM_REJECT_ONCE,
    PROTOCOL_VERSION,
    STOP_CANCELLED,
    STOP_END_TURN,
    TOOL_STATUS_COMPLETED,
    TOOL_STATUS_FAILED,
    UPDATE_AGENT_MESSAGE_CHUNK,
    UPDATE_AGENT_THOUGHT_CHUNK,
    UPDATE_AVAILABLE_COMMANDS,
    UPDATE_CONFIG_OPTION,
    UPDATE_CURRENT_MODE,
    UPDATE_PLAN,
    UPDATE_TOOL_CALL,
    UPDATE_TOOL_CALL_UPDATE,
    UPDATE_USAGE,
    JsonRpcRequest,
    JsonRpcResponse,
    decode_wire_message,
    encode_message,
    extract_update_text,
    make_error,
    make_notification,
    make_request,
    make_result,
    permission_cancelled_result,
    permission_selected_result,
)
from .completer import find_file_prefix
from .input_commands import EXIT_COMMANDS, INPUT_COMMANDS
from .instructions import InstructionSet
from .repl_ui import ReplUI, copy_to_clipboard

# Wire traffic only ever goes to the --acp-log file, never to the application's logging.
# Each client logs through its own child logger, so two clients never share a log file.
logger = logging.getLogger(__name__)
logger.propagate = False
logger.setLevel(logging.INFO)
logger.addHandler(logging.NullHandler())
_client_numbers = itertools.count(1)

_RPC_TIMEOUT = 60.0
_CANCEL_DRAIN_TIMEOUT = 5.0
_CLOSE_TIMEOUT = 3.0
# Waits on the turn queue are sliced so Ctrl-C is noticed promptly on every platform.
_TURN_POLL = 0.5
_STDERR_RING_MAX = 50
_TOOL_PREVIEW_MAX = 200

_OPTION_NOUNS = {"model": "model", "mode": "mode", "thought_level": "thinking level"}

_PLAN_MARKERS = {"completed": "[x]", "in_progress": "[>]"}

# Agents disagree on how to spell a cancelled tool call, so accept both.
# A tuple, not a set, because a buggy agent may send a status that can't be hashed.
_TOOL_DONE_STATUSES = (
    TOOL_STATUS_COMPLETED,
    TOOL_STATUS_FAILED,
    "cancelled",
    "canceled",
)

_CHUNK_CHANNELS = {
    UPDATE_AGENT_MESSAGE_CHUNK: "answer",
    UPDATE_AGENT_THOUGHT_CHUNK: "reasoning",
}


class AcpClientError(Exception):
    """Something went wrong talking to the agent.

    The message is shown to the user as is.
    """


class AcpAuthRequiredError(AcpClientError):
    """The agent wants the user to sign in before it opens a session."""


@dataclass
class AcpPromptResult:
    stop_reason: str = STOP_END_TURN
    text: str = ""
    thought: str = ""
    cancelled: bool = False


@dataclass
class _TurnEvent:
    kind: str  # "update", "permission" or "done"
    payload: dict
    answer: asyncio.Future | None = None


_TURN_DONE = _TurnEvent("done", {})


def _dicts(value: Any) -> list[dict]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _as_dict(value: Any) -> dict:
    return dict(value) if isinstance(value, dict) else {}


def _option_matches(opt: dict, key: str) -> bool:
    return opt.get("category") == key or opt.get("id") == key


def _parse_agent_command(command: str | list[str]) -> list[str]:
    if isinstance(command, list):
        argv = [str(part) for part in command if str(part)]
    elif isinstance(command, str):
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            raise AcpClientError(f"invalid ACP agent command: {exc}") from exc
    else:
        raise AcpClientError("ACP agent command must be a string or list of arguments")
    if not argv:
        raise AcpClientError("ACP agent command is empty")
    return argv


def _stop_process_group(proc: asyncio.subprocess.Process, *, force: bool) -> None:
    """Stop the agent's whole process group, so the helpers it started go away too.

    The group can still be signaled after its leader has exited.
    Windows has no process groups or SIGKILL, so only the agent itself is stopped there.
    """
    if sys.platform != "win32" and proc.pid:
        try:
            os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)
            return
        except OSError:
            pass
    if proc.returncode is not None:
        return
    try:
        if force:
            proc.kill()
        else:
            proc.terminate()
    except ProcessLookupError:
        pass


class AcpRpcClient:
    """Synchronous ACP client.

    All JSON-RPC traffic runs on a private event loop thread.
    prompt() calls its callbacks on the caller's thread, so they can draw on the terminal and Ctrl-C reaches them like anywhere else.
    """

    def __init__(
        self,
        command: str | list[str],
        *,
        cwd: str | Path | None = None,
        log_path: str | None = None,
        system_prompt_append: str | None = None,
    ) -> None:
        self._argv = _parse_agent_command(command)
        self._cwd = str(Path(cwd or os.getcwd()).resolve())
        self._log_path = log_path
        self._system_prompt_append = system_prompt_append or None
        self._log = logger.getChild(f"client{next(_client_numbers)}")
        self._log_handler: logging.Handler | None = None
        self._state_lock = threading.Lock()
        # The model, mode and thinking level the user picked, so a new session can get them back.
        self._wanted: dict[str, str] = {}
        self._reset_connection_state()

    def _reset_connection_state(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._write_lock: asyncio.Lock | None = None
        self._stdout_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self._bg_tasks: set[asyncio.Task] = set()
        self._request_ids = itertools.count(1)
        self._pending: dict[int, asyncio.Future] = {}
        # A cancelled prompt the agent has not answered yet.
        # Until it does, its late updates are dropped and no new prompt can start.
        self._abandoned_prompt_id: int | None = None
        # Updates for a new session can arrive before session/new returns its id.
        # Messages from old sessions are therefore recognized by their own ids.
        self._closed_session_ids: set[str] = set()
        self._stderr_tail: collections.deque[str] = collections.deque(
            maxlen=_STDERR_RING_MAX
        )
        self._turn_queue: queue.Queue[_TurnEvent] | None = None
        self._closed = False
        self._alive = False
        self._exit_reason: str | None = None

        self.protocol_version: int = PROTOCOL_VERSION
        self.agent_info: dict[str, Any] = {}
        self.agent_capabilities: dict[str, Any] = {}
        self.auth_methods: list[dict[str, Any]] = []

        self.session_id: str | None = None
        self.models: dict[str, Any] = {}
        self.modes: dict[str, Any] = {}
        self.config_options: list[dict[str, Any]] = []
        self.session_meta: dict[str, Any] = {}
        self.available_commands: list[dict[str, Any]] | None = None
        self.usage: dict[str, Any] = {}
        self.last_answer: str | None = None

    @property
    def command_display(self) -> str:
        return shlex.join(self._argv)

    @property
    def agent_name(self) -> str:
        return self.agent_info.get("name") or self.command_display

    @property
    def is_alive(self) -> bool:
        with self._state_lock:
            return self._alive and not self._closed

    @property
    def exit_reason(self) -> str | None:
        with self._state_lock:
            return self._exit_reason

    def _stopped_reason(self) -> str:
        return self.exit_reason or "The agent stopped running"

    def _require_session(self) -> str:
        if not self.session_id:
            raise AcpClientError("No active session")
        return self.session_id

    def _submit(self, coro) -> concurrent.futures.Future:
        if self._loop is None or self._closed:
            coro.close()
            raise AcpClientError(self._stopped_reason())
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def _stderr_hint(self) -> str:
        with self._state_lock:
            lines = list(self._stderr_tail)
        tail = "\n".join(lines[-5:]).strip()
        return f" (stderr: {tail})" if tail else ""

    def _spawn_task(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    def _open_log(self) -> None:
        if not self._log_path or self._log_handler is not None:
            return
        try:
            Path(self._log_path).parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(self._log_path, encoding="utf-8")
        except OSError as exc:
            raise AcpClientError(
                f"failed to open ACP log {self._log_path!r}: {exc}"
            ) from exc
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self._log.addHandler(handler)
        self._log_handler = handler
        self._log.info("ACP client starting: %s", self.command_display)

    def _close_log(self) -> None:
        if self._log_handler is None:
            return
        self._log.info("ACP client closed")
        self._log.removeHandler(self._log_handler)
        self._log_handler.close()
        self._log_handler = None

    def start(self) -> dict[str, Any]:
        """Spawn the agent and run the initialize handshake."""
        if self._closed:
            raise AcpClientError("ACP client has already been closed")
        self._open_log()

        ready = threading.Event()
        loop = self._loop = asyncio.new_event_loop()

        def run_loop() -> None:
            loop.call_soon(ready.set)
            loop.run_forever()

        self._thread = threading.Thread(
            target=run_loop, name="swival-acp-client-loop", daemon=True
        )
        self._thread.start()
        if not ready.wait(timeout=10.0):
            raise AcpClientError("ACP client event loop failed to start")

        try:
            self._submit(self._spawn()).result(timeout=_RPC_TIMEOUT)
            result = self._rpc(
                METHOD_INITIALIZE,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "clientCapabilities": {},
                    "clientInfo": {"name": "swival", "version": __version__},
                },
            )
        except Exception:
            self.close()
            raise

        with self._state_lock:
            version = result.get("protocolVersion")
            if isinstance(version, int) and version >= 1:
                self.protocol_version = version
            self.agent_info = _as_dict(result.get("agentInfo"))
            self.agent_capabilities = _as_dict(result.get("agentCapabilities"))
            self.auth_methods = _dicts(result.get("authMethods"))
        return result

    def restart(self, cwd: str | Path | None = None) -> dict[str, Any]:
        """Replace the agent process with a fresh one and open a session in it."""
        self.close()
        self._reset_connection_state()
        self.start()
        return self.new_session(cwd=cwd or self._cwd)

    async def _spawn(self) -> None:
        self._write_lock = asyncio.Lock()
        try:
            proc = await asyncio.create_subprocess_exec(
                *self._argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self._cwd,
                env=child_env(),
                limit=LINE_LIMIT,
                # In its own process group, the agent does not get the terminal's Ctrl-C, so Swival can cancel the turn instead.
                start_new_session=sys.platform != "win32",
            )
        except FileNotFoundError as exc:
            raise AcpClientError(
                f"ACP agent command not found: {self._argv[0]!r}"
            ) from exc
        except OSError as exc:
            raise AcpClientError(
                f"failed to start ACP agent {self.command_display!r}: {exc}"
            ) from exc

        self._proc = proc
        with self._state_lock:
            self._alive = True
            self._exit_reason = None
        self._stdout_task = asyncio.create_task(self._read_stdout_loop(proc))
        self._stderr_task = asyncio.create_task(self._read_stderr_loop(proc))

    async def _send_frame(self, payload: dict) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdin.is_closing():
            raise AcpClientError(self._stopped_reason())
        raw = encode_message(payload)
        self._log.info("send: %s", raw.decode("utf-8").rstrip("\n"))
        assert self._write_lock is not None
        async with self._write_lock:
            try:
                proc.stdin.write(raw)
                await proc.stdin.drain()
            except OSError as exc:
                raise AcpClientError(
                    self.exit_reason or f"The agent stopped running ({exc})"
                ) from exc

    async def _rpc_async(
        self, method: str, params: dict | None = None, req_id: int | None = None
    ) -> Any:
        if req_id is None:
            req_id = next(self._request_ids)
        fut = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        try:
            await self._send_frame(make_request(req_id, method, params))
            return await fut
        finally:
            self._pending.pop(req_id, None)

    def _rpc(
        self, method: str, params: dict | None = None, *, timeout: float = _RPC_TIMEOUT
    ) -> Any:
        fut = self._submit(self._rpc_async(method, params))
        try:
            return fut.result(timeout=timeout)
        except TimeoutError as exc:
            fut.cancel()
            raise AcpClientError(
                f"ACP request {method!r} timed out after {timeout:.0f}s"
            ) from exc

    async def _read_stderr_loop(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stderr is not None
        # The tail only feeds error messages, so a failed read just ends the loop.
        with contextlib.suppress(asyncio.CancelledError, Exception):
            while line := await proc.stderr.readline():
                text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                if text:
                    with self._state_lock:
                        self._stderr_tail.append(text)
                    self._log.info("stderr: %s", text)

    async def _read_stdout_loop(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout is not None
        try:
            while True:
                try:
                    line = await proc.stdout.readuntil(b"\n")
                except asyncio.IncompleteReadError as exc:
                    if exc.partial:
                        await self._handle_inbound_line(exc.partial)
                    break
                except asyncio.LimitOverrunError:
                    self._log.info("error: ACP frame exceeded line limit; closing")
                    break
                await self._handle_inbound_line(line)
        except asyncio.CancelledError:
            return
        finally:
            rc = proc.returncode
            if rc is None:
                try:
                    rc = await asyncio.wait_for(proc.wait(), timeout=0.2)
                except TimeoutError:
                    rc = proc.returncode
            hint = self._stderr_hint()
            reason = (
                f"The agent exited unexpectedly (code {rc}){hint}"
                if rc is not None
                else f"The agent closed its connection unexpectedly{hint}"
            )
            with self._state_lock:
                self._alive = False
                self._exit_reason = reason
                self._abandoned_prompt_id = None
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(AcpClientError(reason))
            self._pending.clear()

    async def _handle_inbound_line(self, line: bytes) -> None:
        text = line.strip().decode("utf-8", errors="replace")
        if not text:
            return
        self._log.info("recv: %s", text)
        try:
            msg = decode_wire_message(text)
        except ValueError as exc:
            self._log.info("warn: ignoring malformed frame: %s", exc)
            return

        if isinstance(msg, JsonRpcResponse):
            self._resolve_response(msg)
        elif msg.is_notification:
            if msg.method == METHOD_SESSION_UPDATE:
                self._handle_session_update(msg.params or {})
        elif msg.method == METHOD_SESSION_REQUEST_PERMISSION:
            self._spawn_task(self._handle_permission_rpc(msg))
        else:
            with contextlib.suppress(AcpClientError):
                await self._send_frame(
                    make_error(
                        msg.id,
                        ERROR_METHOD_NOT_FOUND,
                        f"unsupported client method: {msg.method}",
                    )
                )

    def _resolve_response(self, msg: JsonRpcResponse) -> None:
        with self._state_lock:
            if msg.id == self._abandoned_prompt_id:
                self._abandoned_prompt_id = None
        fut = self._pending.get(msg.id) if isinstance(msg.id, int) else None
        if fut is None or fut.done():
            return
        if msg.error is None:
            fut.set_result(msg.result if msg.result is not None else {})
            return
        message = str(msg.error.get("message") or "ACP error")
        if msg.error.get("code") == ERROR_AUTH_REQUIRED:
            fut.set_exception(AcpAuthRequiredError(message))
        else:
            fut.set_exception(AcpClientError(message))

    def _is_stale_session(self, sid: Any) -> bool:
        """Whether a message belongs to a session we already left.

        Call it with _state_lock held.
        """
        return isinstance(sid, str) and (
            sid in self._closed_session_ids
            or (self.session_id is not None and sid != self.session_id)
        )

    def _handle_session_update(self, params: dict) -> None:
        update = params.get("update")
        if not isinstance(update, dict):
            return
        kind = update.get("sessionUpdate")
        with self._state_lock:
            if self._is_stale_session(params.get("sessionId")):
                return
            if kind == UPDATE_AVAILABLE_COMMANDS:
                self.available_commands = _dicts(update.get("availableCommands"))
            elif kind == UPDATE_CONFIG_OPTION:
                self.config_options = _dicts(update.get("configOptions"))
            elif kind == UPDATE_CURRENT_MODE:
                mode_id = update.get("currentModeId")
                if isinstance(mode_id, str):
                    self.modes["currentModeId"] = mode_id
                    for opt in self.config_options:
                        if _option_matches(opt, "mode"):
                            opt["currentValue"] = mode_id
            elif kind == UPDATE_USAGE:
                used, size = update.get("used"), update.get("size")
                if isinstance(used, (int, float)) or isinstance(size, (int, float)):
                    self.usage = {"used": used, "size": size}
            if self._abandoned_prompt_id is None and self._turn_queue is not None:
                self._turn_queue.put(_TurnEvent("update", update))

    async def _handle_permission_rpc(self, req: JsonRpcRequest) -> None:
        params = req.params or {}
        answer = asyncio.get_running_loop().create_future()
        with self._state_lock:
            ignored = (
                self._is_stale_session(params.get("sessionId"))
                or self._abandoned_prompt_id is not None
            )
            turn_q = None if ignored else self._turn_queue
            if turn_q is not None:
                turn_q.put(_TurnEvent("permission", params, answer))
        # With no turn to ask the user from, the request is answered as cancelled.
        result = permission_cancelled_result() if turn_q is None else await answer
        with contextlib.suppress(AcpClientError):
            await self._send_frame(make_result(req.id, result))

    def close_session(self) -> None:
        """Leave the current session, telling the agent when it supports session/close."""
        sid = self.session_id
        if not sid or not self.is_alive:
            return
        if "close" in _as_dict(self.agent_capabilities.get("sessionCapabilities")):
            with contextlib.suppress(Exception):
                self._rpc(METHOD_SESSION_CLOSE, {"sessionId": sid}, timeout=2.0)
        with self._state_lock:
            self._closed_session_ids.add(sid)
            if self.session_id == sid:
                self.session_id = None
            self._abandoned_prompt_id = None

    def supports_system_prompt_append(self) -> bool:
        """True when the agent advertises Antigravity's systemPrompt.append capability."""
        with self._state_lock:
            caps = self.agent_capabilities
        meta = _as_dict(caps.get("_meta"))
        agy = _as_dict(meta.get("antigravity"))
        sp = _as_dict(agy.get("systemPrompt"))
        return sp.get("append") is True

    def new_session(self, cwd: str | Path | None = None) -> dict[str, Any]:
        """Open a fresh session, leaving the current one.

        The agent starts every session with its own defaults, so the model, mode and thinking level the user picked are set again.
        """
        self.close_session()
        with self._state_lock:
            self.available_commands = None
            self.usage = {}
            self.last_answer = None
            self._abandoned_prompt_id = None
        params: dict[str, Any] = {
            # ACP requires mcpServers even though Swival never hands any to the agent.
            "cwd": str(Path(cwd or self._cwd).resolve()),
            "mcpServers": [],
        }
        if self._system_prompt_append and self.supports_system_prompt_append():
            params["_meta"] = {
                "antigravity": {"systemPrompt": {"append": self._system_prompt_append}}
            }
        result = self._rpc(METHOD_SESSION_NEW, params)
        sid = result.get("sessionId")
        if not isinstance(sid, str) or not sid:
            raise AcpClientError(
                "The agent did not return a session ID. Restart Swival or check --acp-log."
            )
        with self._state_lock:
            self.session_id = sid
            self.models = _as_dict(result.get("models"))
            self.modes = _as_dict(result.get("modes"))
            self.config_options = _dicts(result.get("configOptions"))
            self.session_meta = _as_dict(result.get("_meta"))
        for key, value in list(self._wanted.items()):
            if value != self._current_value(key):
                self.apply_option(key, value)
        return result

    def _find_config_option(self, key: str) -> dict[str, Any] | None:
        with self._state_lock:
            return next(
                (opt for opt in self.config_options if _option_matches(opt, key)), None
            )

    def _current_value(self, key: str) -> str | None:
        opt = self._find_config_option(key)
        value = opt.get("currentValue") if opt else None
        if not (isinstance(value, str) and value):
            # Agents without configOptions report these in the older models and modes fields.
            with self._state_lock:
                if key == "model":
                    value = self.models.get("currentModelId")
                elif key == "mode":
                    value = self.modes.get("currentModeId")
        return value if isinstance(value, str) and value else None

    def _remembered_key(self, config_id: str) -> str | None:
        for key in _OPTION_NOUNS:
            opt = self._find_config_option(key)
            if (opt.get("id") if opt else key) == config_id:
                return key
        return None

    def set_config_option(self, config_id: str, value: str) -> dict[str, Any]:
        sid = self._require_session()
        remembered = self._remembered_key(config_id)
        result = self._rpc(
            METHOD_SESSION_SET_CONFIG_OPTION,
            {"sessionId": sid, "configId": config_id, "value": value},
        )
        with self._state_lock:
            opts = result.get("configOptions")
            if isinstance(opts, list):
                self.config_options = _dicts(opts)
            else:
                for opt in self.config_options:
                    if opt.get("id") == config_id:
                        opt["currentValue"] = value
            if remembered == "mode":
                self.modes["currentModeId"] = value
        if remembered:
            self._wanted[remembered] = value
        return result

    def set_model(self, model_id: str) -> str:
        """Switch models and return the id the agent was given.

        A name the session's model option does not list goes through the older session/set_model call.
        """
        sid = self._require_session()
        opt = self._find_config_option("model")
        if opt is not None:
            matched = _match_choice(_option_entries(opt), model_id)
            if matched is not None:
                self.set_config_option(str(opt["id"]), matched)
                return matched

        with self._state_lock:
            available = _dicts(self.models.get("availableModels"))
        target = _match_choice(available, model_id, value_key="modelId") or model_id
        self._rpc(METHOD_SESSION_SET_MODEL, {"sessionId": sid, "modelId": target})
        with self._state_lock:
            self.models["currentModelId"] = target
        self._wanted["model"] = target
        return target

    def set_mode(self, mode_id: str) -> str:
        sid = self._require_session()
        opt = self._find_config_option("mode")
        if opt is not None:
            matched = _match_choice(_option_entries(opt), mode_id) or mode_id
            self.set_config_option(str(opt["id"]), matched)
            return matched

        self._rpc(METHOD_SESSION_SET_MODE, {"sessionId": sid, "modeId": mode_id})
        with self._state_lock:
            self.modes["currentModeId"] = mode_id
        self._wanted["mode"] = mode_id
        return mode_id

    def set_thought_level(self, level: str) -> str:
        opt = self._find_config_option("thought_level")
        if opt is None:
            raise AcpClientError("This agent does not expose a thinking level option.")
        matched = _match_choice(_option_entries(opt), level) or level
        self.set_config_option(str(opt["id"]), matched)
        return matched

    def apply_option(self, key: str, value: str) -> str:
        """Set the model, mode or thought_level, saying which one failed if the agent refuses."""
        setter = {
            "model": self.set_model,
            "mode": self.set_mode,
            "thought_level": self.set_thought_level,
        }[key]
        try:
            return setter(value)
        except AcpClientError as exc:
            raise AcpClientError(
                f"Could not set {_OPTION_NOUNS[key]} {value!r}: {exc}"
            ) from exc

    def current_model_label(self) -> str | None:
        return self._current_value("model")

    def current_mode_label(self) -> str | None:
        return self._current_value("mode")

    def current_thought_level(self) -> str | None:
        return self._current_value("thought_level")

    def choices(self, key: str) -> list[tuple[str, str]]:
        """Values the user can pick for an option, each with a short label."""
        opt = self._find_config_option(key)
        entries, value_key = (_option_entries(opt) if opt else []), "value"
        if not entries:
            with self._state_lock:
                if key == "model":
                    entries = _dicts(self.models.get("availableModels"))
                    value_key = "modelId"
                elif key == "mode":
                    entries = _dicts(self.modes.get("availableModes"))
                    value_key = "id"
        pairs = []
        for entry in entries:
            value = entry.get(value_key)
            if isinstance(value, str) and value:
                label = entry.get("name") or ""
                if key == "mode":
                    label = entry.get("description") or label
                pairs.append((value, str(label)))
        return pairs

    def session_options(self) -> list[dict[str, Any]]:
        with self._state_lock:
            return list(self.config_options)

    def _agent_command_pairs(self) -> list[tuple[str, str]] | None:
        with self._state_lock:
            if self.available_commands is None:
                return None
            commands = list(self.available_commands)
        out = []
        for info in commands:
            name = info.get("name")
            if isinstance(name, str) and name:
                slash = name if name.startswith("/") else f"/{name}"
                out.append((slash, str(info.get("description") or "")))
        return out

    def agent_commands(self) -> list[tuple[str, str]]:
        """The agent's own slash commands, as (name with its slash, description) pairs."""
        return self._agent_command_pairs() or []

    def advertised_commands(self) -> set[str] | None:
        """Lowercase agent slash commands once advertised, or None before any update."""
        pairs = self._agent_command_pairs()
        return None if pairs is None else {cmd.lower() for cmd, _ in pairs}

    def context_usage(self) -> tuple[int, int] | None:
        """Tokens used and the context size, once the agent has reported both."""
        with self._state_lock:
            used, size = self.usage.get("used"), self.usage.get("size")
        if (
            isinstance(used, (int, float))
            and isinstance(size, (int, float))
            and size > 0
        ):
            return int(used), int(size)
        return None

    def tier_label(self) -> str | None:
        """Subscription tier that agy reports in its session metadata."""
        with self._state_lock:
            agy = self.session_meta.get("antigravity")
        tier = agy.get("tier") if isinstance(agy, dict) else None
        if isinstance(tier, dict) and isinstance(tier.get("name"), str):
            return tier["name"]
        return None

    def agent_label(self) -> str:
        label = f"{self.agent_name} {self.agent_info.get('version') or ''}".strip()
        tier = self.tier_label()
        return f"{label} ({tier})" if tier else label

    def cancel(self) -> None:
        """Ask the agent to stop the current turn.

        This is best effort: an agent that is gone has nothing left to cancel.
        """
        sid = self.session_id
        if not sid or self._closed:
            return
        with contextlib.suppress(Exception):
            self._submit(
                self._send_frame(
                    make_notification(METHOD_SESSION_CANCEL, {"sessionId": sid})
                )
            ).result(timeout=2.0)

    def prompt(
        self,
        text: str,
        *,
        on_chunk: Callable[[str, str], None] | None = None,
        on_update: Callable[[dict], None] | None = None,
        on_permission: Callable[[dict], dict] | None = None,
    ) -> AcpPromptResult:
        """Run one turn and return the agent's full answer and thinking.

        The callbacks run on the calling thread while the turn is in progress.
        on_chunk gets each piece of text as ("answer" or "reasoning", text), on_update every other session update, and on_permission each permission request, returning the result to send back.
        Requests nobody answers are declined as cancelled.
        On Ctrl-C the agent is asked to stop, and the turn ends once it confirms or after a short wait.
        """
        if not self.is_alive:
            raise AcpClientError(self._stopped_reason())
        sid = self._require_session()
        turn_q: queue.Queue[_TurnEvent] = queue.Queue()
        with self._state_lock:
            if self._abandoned_prompt_id is not None:
                raise AcpClientError(
                    "The previous cancelled turn is still finishing. "
                    "Wait a moment or type /new to start a fresh session."
                )
            self._turn_queue = turn_q

        parts: dict[str, list[str]] = {"answer": [], "reasoning": []}

        def handle(ev: _TurnEvent) -> None:
            if ev.kind == "permission":
                decision = permission_cancelled_result()
                try:
                    if on_permission is not None:
                        decision = on_permission(ev.payload)
                finally:
                    _answer_permission(ev, decision)
                return
            channel = _CHUNK_CHANNELS.get(ev.payload.get("sessionUpdate"))
            if channel is None:
                if on_update is not None:
                    on_update(ev.payload)
                return
            chunk = extract_update_text(ev.payload.get("content"))
            if chunk:
                parts[channel].append(chunk)
                if on_chunk is not None:
                    on_chunk(channel, chunk)

        req_id = next(self._request_ids)
        try:
            rpc_fut = self._submit(
                self._rpc_async(
                    METHOD_SESSION_PROMPT,
                    {"sessionId": sid, "prompt": [{"type": "text", "text": text}]},
                    req_id=req_id,
                )
            )
            rpc_fut.add_done_callback(lambda _fut: turn_q.put(_TURN_DONE))
            try:
                _pump_turn(turn_q, handle)
                reply = rpc_fut.result()
            except KeyboardInterrupt:
                self._cancel_turn(turn_q, rpc_fut, req_id)
                reply = {"stopReason": STOP_CANCELLED}
        finally:
            with self._state_lock:
                self._turn_queue = None
            _discard_turn_events(turn_q)

        stop_reason = reply.get("stopReason") if isinstance(reply, dict) else None
        if not isinstance(stop_reason, str) or not stop_reason:
            stop_reason = STOP_END_TURN
        answer = "".join(parts["answer"])
        if answer:
            with self._state_lock:
                self.last_answer = answer
        return AcpPromptResult(
            stop_reason=stop_reason,
            text=answer,
            thought="".join(parts["reasoning"]),
            cancelled=stop_reason == STOP_CANCELLED,
        )

    def _cancel_turn(
        self,
        turn_q: queue.Queue[_TurnEvent],
        rpc_fut: concurrent.futures.Future,
        req_id: int,
    ) -> None:
        # Answer waiting permission requests first, so the agent is not stuck on one when session/cancel arrives.
        _discard_turn_events(turn_q)
        self.cancel()
        try:
            finished = rpc_fut.done() or _pump_turn(
                turn_q, _decline_event, timeout=_CANCEL_DRAIN_TIMEOUT
            )
        except KeyboardInterrupt:
            finished = rpc_fut.done()
        if not finished:
            with contextlib.suppress(Exception):
                self._submit(self._abandon_prompt(req_id)).result(timeout=2.0)
            rpc_fut.cancel()

    async def _abandon_prompt(self, req_id: int) -> None:
        # Replies are handled on the event loop too, so running here means a reply that just came in cannot be missed.
        # A missed one would leave the id set and block every later prompt.
        fut = self._pending.get(req_id)
        if fut is not None and not fut.done():
            with self._state_lock:
                self._abandoned_prompt_id = req_id

    def close(self) -> None:
        """Leave the session, stop the agent and its process group, and stop the event loop."""
        if self._closed:
            return
        self.close_session()
        self._closed = True

        loop = self._loop
        if loop is not None and loop.is_running():
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(self._shutdown_async(), loop).result(
                    timeout=_CLOSE_TIMEOUT + 2.0
                )
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(loop.stop)

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(Exception):
                loop.close()
        self._loop = None
        self._thread = None
        with self._state_lock:
            self._alive = False
        self._close_log()

    async def _shutdown_async(self) -> None:
        proc = self._proc
        if proc is not None:
            if proc.stdin is not None and not proc.stdin.is_closing():
                with contextlib.suppress(Exception):
                    proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), timeout=_CLOSE_TIMEOUT)
                # The agent exited on its own, but helpers it started may still be around.
                _stop_process_group(proc, force=False)
            except TimeoutError:
                _stop_process_group(proc, force=False)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.5)
                except TimeoutError:
                    _stop_process_group(proc, force=True)
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(proc.wait(), timeout=1.0)

        tasks = [
            t
            for t in (self._stdout_task, self._stderr_task, *self._bg_tasks)
            if t is not None and not t.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._bg_tasks.clear()

        for fut in list(self._pending.values()):
            if not fut.done():
                fut.cancel()
        self._pending.clear()

    def __enter__(self) -> AcpRpcClient:
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _answer_permission(ev: _TurnEvent, result: dict) -> None:
    answer = ev.answer
    assert answer is not None

    def settle() -> None:
        if not answer.done():
            answer.set_result(result)

    # The loop is already closed when the client shut down mid-turn.
    with contextlib.suppress(RuntimeError):
        answer.get_loop().call_soon_threadsafe(settle)


def _decline_event(ev: _TurnEvent) -> None:
    if ev.kind == "permission":
        _answer_permission(ev, permission_cancelled_result())


def _discard_turn_events(turn_q: queue.Queue[_TurnEvent]) -> None:
    while True:
        try:
            ev = turn_q.get_nowait()
        except queue.Empty:
            return
        _decline_event(ev)


def _pump_turn(
    turn_q: queue.Queue[_TurnEvent],
    handle: Callable[[_TurnEvent], None],
    timeout: float | None = None,
) -> bool:
    """Feed turn events to handle until the prompt request completes.

    Returns False when timeout runs out first.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        wait = _TURN_POLL
        if deadline is not None:
            wait = min(wait, deadline - time.monotonic())
            if wait <= 0:
                return False
        try:
            ev = turn_q.get(timeout=wait)
        except queue.Empty:
            continue
        if ev is _TURN_DONE:
            return True
        handle(ev)


def _option_entries(opt: dict[str, Any]) -> list[dict[str, Any]]:
    """Entries of a select option, with grouped entries flattened."""
    entries = []
    for item in _dicts(opt.get("options")):
        if isinstance(item.get("options"), list):
            entries.extend(_dicts(item["options"]))
        else:
            entries.append(item)
    return entries


def _match_choice(
    entries: list[dict[str, Any]], target: str, value_key: str = "value"
) -> str | None:
    """Value of the first entry whose value or display name is target, ignoring case."""
    wanted = target.lower()
    for entry in entries:
        value, name = entry.get(value_key), entry.get("name")
        if isinstance(value, str) and (
            value.lower() == wanted
            or (isinstance(name, str) and name.lower() == wanted)
        ):
            return value
    return None


def _select_permission_by_kind(
    options: list[dict[str, Any]], kinds: tuple[str, ...]
) -> dict:
    for kind in kinds:
        for opt in options:
            if opt.get("kind") == kind:
                return permission_selected_result(opt["optionId"])
    return permission_cancelled_result()


def _decline_permission(options: list[dict[str, Any]]) -> dict:
    return _select_permission_by_kind(options, (PERM_REJECT_ONCE, PERM_REJECT_ALWAYS))


def _prompt_permission_interactive(
    params: dict[str, Any],
    *,
    input_fn: Callable[[str], str] | None = None,
) -> dict:
    """Ask the user whether the agent may go ahead with a tool call.

    Declining (Enter, n, or end of input) picks a reject option, so the turn carries on.
    Ctrl-C raises KeyboardInterrupt, which cancels the whole turn.
    """
    options = [
        o for o in _dicts(params.get("options")) if isinstance(o.get("optionId"), str)
    ]
    if not options:
        return permission_cancelled_result()

    tool_call = _as_dict(params.get("toolCall"))
    title = tool_call.get("title") or "Tool permission requested"
    kind = tool_call.get("kind")
    raw_input = tool_call.get("rawInput")
    read_line = input_fn or _read_tty_line

    with fmt.suspend_live():
        fmt.warning(
            f"Permission required ({kind}): {title}"
            if kind
            else f"Permission required: {title}"
        )
        if isinstance(raw_input, dict) and raw_input:
            preview = json.dumps(raw_input, ensure_ascii=False)
            if len(preview) > 240:
                preview = preview[:237] + "..."
            fmt.info(f"  input: {preview}")
        for idx, opt in enumerate(options, start=1):
            suffix = f" [{opt['kind']}]" if opt.get("kind") else ""
            sys.stderr.write(
                f"  [{idx}] {opt.get('name') or opt['optionId']}{suffix}\n"
            )
        sys.stderr.flush()

        while True:
            try:
                choice = read_line(
                    f"Choose [1-{len(options)}] (Enter/n declines, Ctrl-C cancels turn): "
                )
            except EOFError:
                return _decline_permission(options)
            choice = choice.strip().lower()
            if not choice or choice in ("n", "no", "reject"):
                return _decline_permission(options)
            if choice.isdigit() and 1 <= int(choice) <= len(options):
                return permission_selected_result(options[int(choice) - 1]["optionId"])
            if choice in ("y", "yes"):
                return _select_permission_by_kind(
                    options, (PERM_ALLOW_ONCE, PERM_ALLOW_ALWAYS)
                )
            for opt in options:
                if opt["optionId"].lower() == choice:
                    return permission_selected_result(opt["optionId"])
            sys.stderr.write(f"Please enter 1-{len(options)}, y, or n.\n")
            sys.stderr.flush()


def _read_tty_line(prompt_text: str) -> str:
    sys.stderr.write(prompt_text)
    sys.stderr.flush()
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return line


_LOCAL_COMMANDS: dict[str, str] = {
    "/help": "Show ACP client and agent commands",
    "/model": "Show or switch the active model",
    "/mode": "Show or switch the active mode",
    "/effort": "Show or switch thinking level",
    "/reasoning": "Show or switch thinking level (alias for /effort)",
    "/config": "Show or set session options",
    "/new": "Start a fresh session (or restart the agent)",
    "/clear": "Start a fresh session (alias for /new)",
    "/copy": "Copy the agent's last answer to clipboard",
    "/status": "Show agent, session, and usage info",
    "/exit": "Exit Swival",
    "/quit": "Exit Swival",
}


@dataclass(frozen=True)
class _OptionCommand:
    """How /model, /mode and /effort show and change their option."""

    key: str
    noun: str
    width: int
    current: Callable[[AcpRpcClient], str | None]
    apply: Callable[[AcpRpcClient, str], str]
    heading: str | None = None
    unset: str = "(agent default)"
    missing: str | None = None


_EFFORT_COMMAND = _OptionCommand(
    "thought_level",
    "thinking level",
    12,
    AcpRpcClient.current_thought_level,
    AcpRpcClient.set_thought_level,
    unset="(default)",
    missing="This agent does not expose a thinking level option.",
)

_OPTION_COMMANDS = {
    "/model": _OptionCommand(
        "model",
        "model",
        28,
        AcpRpcClient.current_model_label,
        AcpRpcClient.set_model,
        heading="Available models:",
    ),
    "/mode": _OptionCommand(
        "mode",
        "mode",
        16,
        AcpRpcClient.current_mode_label,
        AcpRpcClient.set_mode,
        heading="Available modes:",
    ),
    "/effort": _EFFORT_COMMAND,
    "/reasoning": _EFFORT_COMMAND,
}


def _complete_values(prefix: str, choices: list[tuple[str, str]]):
    low = prefix.lower()
    for value, label in choices:
        if low in value.lower():
            yield Completion(value, start_position=-len(prefix), display_meta=label)


class AcpCompleter(Completer):
    """TAB completion for the ACP REPL: commands, option values, and files after @."""

    def __init__(self, client: AcpRpcClient) -> None:
        self._client = client
        self._file_completer = PathCompleter(only_directories=False, expanduser=True)

    def get_completions(self, document: Document, complete_event):
        text = document.text_before_cursor
        if text.startswith("/"):
            if " " not in text:
                yield from self._complete_commands(text)
                return
            parts = text.split(None, 2)
            cmd = parts[0].lower()
            prefix = parts[1] if len(parts) > 1 else ""
            if cmd == "/config":
                yield from self._complete_config(parts)
            elif cmd in _OPTION_COMMANDS and len(parts) <= 2:
                choices = self._client.choices(_OPTION_COMMANDS[cmd].key)
                yield from _complete_values(prefix, choices)
            return

        file_prefix = find_file_prefix(text)
        if file_prefix is not None:
            sub_doc = Document(file_prefix, len(file_prefix))
            yield from self._file_completer.get_completions(sub_doc, complete_event)

    def _complete_commands(self, prefix: str):
        low = prefix.lower()
        for cmd, desc in sorted(_LOCAL_COMMANDS.items()):
            if cmd.startswith(low):
                yield Completion(cmd, start_position=-len(prefix), display_meta=desc)
        for cmd, desc in self._client.agent_commands():
            if cmd.lower() not in _LOCAL_COMMANDS and cmd.lower().startswith(low):
                yield Completion(
                    cmd,
                    start_position=-len(prefix),
                    display_meta=desc or "agent command",
                )

    def _complete_config(self, parts: list[str]):
        if len(parts) <= 2:
            ids = [
                (opt["id"], str(opt.get("name") or ""))
                for opt in self._client.session_options()
                if isinstance(opt.get("id"), str)
            ]
            yield from _complete_values(parts[1] if len(parts) == 2 else "", ids)
        elif len(parts) == 3:
            yield from _complete_values(parts[2], self._client.choices(parts[1]))


class _TurnView:
    """What the terminal shows while a turn runs.

    A spinner stays up until the agent shows something, then a live tail of the answer (and of the thinking with show_thinking) takes its place.
    In verbose mode, tool calls and plans are printed as they arrive.
    Without live, nothing transient is drawn at all.
    """

    def __init__(
        self,
        *,
        verbose: bool,
        show_thinking: bool,
        live: bool,
        prompt_text: str = "",
    ) -> None:
        self._verbose = verbose
        self._show_thinking = show_thinking
        self._live = live
        self._prompt_text = prompt_text
        self._display = contextlib.ExitStack()
        self._stream: Callable[..., None] | None = None
        console = fmt.get_console()
        # Only the last screenful is visible, so a bounded tail is all the stream needs.
        self._tail_cap = max(console.width * console.height * 2, 8192)
        self._tails = {"reasoning": "", "answer": ""}
        self._tools: dict[str, tuple[str, float]] = {}
        self._active_tools: dict[str, str] = {}

    def __enter__(self) -> _TurnView:
        self._spin()
        return self

    def __exit__(self, *_exc) -> None:
        self._clear()

    def _spin(self) -> None:
        if not self._live or self._stream is not None:
            return
        # The prompt marquee only plays on the first wait of the turn.
        prompt, self._prompt_text = self._prompt_text, ""
        if self._active_tools:
            if len(self._active_tools) == 1:
                label = f"Running {next(iter(self._active_tools.values()))}"
            else:
                label = f"Running {len(self._active_tools)} tools"
            self._display.enter_context(fmt.step_spinner(label))
        elif prompt:
            self._display.enter_context(
                fmt.input_marquee_then_spinner(prompt, "Thinking")
            )
        else:
            self._display.enter_context(fmt.llm_spinner("Thinking"))

    def _clear(self) -> None:
        self._display.close()
        self._stream = None

    def on_chunk(self, channel: str, text: str) -> None:
        if not self._live or (channel == "reasoning" and not self._show_thinking):
            return
        tail = self._tails[channel] + text
        if len(tail) > self._tail_cap:
            tail = tail[-self._tail_cap // 2 :]
        self._tails[channel] = tail
        if self._stream is None:
            self._clear()
            self._stream = self._display.enter_context(fmt.stream_channels())
        self._stream(reasoning=self._tails["reasoning"], answer=self._tails["answer"])

    def on_update(self, update: dict) -> None:
        kind = update.get("sessionUpdate")
        if kind not in (UPDATE_TOOL_CALL, UPDATE_TOOL_CALL_UPDATE, UPDATE_PLAN):
            return
        if kind == UPDATE_PLAN:
            # A plan alone never interrupts a stream in progress.
            if self._stream is None:
                self._clear()
            if self._verbose:
                self._show_plan(update)
            self._spin()
            return

        tc_id = str(update.get("toolCallId") or "")
        done = update.get("status") in _TOOL_DONE_STATUSES
        if done:
            self._active_tools.pop(tc_id, None)
        elif kind == UPDATE_TOOL_CALL:
            if tc_id:
                self._active_tools.setdefault(
                    tc_id, str(update.get("title") or update.get("kind") or "tool")
                )
        elif tc_id in self._active_tools and update.get("title"):
            # A late update must not bring a finished call back.
            self._active_tools[tc_id] = str(update["title"])

        # A tool finishing, or making progress while the answer streams, shouldn't interrupt it.
        keep_stream = self._stream is not None and (
            done or (kind == UPDATE_TOOL_CALL_UPDATE and bool(self._tails["answer"]))
        )
        if not keep_stream:
            self._clear()
            # A new tool call makes the earlier reasoning stale, a progress update doesn't.
            if kind == UPDATE_TOOL_CALL:
                self._tails["reasoning"] = ""
        if self._verbose:
            if kind == UPDATE_TOOL_CALL:
                self._tool_started(update)
            else:
                self._tool_updated(update)
        if not keep_stream:
            self._spin()

    def ask_permission(self, params: dict) -> dict:
        # fmt.suspend_live() does not pause the spinner or the stream, so they come down for the prompt and the spinner returns afterwards.
        self._clear()
        decision = _prompt_permission_interactive(params)
        self._spin()
        return decision

    def _tool_started(self, update: dict) -> None:
        tc_id = str(update.get("toolCallId") or "")
        if tc_id in self._tools:
            return
        title = str(update.get("title") or update.get("kind") or "tool")
        self._tools[tc_id] = (title, time.monotonic())
        raw_input = update.get("rawInput")
        args = (
            json.dumps(raw_input, ensure_ascii=False)
            if isinstance(raw_input, dict) and raw_input
            else ""
        )
        fmt.tool_call(title, args)

    def _tool_updated(self, update: dict) -> None:
        tc_id = str(update.get("toolCallId") or "")
        title, started = self._tools.setdefault(
            tc_id, (str(update.get("title") or "tool"), time.monotonic())
        )
        title = str(update.get("title") or title)
        status = update.get("status")
        if status not in (TOOL_STATUS_COMPLETED, TOOL_STATUS_FAILED):
            return
        preview = extract_update_text(update.get("content")).strip()
        if len(preview) > _TOOL_PREVIEW_MAX:
            preview = preview[: _TOOL_PREVIEW_MAX - 3] + "..."
        if status == TOOL_STATUS_FAILED:
            fmt.tool_error(title, preview or "tool failed")
        else:
            fmt.tool_result(title, max(0.0, time.monotonic() - started), preview)

    def _show_plan(self, update: dict) -> None:
        lines = [
            f"  {_PLAN_MARKERS.get(entry.get('status'), '[ ]')} {entry.get('content') or ''}"
            for entry in _dicts(update.get("entries"))
        ]
        if lines:
            fmt.info("Plan:\n" + "\n".join(lines))


def _print_error(client: AcpRpcClient, exc: AcpClientError, *, repl: bool) -> None:
    """Report a client error, telling REPL users how to recover."""
    if isinstance(exc, AcpAuthRequiredError):
        fmt.error(_format_auth_hint(client, exc))
        return
    message = str(exc)
    if repl and not client.is_alive:
        message = f"{message.rstrip('.')}. Type /new to restart it, or /exit to quit."
    elif repl and not client.session_id:
        message = f"{message.rstrip('.')}. Type /new to start one."
    fmt.error(message)


def _format_auth_hint(client: AcpRpcClient, exc: AcpAuthRequiredError) -> str:
    lines = [f"Authentication required: {exc}"]
    if client.auth_methods:
        names = ", ".join(
            str(m.get("id") or m.get("name") or "") for m in client.auth_methods
        )
        lines.append(f"Available auth methods: {names}")
    if Path(client._argv[0]).name in ("agy", "antigravity"):
        lines.append("Run `agy acp --login` (or `agy`) first to sign in with Google.")
    return "\n".join(lines)


def _print_acp_status(client: AcpRpcClient, base_dir: Path) -> None:
    fmt.info(f"ACP agent:   {client.agent_label()}")
    fmt.info(f"Command:     {client.command_display}")
    fmt.info(f"Workspace:   {base_dir}")
    fmt.info(f"Status:      {'running' if client.is_alive else 'stopped'}")
    fmt.info(f"Session ID:  {client.session_id or '(none)'}")
    model = client.current_model_label()
    if model:
        fmt.info(f"Model:       {model}")
    mode = client.current_mode_label()
    if mode:
        fmt.info(f"Mode:        {mode}")
    effort = client.current_thought_level()
    if effort:
        fmt.info(f"Thinking:    {effort}")
    usage = client.context_usage()
    if usage:
        used, size = usage
        pct = round(100 * used / size)
        fmt.info(f"Context:     {used:,} / {size:,} tokens ({pct}%)")


def _print_acp_help(client: AcpRpcClient) -> None:
    fmt.info("Swival ACP client commands:")
    for cmd, desc in _LOCAL_COMMANDS.items():
        fmt.info(f"  {cmd:<14} {desc}")
    agent_cmds = [
        (cmd, desc)
        for cmd, desc in client.agent_commands()
        if cmd.lower() not in _LOCAL_COMMANDS
    ]
    if agent_cmds:
        fmt.info("\nAgent commands:")
        for cmd, desc in agent_cmds:
            fmt.info(f"  {cmd:<14} {desc}")


def _option_command(client: AcpRpcClient, spec: _OptionCommand, arg: str) -> None:
    if arg:
        try:
            applied = spec.apply(client, arg)
        except AcpClientError as exc:
            _print_error(client, exc, repl=True)
            return
        fmt.info(f"{spec.noun.capitalize()} set to {applied}")
        return

    choices = client.choices(spec.key)
    if not choices and spec.missing:
        fmt.info(spec.missing)
        return
    current = spec.current(client)
    fmt.info(f"Current {spec.noun}: {current or spec.unset}")
    if choices and spec.heading:
        fmt.info(spec.heading)
    for value, label in choices:
        mark = "*" if value == current else " "
        fmt.info(f"  {mark} {value:<{spec.width}} {label}")


def _config_command(client: AcpRpcClient, arg: str) -> None:
    pieces = arg.split(None, 1)
    if len(pieces) == 2:
        config_id, value = pieces
        try:
            client.set_config_option(config_id, value)
        except AcpClientError as exc:
            _print_error(client, exc, repl=True)
            return
        fmt.info(f"Set {config_id} = {value}")
        return

    options = client.session_options()
    if not options:
        fmt.info("This agent does not expose session options.")
    for opt in options:
        values = ", ".join(
            str(e["value"]) for e in _option_entries(opt) if e.get("value")
        )
        fmt.info(
            f"  {opt.get('id', '')} = {opt.get('currentValue', '')}  (options: {values})"
        )


def _start_new_session(client: AcpRpcClient, base_dir: Path) -> None:
    restarted = not client.is_alive
    try:
        if restarted:
            client.restart(cwd=base_dir)
        else:
            client.new_session(cwd=base_dir)
    except AcpClientError as exc:
        _print_error(client, exc, repl=True)
        return
    if restarted:
        fmt.info(f"Restarted agent and started session: {client.session_id}")
    else:
        fmt.info(f"Started new session: {client.session_id}")


def _handle_local_command(
    line: str, client: AcpRpcClient, base_dir: Path
) -> tuple[bool, bool]:
    """Handle slash commands in the ACP client REPL.

    Returns (handled, should_exit).
    Local commands run here, and commands advertised by the agent are left for the caller to send as a turn.
    Once the agent has advertised its commands, unrecognized slash commands are rejected locally instead of being sent as plain text.
    If the agent has not advertised a command list, non-local slash commands are forwarded as before.
    """
    stripped = line.strip()
    if not stripped.startswith("/"):
        return False, False
    pieces = stripped.split(None, 1)
    cmd = pieces[0].lower()
    if len(cmd) == 1 or "/" in cmd[1:]:
        return False, False
    arg = pieces[1] if len(pieces) > 1 else ""

    if cmd in EXIT_COMMANDS:
        return True, True
    if cmd == "/help":
        _print_acp_help(client)
    elif cmd == "/status":
        _print_acp_status(client, base_dir)
    elif cmd in ("/new", "/clear"):
        _start_new_session(client, base_dir)
    elif cmd == "/copy":
        copy_to_clipboard(client.last_answer)
    elif cmd in _OPTION_COMMANDS:
        _option_command(client, _OPTION_COMMANDS[cmd], arg)
    elif cmd == "/config":
        _config_command(client, arg)
    else:
        advertised = client.advertised_commands()
        if advertised is None or cmd in advertised:
            return False, False
        if cmd in INPUT_COMMANDS:
            fmt.error(
                f"{cmd} is not supported in ACP client mode. Run /help to see available commands."
            )
        else:
            fmt.error(f"Unknown command {cmd}. Run /help to see available commands.")
    return True, False


def run_acp_client(
    *,
    command: str | list[str],
    base_dir: Path,
    question: str | None = None,
    force_repl: bool = False,
    model: str | None = None,
    mode: str | None = None,
    reasoning_effort: str | None = None,
    log_path: str | None = None,
    verbose: bool = True,
    show_thinking: bool = False,
    instructions: InstructionSet | None = None,
) -> int:
    """Connect to an ACP agent and run one question or the REPL.

    Permission prompts must reach a human, so stdin and stderr have to be a terminal, while stdout may be piped.
    Returns the process exit code: 0 on success, 1 on error, 130 when interrupted.
    """
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        fmt.error(
            "An ACP agent can only be run from an interactive terminal, "
            "so that you can answer its permission prompts. "
            "Only the answer on stdout can be redirected."
        )
        return 1

    resolved_dir = base_dir.resolve()
    try:
        client = AcpRpcClient(
            command,
            cwd=resolved_dir,
            log_path=log_path,
            system_prompt_append=instructions.text if instructions else None,
        )
    except AcpClientError as exc:
        fmt.error(str(exc))
        return 1

    connecting = (
        fmt.step_spinner(f"Connecting to ACP agent ({client.command_display})")
        if verbose
        else contextlib.nullcontext()
    )
    effort = None if reasoning_effort == "default" else reasoning_effort
    with contextlib.closing(client):
        try:
            with connecting:
                client.start()
                client.new_session(cwd=resolved_dir)
            if verbose and instructions and client.supports_system_prompt_append():
                for source in instructions.sources:
                    fmt.info(
                        f"Loaded AGENTS.md ({source.size} bytes) from {Path(source.path).parent}"
                    )
            for key, value in (
                ("model", model),
                ("mode", mode),
                ("thought_level", effort),
            ):
                if value:
                    client.apply_option(key, value)
        except AcpClientError as exc:
            _print_error(client, exc, repl=False)
            return 1
        except KeyboardInterrupt:
            return 130

        if force_repl or question is None:
            return _run_repl(
                client,
                base_dir=resolved_dir,
                initial_question=question,
                verbose=verbose,
                show_thinking=show_thinking,
            )
        return _run_turn(
            client, question, verbose=verbose, show_thinking=show_thinking, repl=False
        )


def _run_turn(
    client: AcpRpcClient,
    text: str,
    *,
    verbose: bool,
    show_thinking: bool,
    repl: bool,
) -> int:
    """Send one prompt and print the answer.

    Returns the exit code of a one-shot run: 0 on success, 1 on error, 130 when cancelled.
    """
    view = _TurnView(
        verbose=verbose,
        show_thinking=show_thinking,
        live=verbose or repl,
        prompt_text=text if repl else "",
    )
    try:
        with view:
            result = client.prompt(
                text,
                on_chunk=view.on_chunk,
                on_update=view.on_update,
                on_permission=view.ask_permission,
            )
    except AcpClientError as exc:
        _print_error(client, exc, repl=repl)
        return 1

    if result.cancelled:
        if verbose or repl:
            fmt.warning("turn cancelled.")
        # stdout only ever gets a complete answer in one-shot mode.
        if repl and result.text:
            fmt.repl_answer(result.text)
        return 130

    if show_thinking and verbose and result.thought:
        fmt.thinking_block(result.thought)
    if result.text:
        if repl:
            fmt.repl_answer(result.text)
        else:
            fmt.print_answer(result.text, flush=True)
    return 0


def _toolbar_fragments(client: AcpRpcClient) -> list[tuple[str, str]]:
    segments = [("model", client.current_model_label() or client.agent_name)]
    if not client.is_alive:
        segments.append(("key", "stopped (type /new to restart)"))
    else:
        mode = client.current_mode_label()
        if mode:
            segments.append(("key", mode))
        effort = client.current_thought_level()
        if effort:
            segments.append(("text", f"thinking:{effort}"))
        usage = client.context_usage()
        if usage:
            used, size = usage
            segments.append(
                ("text", f"{used:,}/{size:,} ({round(100 * used / size)}%)")
            )
        else:
            segments.append(("tip", "/model  /mode  /effort  /new  /help"))
    fragments = []
    for style, text in segments:
        if fragments:
            fragments.append(("class:bottom-toolbar.sep", "  \u00b7  "))
        fragments.append((f"class:bottom-toolbar.{style}", text))
    return fragments


def _run_repl(
    client: AcpRpcClient,
    *,
    base_dir: Path,
    initial_question: str | None,
    verbose: bool,
    show_thinking: bool,
) -> int:
    fmt.reset_state()
    if verbose:
        fmt.repl_splash(
            provider=f"acp: {client.agent_label()}", workspace=str(base_dir)
        )
        _print_acp_status(client, base_dir)
        fmt.info("Type /help for commands, Ctrl-C to interrupt a turn, Ctrl-D to exit.")

    has_turns = False
    ui = ReplUI(
        has_conversation=lambda: has_turns,
        toolbar_fragments=functools.partial(_toolbar_fragments, client),
    )
    ui.build_session(
        history_path=str(base_dir / ".swival" / "acp_repl_history"),
        completer=AcpCompleter(client),
    )

    def run_turn(text: str) -> None:
        nonlocal has_turns
        has_turns = True
        with ui.turn():
            _run_turn(
                client, text, verbose=verbose, show_thinking=show_thinking, repl=True
            )

    ui.start()
    try:
        if initial_question:
            run_turn(initial_question)
        while True:
            ev = ui.next_event(timeout=0.5)
            if ev is None:
                continue
            if ev.kind in ("exit", "eof"):
                break
            if ev.kind != "line":
                continue
            line = ev.text.strip()
            if not line:
                continue
            prev_sid = client.session_id
            handled, should_exit = _handle_local_command(line, client, base_dir)
            if should_exit:
                break
            if handled:
                if client.session_id != prev_sid:
                    has_turns = False
            else:
                run_turn(line)
    finally:
        ui.stop()
    return 0
