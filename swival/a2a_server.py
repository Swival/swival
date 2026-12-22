"""A2A (Agent-to-Agent) server for swival.

Exposes a swival Session as an A2A endpoint so other agents can call it.
Uses starlette + uvicorn for lightweight async HTTP serving.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import contextlib
import hashlib
import hmac
import json
import logging
import re
import shutil
import threading
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from .a2a_types import (
    A2A_VERSION,
    AGENT_CARD_PATH,
    CONTENT_TYPE_NOT_SUPPORTED,
    EVENT_STATUS_UPDATE,
    EVENT_TEXT_CHUNK,
    EVENT_TOOL_ERROR,
    EVENT_TOOL_FINISH,
    EVENT_TOOL_START,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_CANCEL_TASK,
    METHOD_CREATE_PUSH_CONFIG,
    METHOD_DELETE_PUSH_CONFIG,
    METHOD_GET_EXTENDED_CARD,
    METHOD_GET_PUSH_CONFIG,
    METHOD_GET_TASK,
    METHOD_LIST_PUSH_CONFIGS,
    METHOD_LIST_TASKS,
    METHOD_NOT_FOUND,
    METHOD_SEND_MESSAGE,
    METHOD_SEND_STREAMING_MESSAGE,
    METHOD_SUBSCRIBE_TO_TASK,
    PARSE_ERROR,
    PUSH_NOTIFICATION_NOT_SUPPORTED,
    ROLE_AGENT,
    ROLE_USER,
    STATE_CANCELED,
    STATE_COMPLETED,
    STATE_FAILED,
    STATE_INPUT_REQUIRED,
    STATE_SUBMITTED,
    STATE_WORKING,
    TASK_NOT_CANCELABLE,
    TASK_NOT_FOUND,
    TASK_STATES,
    TERMINAL_STATES,
    UNSUPPORTED_OPERATION,
    VERSION_HEADER,
    VERSION_NOT_SUPPORTED,
    Message,
    state_label,
)
from .session import Session

# Serve mode is the one place where stdlib logging is the primary diagnostics
# channel. A2A server lifecycle/errors should integrate with uvicorn/ASGI host
# logging rather than the interactive Rich CLI formatter.
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_TTL = 3600  # 1 hour
DEFAULT_MAX_SESSIONS = 100
CLEANUP_INTERVAL = 300  # 5 minutes
DEFAULT_MAX_REQUEST_SIZE = 1_048_576  # 1 MB
DEFAULT_MAX_REQUESTS_PER_MINUTE = 60
DEFAULT_MAX_CONCURRENT = 10
DEFAULT_HEARTBEAT_INTERVAL = 15.0  # seconds
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 100

_PUSH_METHODS = frozenset(
    {
        METHOD_CREATE_PUSH_CONFIG,
        METHOD_GET_PUSH_CONFIG,
        METHOD_LIST_PUSH_CONFIGS,
        METHOD_DELETE_PUSH_CONFIG,
    }
)

_WILDCARD_HOSTS = ("0.0.0.0", "::", "")
_HOST_HEADER_RE = re.compile(
    r"(?:[A-Za-z0-9._-]+|\[[0-9A-Fa-f:.]+\])(?::([0-9]{1,5}))?"
)


# ---------------------------------------------------------------------------
# Task dataclass (server-side, not the same as a2a_types.Task which is
# the client-side wire representation)
# ---------------------------------------------------------------------------


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass
class A2aTask:
    """Server-side task record."""

    id: str
    context_id: str
    status: str = STATE_SUBMITTED
    status_message: dict | None = None
    status_ms: int = field(default_factory=_now_ms)  # time of the last change
    messages: list[dict] = field(default_factory=list)
    artifacts: list[dict] = field(default_factory=list)
    cancel_flag: threading.Event = field(default_factory=threading.Event)

    def set_status(self, state: str, text: str | None = None) -> None:
        """Change the state, with an optional explanation for the client."""
        self.status = state
        self.status_ms = _now_ms()
        self.status_message = None
        if text:
            self.status_message = Message(
                role=ROLE_AGENT,
                parts=[{"text": text}],
                context_id=self.context_id,
                task_id=self.id,
            ).to_wire()
            self.messages.append(self.status_message)

    def status_to_wire(self) -> dict:
        timestamp = _EPOCH + timedelta(milliseconds=self.status_ms)
        status: dict[str, Any] = {
            "state": self.status,
            "timestamp": timestamp.isoformat(timespec="milliseconds")[:-6] + "Z",
        }
        if self.status_message is not None:
            status["message"] = self.status_message
        return status

    def to_wire(
        self, history_length: int | None = None, *, include_artifacts: bool = True
    ) -> dict:
        """Serialize to A2A v1.0 wire format (camelCase)."""
        result: dict[str, Any] = {
            "id": self.id,
            "contextId": self.context_id,
            "status": self.status_to_wire(),
        }
        if include_artifacts:
            result["artifacts"] = list(self.artifacts)
        skipped = 0
        if history_length is not None:
            skipped = max(0, len(self.messages) - history_length)
        if history := self.messages[skipped:]:
            result["history"] = history
        return result


class _TaskRun:
    """One message being worked on, and the streams that follow it.

    Everything here runs on the event loop.
    """

    def __init__(self, task: A2aTask, message: dict, text: str):
        self.task = task
        self.message = message
        self.text = text
        self.finished = asyncio.Event()
        # A copy, because the next message can change the task before we send the reply.
        self.settled: A2aTask | None = None
        self._streams: set[asyncio.Queue] = set()
        self._artifact_id = str(uuid.uuid4())
        self._answer = ""

    def subscribe(self) -> asyncio.Queue:
        """Return a queue of updates, with None at the end."""
        queue: asyncio.Queue = asyncio.Queue()
        self._streams.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self._streams.discard(queue)

    def _publish(self, payload: dict | None) -> None:
        for queue in self._streams:
            queue.put_nowait(payload)

    def start(self) -> None:
        self.task.messages.append(self.message)
        self.task.set_status(STATE_WORKING)
        self._publish(_status_update(self.task))

    def set_answer(self, text: str) -> None:
        """Set the answer, or replace the previous one."""
        if not text or text == self._answer:
            return
        artifact = {"artifactId": self._artifact_id, "parts": [{"text": text}]}
        if self._answer:
            self.task.artifacts[-1] = artifact
        else:
            self.task.artifacts.append(artifact)
        self._answer = text
        self._publish(
            {
                "artifactUpdate": {
                    "taskId": self.task.id,
                    "contextId": self.task.context_id,
                    "artifact": artifact,
                }
            }
        )

    def on_event(self, kind: str, data: dict) -> None:
        """Pass an event of the agent loop on to the streams."""
        if self.finished.is_set():
            return
        if kind == EVENT_TEXT_CHUNK:
            self.set_answer(data.get("text", ""))
        elif (metadata := _event_metadata(kind, data)) is not None:
            self._publish(_status_update(self.task, metadata))

    def finish(self, state: str, text: str | None = None) -> None:
        """End the task and its streams.

        After a cancellation, this is called again when the agent stops, and does nothing.
        """
        if self.finished.is_set():
            return
        self.task.set_status(state, text)
        self.settled = replace(
            self.task,
            messages=list(self.task.messages),
            artifacts=list(self.task.artifacts),
        )
        self._publish(_status_update(self.task))
        self._publish(None)
        self.finished.set()


# ---------------------------------------------------------------------------
# Rate limiter (sliding window per key)
# ---------------------------------------------------------------------------


class _RateLimiter:
    """Simple in-memory sliding-window rate limiter."""

    def __init__(self, max_requests: int, window: float = 60.0):
        self._max = max_requests
        self._window = window
        self._hits: dict[str, collections.deque] = {}

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        q = self._hits.setdefault(key, collections.deque())
        # Evict old entries
        while q and q[0] <= now - self._window:
            q.popleft()
        if len(q) >= self._max:
            return False
        q.append(now)
        # Periodically prune expired keys to prevent unbounded dict growth
        if len(self._hits) > self._max * 10:
            expired = [
                k for k, v in self._hits.items() if not v or v[-1] <= now - self._window
            ]
            for k in expired:
                del self._hits[k]
        return True


# ---------------------------------------------------------------------------
# Agent Card generation
# ---------------------------------------------------------------------------


def _failure_text(exc: BaseException) -> str:
    """Text for a failed task.

    An instruction set that does not fit is an expected refusal with a remedy
    in it. Labelling that "internal error" would hide the one useful part.
    """
    from .instructions import InstructionLoadError

    if isinstance(exc, InstructionLoadError):
        return str(exc)
    return f"Internal error: {exc}"


def _build_skills_list(skills: list[dict] | None) -> list[dict]:
    """Convert skill dicts to A2A AgentSkill wire format (camelCase keys).

    The protocol requires at least one skill, and all of these fields.
    """
    if not skills:
        skills = [
            {
                "id": "ask",
                "description": "Ask a question or give a task in natural language",
            }
        ]
    result = []
    for s in skills:
        name = s.get("name") or s["id"]
        entry: dict[str, Any] = {
            "id": s["id"],
            "name": name,
            "description": s.get("description") or name,
            "tags": s.get("tags") or [s["id"]],
        }
        if "examples" in s:
            entry["examples"] = s["examples"]
        result.append(entry)
    return result


def build_agent_card(
    session_kwargs: dict,
    host: str,
    port: int,
    *,
    auth_token: str | None = None,
    name: str | None = None,
    description: str | None = None,
    skills: list[dict] | None = None,
) -> dict:
    """Auto-generate an A2A Agent Card from session config.

    Returns a dict ready to be served as JSON at /.well-known/agent-card.json.
    """
    if name is None:
        provider = session_kwargs.get("provider", "lmstudio")
        model = session_kwargs.get("model") or "default"
        name = f"swival ({provider}/{model})"
    if description is None:
        description = (
            "A coding agent powered by swival. Accepts natural-language tasks "
            "and executes them using tool-augmented LLM reasoning."
        )

    url_host = f"[{host}]" if ":" in host else host
    url = f"http://{url_host}:{port}/"

    card: dict[str, Any] = {
        "name": name,
        "description": description,
        "version": "0.1.0",
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "extendedAgentCard": False,
        },
        "supportedInterfaces": [
            {
                "protocolBinding": "JSONRPC",
                "protocolVersion": A2A_VERSION,
                "url": url,
            }
        ],
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "skills": _build_skills_list(skills),
    }

    if auth_token:
        card["securitySchemes"] = {
            "bearer": {"httpAuthSecurityScheme": {"scheme": "Bearer"}}
        }
        card["securityRequirements"] = [{"schemes": {"bearer": {"list": []}}}]

    return card


# ---------------------------------------------------------------------------
# JSON-RPC helpers
# ---------------------------------------------------------------------------


_ERROR_REASONS = {
    TASK_NOT_FOUND: "TASK_NOT_FOUND",
    TASK_NOT_CANCELABLE: "TASK_NOT_CANCELABLE",
    PUSH_NOTIFICATION_NOT_SUPPORTED: "PUSH_NOTIFICATION_NOT_SUPPORTED",
    UNSUPPORTED_OPERATION: "UNSUPPORTED_OPERATION",
    CONTENT_TYPE_NOT_SUPPORTED: "CONTENT_TYPE_NOT_SUPPORTED",
    VERSION_NOT_SUPPORTED: "VERSION_NOT_SUPPORTED",
}


class _RpcError(Exception):
    """A request we refuse, reported to the client as a JSON-RPC error."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict:
    """Build a JSON-RPC 2.0 error response."""
    error: dict[str, Any] = {"code": code, "message": message}
    if code in _ERROR_REASONS:
        error["data"] = [
            {
                "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                "reason": _ERROR_REASONS[code],
                "domain": "a2a-protocol.org",
            }
        ]
    return {"jsonrpc": "2.0", "id": req_id, "error": error}


def _jsonrpc_result(req_id: Any, result: Any) -> dict:
    """Build a JSON-RPC 2.0 success response."""
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": result,
    }


def _int_param(params: dict, name: str, low: int, high: int | None = None):
    value = params.get(name)
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < low
        or (high is not None and value > high)
    ):
        limits = f"at least {low}" if high is None else f"between {low} and {high}"
        raise _RpcError(INVALID_PARAMS, f"'{name}' must be an integer, {limits}")
    return value


def _str_param(params: dict, name: str) -> str | None:
    value = params.get(name)
    if value is not None and not isinstance(value, str):
        raise _RpcError(INVALID_PARAMS, f"'{name}' must be a string")
    return value or None


def _message_text(message: Any) -> str:
    """Check a client's message and return its text."""
    if not isinstance(message, dict):
        raise _RpcError(INVALID_PARAMS, "'message' is required and must be an object")
    if not _str_param(message, "messageId"):
        raise _RpcError(INVALID_PARAMS, "'message.messageId' is required")
    if message.get("role") != ROLE_USER:
        raise _RpcError(INVALID_PARAMS, f"'message.role' must be {ROLE_USER!r}")
    parts = message.get("parts")
    if (
        not isinstance(parts, list)
        or not parts
        or not all(isinstance(p, dict) for p in parts)
    ):
        raise _RpcError(
            INVALID_PARAMS, "'message.parts' must be a non-empty list of part objects"
        )
    if any("text" not in p for p in parts):
        raise _RpcError(
            CONTENT_TYPE_NOT_SUPPORTED,
            "This agent only reads text. Send files and data as text parts.",
        )
    if not all(isinstance(p["text"], str) for p in parts):
        raise _RpcError(INVALID_PARAMS, "'text' must be a string in every part")
    text = "\n".join(p["text"] for p in parts)
    if not text.strip():
        raise _RpcError(INVALID_PARAMS, "Empty message text")
    return text


def _page_token(task: A2aTask) -> str:
    return base64.urlsafe_b64encode(f"{task.status_ms}:{task.id}".encode()).decode()


def _parse_page_token(token: str) -> tuple[int, str]:
    try:
        status_ms, _, task_id = base64.urlsafe_b64decode(token).decode().partition(":")
        return int(status_ms), task_id
    except ValueError:
        raise _RpcError(INVALID_PARAMS, "'pageToken' is not valid") from None


def _parse_timestamp(value: str) -> float:
    """Milliseconds since the epoch."""
    try:
        return (datetime.fromisoformat(value) - _EPOCH) / timedelta(milliseconds=1)
    except (ValueError, TypeError):
        raise _RpcError(
            INVALID_PARAMS,
            "'statusTimestampAfter' must be a UTC time such as 2026-01-31T10:00:00Z",
        ) from None


# ---------------------------------------------------------------------------
# A2aServer
# ---------------------------------------------------------------------------


class A2aServer:
    """Serves a swival Session over A2A protocol.

    Each unique contextId gets its own Session instance with persistent
    conversation state (via Session.ask()). Tasks are tracked in memory.
    """

    def __init__(
        self,
        session_kwargs: dict,
        host: str = "0.0.0.0",
        port: int = 8080,
        auth_token: str | None = None,
        ttl: int = DEFAULT_TTL,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        name: str | None = None,
        description: str | None = None,
        skills: list[dict] | None = None,
        max_request_size: int = DEFAULT_MAX_REQUEST_SIZE,
        max_requests_per_minute: int = DEFAULT_MAX_REQUESTS_PER_MINUTE,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
    ):
        self.session_kwargs = dict(session_kwargs)
        self.host = host
        self.port = port
        self.auth_token = auth_token
        self.ttl = ttl
        self.max_sessions = max_sessions
        self.heartbeat_interval = heartbeat_interval

        # context_id -> Session
        self._sessions: dict[str, Session] = {}
        # context_id -> last-access monotonic time
        self._session_access: dict[str, float] = {}
        # context_id -> asyncio.Lock (serialize per-context calls)
        self._context_locks: dict[str, asyncio.Lock] = {}

        # task_id -> A2aTask
        self._tasks: dict[str, A2aTask] = {}
        # context_id -> [task_id, ...]
        self._context_tasks: dict[str, list[str]] = {}

        # task_id -> its run, in progress or waiting for its turn
        self._runs: dict[str, _TaskRun] = {}
        # Without a reference, Python may delete a task that is still running.
        self._background: set[asyncio.Task] = set()

        # Rate limiting & concurrency
        self._rate_limiter = _RateLimiter(max_requests_per_minute)
        self._max_request_size = max_request_size
        self._max_concurrent = max_concurrent

        # Agent card (built once)
        self._agent_card = build_agent_card(
            session_kwargs,
            host,
            port,
            auth_token=auth_token,
            name=name,
            description=description,
            skills=skills,
        )

        self._cleanup_task: asyncio.Task | None = None
        self._app: Starlette | None = None

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def _create_session(self, context_id: str) -> Session:
        """Create a new Session for a context, respecting max_sessions via LRU.

        Raises RuntimeError if the hard cap is reached and no idle session
        can be evicted (all existing contexts are actively processing).
        """
        if len(self._sessions) >= self.max_sessions:
            self._evict_lru()
        if len(self._sessions) >= self.max_sessions:
            raise RuntimeError(
                f"Session limit reached ({self.max_sessions}): "
                "all contexts are actively processing"
            )
        # Per-context scratch directory for race-free temp files (todo, cmd_output).
        # Use a hash of the contextId to avoid path traversal from client-supplied
        # values (contextId can be arbitrary strings like "../../tmp/pwn").
        safe_id = hashlib.sha256(context_id.encode()).hexdigest()[:16]
        base_dir = self.session_kwargs.get("base_dir", ".")
        scratch_dir = str(Path(base_dir) / ".swival" / "contexts" / safe_id)
        # Disable continue-here: it exists for humans resuming interrupted CLI
        # sessions; A2A clients retry via the protocol.
        kwargs = {
            **self.session_kwargs,
            "scratch_dir": scratch_dir,
            "continue_here": False,
        }
        session = Session(**kwargs)
        self._sessions[context_id] = session
        self._session_access[context_id] = time.monotonic()
        logger.info("Created session for context %s", context_id)
        return session

    def _get_or_create_session(self, context_id: str) -> Session:
        """Get existing session or create a new one."""
        session = self._sessions.get(context_id)
        if session is None:
            session = self._create_session(context_id)
        self._session_access[context_id] = time.monotonic()
        return session

    def _get_context_lock(self, context_id: str) -> asyncio.Lock:
        """Get or create the per-context asyncio lock."""
        if context_id not in self._context_locks:
            self._context_locks[context_id] = asyncio.Lock()
        return self._context_locks[context_id]

    def _busy_contexts(self) -> set[str]:
        """Contexts with a run in progress or waiting for its turn."""
        return {run.task.context_id for run in self._runs.values()}

    def _evict_lru(self) -> None:
        """Evict the least-recently-used idle session to make room."""
        # Only consider contexts that are not actively processing
        busy = self._busy_contexts()
        candidates = {
            ctx: ts for ctx, ts in self._session_access.items() if ctx not in busy
        }
        if not candidates:
            return
        oldest_ctx = min(candidates, key=candidates.get)  # type: ignore[arg-type]
        self._remove_context(oldest_ctx)
        logger.info("Evicted LRU session for context %s", oldest_ctx)

    def _remove_context(self, context_id: str) -> None:
        """Remove a context and all its associated state."""
        session = self._sessions.pop(context_id, None)
        if session is not None:
            # Clean up per-context scratch directory (todo, cmd_output, etc.)
            if session.scratch_dir:
                shutil.rmtree(session.scratch_dir, ignore_errors=True)
            # Best-effort cleanup
            try:
                session.__exit__(None, None, None)
            except Exception:
                logger.debug(
                    "Error closing session for context %s", context_id, exc_info=True
                )
        self._session_access.pop(context_id, None)
        self._context_locks.pop(context_id, None)
        # Remove associated tasks
        task_ids = self._context_tasks.pop(context_id, [])
        for tid in task_ids:
            self._tasks.pop(tid, None)

    # ------------------------------------------------------------------
    # Task management
    # ------------------------------------------------------------------

    def _create_task(self, context_id: str) -> A2aTask:
        """Create a new task for a context."""
        task = A2aTask(id=str(uuid.uuid4()), context_id=context_id)
        self._tasks[task.id] = task
        self._context_tasks.setdefault(context_id, []).append(task.id)
        return task

    def _forget_task(self, task: A2aTask) -> None:
        self._tasks.pop(task.id, None)
        siblings = self._context_tasks.get(task.context_id, [])
        if task.id in siblings:
            siblings.remove(task.id)
        if not siblings:
            self._context_tasks.pop(task.context_id, None)

    def _find_task(self, params: dict) -> A2aTask:
        task_id = _str_param(params, "id")
        if not task_id:
            raise _RpcError(INVALID_PARAMS, "Missing 'id' in params")
        task = self._tasks.get(task_id)
        if task is None:
            raise _RpcError(TASK_NOT_FOUND, f"Task not found: {task_id}")
        return task

    # ------------------------------------------------------------------
    # TTL cleanup
    # ------------------------------------------------------------------

    async def _cleanup_loop(self) -> None:
        """Background coroutine that periodically removes expired sessions/tasks."""
        while True:
            await asyncio.sleep(CLEANUP_INTERVAL)
            try:
                self._cleanup_expired()
            except Exception:
                logger.debug("Cleanup error", exc_info=True)

    def _cleanup_expired(self) -> None:
        """Remove sessions and tasks older than TTL, plus orphaned locks."""
        now = time.monotonic()
        busy = self._busy_contexts()
        expired = [
            ctx_id
            for ctx_id, last_access in self._session_access.items()
            if now - last_access > self.ttl and ctx_id not in busy
        ]
        for ctx_id in expired:
            self._remove_context(ctx_id)
            logger.info("Expired session for context %s", ctx_id)
        # Clean up orphaned locks (contexts that were removed but locks linger)
        orphaned = set(self._context_locks) - set(self._sessions)
        for ctx_id in orphaned:
            self._context_locks.pop(ctx_id, None)

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def _check_auth(self, request: Request) -> str | None:
        """Check bearer auth if configured. Returns error message or None."""
        if not self.auth_token:
            return None
        auth = request.headers.get("authorization", "")
        if not auth.startswith("Bearer "):
            return "Missing or invalid Authorization header"
        token = auth[7:]
        # compare_digest rejects non-ASCII str, so compare bytes.
        if not hmac.compare_digest(
            token.encode("utf-8", "surrogateescape"), self.auth_token.encode("utf-8")
        ):
            return "Invalid bearer token"
        return None

    def _rate_limit_key(self, request: Request) -> str:
        """Derive the rate-limit key from the request."""
        auth = request.headers.get("authorization", "")
        if self.auth_token and auth.startswith("Bearer "):
            return f"token:{auth[7:20]}"
        return f"ip:{request.client.host}" if request.client else "ip:unknown"

    def _prepare_run(self, message: dict, text: str) -> _TaskRun:
        """Find or create the task a message is for."""
        context_id = _str_param(message, "contextId")
        task_id = _str_param(message, "taskId")
        if task_id:
            task = self._find_task({"id": task_id})
            if context_id and context_id != task.context_id:
                raise _RpcError(INVALID_PARAMS, "contextId does not match taskId")
            if task.status in TERMINAL_STATES:
                raise _RpcError(
                    UNSUPPORTED_OPERATION,
                    f"Task {task_id} is already {state_label(task.status)}. To "
                    "continue the conversation, send its contextId without a taskId.",
                )
            if task_id in self._runs:
                raise _RpcError(
                    UNSUPPORTED_OPERATION,
                    f"Task {task_id} is still working on the previous message. "
                    "Wait until it's done, or cancel it.",
                )
            task.cancel_flag = threading.Event()
        else:
            task = self._create_task(context_id or str(uuid.uuid4()))

        kept = Message(
            parts=[{"text": part["text"]} for part in message["parts"]],
            context_id=task.context_id,
            task_id=task.id,
            message_id=message["messageId"],
        )
        run = _TaskRun(task, kept.to_wire(), text)
        self._runs[task.id] = run
        return run

    async def _start_run(self, run: _TaskRun) -> None:
        """Wait for the context to be free, then start working in the background."""
        task = run.task
        context_id = task.context_id
        lock = self._get_context_lock(context_id)
        acquired = False
        session = None
        try:
            acquired = await lock.acquire()
            # The task may have been canceled while it was waiting.
            if not run.finished.is_set():
                session = self._get_or_create_session(context_id)
        except RuntimeError as exc:
            raise _RpcError(INTERNAL_ERROR, str(exc)) from exc
        finally:
            if session is None:
                self._runs.pop(task.id, None)
                if acquired:
                    lock.release()
                if context_id not in self._sessions:
                    self._context_locks.pop(context_id, None)
        if session is None:
            return

        run.start()
        loop = asyncio.get_running_loop()
        session.event_callback = lambda kind, data: loop.call_soon_threadsafe(
            run.on_event, kind, data
        )
        session.cancel_flag = task.cancel_flag
        self._spawn(self._work(run, session, lock))

    async def _work(self, run: _TaskRun, session: Session, lock: asyncio.Lock) -> None:
        """Run the agent until it's done, even if the client is gone."""
        task = run.task
        try:
            try:
                result = await asyncio.to_thread(session.ask, run.text)
            finally:
                await asyncio.sleep(0)  # let the last events arrive first
            state, text = STATE_COMPLETED, None
            if result.exhausted and result.answer is None:
                state = STATE_INPUT_REQUIRED
                text = "The agent ran out of turns. Send another message to let it continue."
            elif result.exhausted:
                state = STATE_FAILED
                text = "The agent ran out of turns before it was done."
            if not run.finished.is_set():
                run.set_answer(result.answer or "")
        except Exception as exc:
            logger.error(
                "Session.ask() failed for context %s: %s",
                task.context_id,
                exc,
                exc_info=True,
            )
            state, text = STATE_FAILED, _failure_text(exc)
        finally:
            session.event_callback = None
            session.cancel_flag = None
            # After a long run, the context would look unused.
            self._session_access[task.context_id] = time.monotonic()
            self._runs.pop(task.id, None)
            lock.release()
        # An agent that we stop often fails, but the task was still canceled.
        run.finish(STATE_CANCELED if task.cancel_flag.is_set() else state, text)

    async def _start_queued(self, run: _TaskRun) -> None:
        try:
            await self._start_run(run)
        except _RpcError as exc:
            run.finish(STATE_FAILED, str(exc))
        except Exception as exc:
            logger.exception("Could not start task %s", run.task.id)
            run.finish(STATE_FAILED, _failure_text(exc))

    def _spawn(self, coro) -> None:
        background = asyncio.create_task(coro)
        self._background.add(background)
        background.add_done_callback(self._background.discard)

    async def _accept_message(self, params: dict) -> tuple[_TaskRun, int | None]:
        """Start working on a message.

        Returns its run, and how much history the client wants.
        """
        text = _message_text(params.get("message"))
        config = params.get("configuration") or {}
        if not isinstance(config, dict):
            raise _RpcError(INVALID_PARAMS, "'configuration' must be an object")
        if config.get("taskPushNotificationConfig"):
            raise _RpcError(
                PUSH_NOTIFICATION_NOT_SUPPORTED, "Push notifications are not supported"
            )
        history_length = _int_param(config, "historyLength", 0)

        run = self._prepare_run(params["message"], text)
        is_new = run.task.status == STATE_SUBMITTED
        if any(
            other is not run and other.task.context_id == run.task.context_id
            for other in self._runs.values()
        ):
            run.task.set_status(STATE_SUBMITTED)
            self._spawn(self._start_queued(run))
        else:
            try:
                await self._start_run(run)
            except BaseException:
                if is_new:
                    self._forget_task(run.task)
                raise
        return run, history_length

    def _follow(
        self, task: A2aTask, req_id: Any, history_length: int | None = None
    ) -> StreamingResponse:
        """Stream the current state of a task, then its updates if it's running."""
        run = self._runs.get(task.id)
        queue = run.subscribe() if run is not None else None
        first = _sse_frame(req_id, {"task": task.to_wire(history_length)})

        async def frames() -> AsyncIterator[str]:
            last_event = time.monotonic()
            try:
                yield first
                while queue is not None:
                    try:
                        payload = await asyncio.wait_for(
                            queue.get(), timeout=self.heartbeat_interval
                        )
                    except TimeoutError:
                        if not queue.empty():
                            continue
                        idle = round(time.monotonic() - last_event, 1)
                        heartbeat = {"type": "heartbeat", "idle": idle}
                        yield _sse_frame(req_id, _status_update(task, heartbeat))
                        continue
                    if payload is None:
                        return
                    last_event = time.monotonic()
                    yield _sse_frame(req_id, payload)
            finally:
                if run is not None:
                    run.unsubscribe(queue)

        return StreamingResponse(
            frames(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def _handle_send_message(self, params: dict) -> dict:
        run, history_length = await self._accept_message(params)
        config = params.get("configuration") or {}
        if config.get("returnImmediately") is not True:
            await run.finished.wait()
        return {"task": (run.settled or run.task).to_wire(history_length)}

    async def _handle_send_streaming_message(
        self, params: dict, req_id: Any
    ) -> StreamingResponse:
        run, history_length = await self._accept_message(params)
        return self._follow(run.task, req_id, history_length)

    async def _handle_subscribe(self, params: dict, req_id: Any) -> StreamingResponse:
        task = self._find_task(params)
        if task.status in TERMINAL_STATES:
            raise _RpcError(
                UNSUPPORTED_OPERATION,
                f"Task {task.id} is already {state_label(task.status)}. "
                "Use GetTask to read its result.",
            )
        return self._follow(task, req_id)

    async def _handle_get_task(self, params: dict) -> dict:
        return self._find_task(params).to_wire(_int_param(params, "historyLength", 0))

    async def _handle_list_tasks(self, params: dict) -> dict:
        """One page of tasks, the most recently updated first."""
        context_id = _str_param(params, "contextId")
        state = _str_param(params, "status")
        if state and state not in TASK_STATES:
            raise _RpcError(
                INVALID_PARAMS,
                f"'status' must be one of {', '.join(sorted(TASK_STATES))}",
            )
        history_length = _int_param(params, "historyLength", 0)
        page_size = _int_param(params, "pageSize", 1, MAX_PAGE_SIZE)
        page_size = page_size or DEFAULT_PAGE_SIZE
        updated_after = _str_param(params, "statusTimestampAfter")
        page_token = _str_param(params, "pageToken")

        tasks = [
            task
            for task in self._tasks.values()
            if (not context_id or task.context_id == context_id)
            and (not state or task.status == state)
        ]
        if updated_after:
            oldest = _parse_timestamp(updated_after)
            tasks = [task for task in tasks if task.status_ms >= oldest]
        total = len(tasks)
        if page_token:
            last_seen = _parse_page_token(page_token)
            tasks = [task for task in tasks if (task.status_ms, task.id) < last_seen]
        tasks.sort(key=lambda task: (task.status_ms, task.id), reverse=True)
        page = tasks[:page_size]
        include_artifacts = params.get("includeArtifacts") is True
        return {
            "tasks": [
                task.to_wire(history_length, include_artifacts=include_artifacts)
                for task in page
            ],
            "nextPageToken": _page_token(page[-1]) if len(tasks) > page_size else "",
            "pageSize": page_size,
            "totalSize": total,
        }

    async def _handle_cancel_task(self, params: dict) -> dict:
        task = self._find_task(params)
        if task.status in TERMINAL_STATES:
            raise _RpcError(
                TASK_NOT_CANCELABLE,
                f"Task {task.id} is already {state_label(task.status)}",
            )
        task.cancel_flag.set()
        run = self._runs.get(task.id)
        if run is not None:
            if task.status != STATE_WORKING:
                # It was still waiting for its turn, so there is no agent to stop.
                del self._runs[task.id]
            run.finish(STATE_CANCELED)
        else:
            task.set_status(STATE_CANCELED)
        return task.to_wire()

    # ------------------------------------------------------------------
    # HTTP handlers
    # ------------------------------------------------------------------

    async def _handle_agent_card(self, request: Request) -> JSONResponse:
        """Serve the Agent Card at /.well-known/agent-card.json."""
        card = self._agent_card
        if self.host in _WILDCARD_HOSTS:
            # Nobody can connect to 0.0.0.0, so give the address this client used.
            requested = request.headers.get("host", "")
            match = _HOST_HEADER_RE.fullmatch(requested)
            if match and int(match[1] or 0) <= 65535:
                # Behind an HTTPS proxy, clients must not send their token in plain text.
                forwarded = request.headers.get("x-forwarded-proto", "").lower()
                scheme = "https" if forwarded == "https" else "http"
                url = f"{scheme}://{requested}/"
                interfaces = [{**i, "url": url} for i in card["supportedInterfaces"]]
                card = {**card, "supportedInterfaces": interfaces}
        return JSONResponse(card)

    async def _handle_jsonrpc(
        self, request: Request
    ) -> JSONResponse | StreamingResponse:
        """Handle JSON-RPC 2.0 requests at POST /."""
        # Auth check
        auth_err = self._check_auth(request)
        if auth_err:
            return JSONResponse(
                _jsonrpc_error(None, -32000, auth_err),
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )

        # Rate limiting
        rl_key = self._rate_limit_key(request)
        if not self._rate_limiter.allow(rl_key):
            return JSONResponse(
                _jsonrpc_error(None, INTERNAL_ERROR, "Rate limit exceeded"),
                status_code=429,
            )

        # Request size check
        content_length = request.headers.get("content-length")
        try:
            cl_int = int(content_length) if content_length else 0
        except (ValueError, TypeError):
            return JSONResponse(
                _jsonrpc_error(None, INVALID_REQUEST, "Invalid Content-Length header"),
                status_code=400,
            )

        def _too_large() -> JSONResponse:
            return JSONResponse(
                _jsonrpc_error(
                    None,
                    INVALID_REQUEST,
                    f"Request body too large (max {self._max_request_size} bytes)",
                ),
                status_code=413,
            )

        # A client can understate or omit Content-Length.
        # The streaming read below enforces the same cap chunk by chunk.
        if cl_int > self._max_request_size:
            return _too_large()

        # Parse body
        try:
            raw = bytearray()
            async for chunk in request.stream():
                if len(raw) + len(chunk) > self._max_request_size:
                    return _too_large()
                raw.extend(chunk)
            body = json.loads(raw)
            # Python accepts NaN and broken Unicode, but we couldn't send them back.
            json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        except Exception:
            return JSONResponse(
                _jsonrpc_error(None, PARSE_ERROR, "Invalid JSON"),
                status_code=400,
            )

        # Validate JSON-RPC envelope
        if not isinstance(body, dict):
            return JSONResponse(
                _jsonrpc_error(None, INVALID_REQUEST, "Request must be a JSON object"),
                status_code=400,
            )

        req_id = body.get("id")
        method = body.get("method")
        params = body.get("params", {})

        if not isinstance(params, dict):
            return JSONResponse(
                _jsonrpc_error(req_id, INVALID_PARAMS, "params must be a JSON object"),
                status_code=200,
            )

        if body.get("jsonrpc") != "2.0":
            return JSONResponse(
                _jsonrpc_error(
                    req_id, INVALID_REQUEST, "Missing or invalid jsonrpc version"
                ),
                status_code=400,
            )

        if not isinstance(method, str) or not method:
            return JSONResponse(
                _jsonrpc_error(req_id, INVALID_REQUEST, "Missing method"),
                status_code=400,
            )

        # Without a version, the protocol says it's 0.3, which we don't support.
        version = (
            request.headers.get(VERSION_HEADER)
            or request.query_params.get(VERSION_HEADER)
            or "0.3"
        )
        if version.split(".")[:2] != A2A_VERSION.split("."):
            return JSONResponse(
                _jsonrpc_error(
                    req_id,
                    VERSION_NOT_SUPPORTED,
                    f"A2A version {version} is not supported. "
                    f"Send the header '{VERSION_HEADER}: {A2A_VERSION}'.",
                )
            )

        if (
            method in (METHOD_SEND_MESSAGE, METHOD_SEND_STREAMING_MESSAGE)
            and len(self._runs) >= self._max_concurrent
        ):
            return JSONResponse(
                _jsonrpc_error(
                    req_id,
                    INTERNAL_ERROR,
                    f"Too many concurrent requests (max {self._max_concurrent})",
                ),
                status_code=429,
            )

        try:
            result = await self._dispatch_method(method, params, req_id)
        except _RpcError as exc:
            return JSONResponse(_jsonrpc_error(req_id, exc.code, str(exc)))
        if isinstance(result, StreamingResponse):
            return result
        return JSONResponse(_jsonrpc_result(req_id, result))

    async def _dispatch_method(
        self, method: str, params: dict, req_id: Any
    ) -> dict | StreamingResponse:
        """Route to the appropriate method handler."""
        if method == METHOD_SEND_MESSAGE:
            return await self._handle_send_message(params)
        if method == METHOD_SEND_STREAMING_MESSAGE:
            return await self._handle_send_streaming_message(params, req_id)
        if method == METHOD_SUBSCRIBE_TO_TASK:
            return await self._handle_subscribe(params, req_id)
        if method == METHOD_GET_TASK:
            return await self._handle_get_task(params)
        if method == METHOD_LIST_TASKS:
            return await self._handle_list_tasks(params)
        if method == METHOD_CANCEL_TASK:
            return await self._handle_cancel_task(params)
        if method in _PUSH_METHODS:
            raise _RpcError(
                PUSH_NOTIFICATION_NOT_SUPPORTED, "Push notifications are not supported"
            )
        if method == METHOD_GET_EXTENDED_CARD:
            raise _RpcError(
                UNSUPPORTED_OPERATION, "This agent has no extended Agent Card"
            )
        raise _RpcError(METHOD_NOT_FOUND, f"Unknown method: {method}")

    # ------------------------------------------------------------------
    # App construction and serve()
    # ------------------------------------------------------------------

    def _build_app(self) -> Starlette:
        """Build the Starlette ASGI application."""
        routes = [
            Route(AGENT_CARD_PATH, self._handle_agent_card, methods=["GET"]),
            Route("/", self._handle_jsonrpc, methods=["POST"]),
        ]

        @contextlib.asynccontextmanager
        async def lifespan(app):
            # Startup
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
            logger.info(
                "A2A server starting on %s:%d (TTL=%ds, max_sessions=%d)",
                self.host,
                self.port,
                self.ttl,
                self.max_sessions,
            )
            yield
            # Shutdown
            if self._cleanup_task is not None:
                self._cleanup_task.cancel()
                self._cleanup_task = None
            for run in self._runs.values():
                run.task.cancel_flag.set()
            if self._background:
                await asyncio.wait(self._background)
            for ctx_id in list(self._sessions):
                self._remove_context(ctx_id)
            logger.info("A2A server shut down, all sessions closed")

        return Starlette(routes=routes, lifespan=lifespan)

    @property
    def app(self) -> Starlette:
        """The ASGI application (for testing or external ASGI servers)."""
        if self._app is None:
            self._app = self._build_app()
        return self._app

    def serve(self) -> None:
        """Start the A2A server (blocking)."""
        import uvicorn

        uvicorn.run(
            self.app,
            host=self.host,
            port=self.port,
            log_level="info",
        )


# ---------------------------------------------------------------------------
# Stream events
# ---------------------------------------------------------------------------


def _sse_frame(req_id: Any, payload: dict) -> str:
    return f"data: {json.dumps(_jsonrpc_result(req_id, payload))}\n\n"


def _status_update(task: A2aTask, metadata: dict | None = None) -> dict:
    update: dict[str, Any] = {
        "taskId": task.id,
        "contextId": task.context_id,
        "status": task.status_to_wire(),
    }
    if metadata is not None:
        update["metadata"] = metadata
    return {"statusUpdate": update}


def _event_metadata(kind: str, data: dict) -> dict | None:
    """Describe an agent event for the clients, or return None to skip it."""
    if kind in (EVENT_TOOL_START, EVENT_TOOL_FINISH, EVENT_TOOL_ERROR):
        metadata = {"type": kind, "tool": data.get("name", "")}
        for key in ("elapsed", "error"):
            if key in data:
                metadata[key] = data[key]
        return metadata
    if kind == EVENT_STATUS_UPDATE:
        # Pass through the full event data as metadata so subtypes
        # (reasoning, cancelled, progress) are preserved for clients.
        return {"type": "progress", **data}
    return None
