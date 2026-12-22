"""MCP (Model Context Protocol) client integration for swival.

Manages connections to multiple MCP servers and exposes their tools
in OpenAI function-calling format alongside swival's built-in tools.
"""

import asyncio
import atexit
import concurrent.futures
import copy
import functools
import json
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, NamedTuple

from ._env import child_env
from .report import ConfigError

_SERVER_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_-]")
_DOUBLE_UNDER_RE = re.compile(r"__+")

_HTTP_TRANSPORT_ALIASES = {
    "http": "streamable-http",
    "streamable-http": "streamable-http",
    "streamable_http": "streamable-http",
    "sse": "sse",
}
_KNOWN_TRANSPORTS = _HTTP_TRANSPORT_ALIASES.keys() | {"stdio"}

_HTTP_CONNECT_TIMEOUT = 10
_HTTP_READ_TIMEOUT = 300

# How long a server gets to start and list its tools before we skip it.
# A stuck server holds up startup that long, so keep it short.
_STARTUP_TIMEOUT = 10

# How long one tool call may run before we give up on it. Shorter than
# _HTTP_READ_TIMEOUT, so this is what bounds a call over any transport.
_CALL_TIMEOUT = 120


class McpShutdownError(Exception):
    """Raised when call_tool() is invoked during or after shutdown."""


class McpWaitTimeout(TimeoutError):
    """Our deadline on a background-loop call expired before the call returned.

    A bare ``TimeoutError`` out of the coroutine means something else: the SDK
    dispatcher re-raises one when a transport's bounded send fails, which is a
    broken connection rather than a slow peer.
    """


class OutputSchemaError(Exception):
    """The server's result does not match the tool's output schema."""


@functools.cache
def _checked_session_class(base):
    """ClientSession that reports output-schema failures with their own type.

    The SDK raises a plain RuntimeError, which we would take for a broken
    connection.
    """

    class CheckedClientSession(base):
        async def validate_tool_result(self, name, result):
            try:
                await super().validate_tool_result(name, result)
            except RuntimeError as e:
                raise OutputSchemaError(str(e)) from e

    return CheckedClientSession


class _McpConnectionLost(Exception):
    """The connection or the client library failed during a call.

    It is raised by that call, so the failure is never blamed on another call
    to the same server.
    """

    def __init__(self, result: "McpCallResult"):
        super().__init__(result.text)
        self.result = result


class McpCallAborted(Exception):
    """The caller gave up waiting for a call.

    The server may still carry it out.
    """


class McpCallResult(NamedTuple):
    """Outcome of one tool call.

    ``text`` is the server's output on success, and a host-written line
    starting with ``error:`` on failure.
    ``details`` holds any failure text the server wrote or could have shaped,
    which the caller must label as untrusted before the model sees it.
    """

    text: str
    is_error: bool = False
    details: str = ""


def _host_error(message: str, details: str = "") -> McpCallResult:
    return McpCallResult(f"error: {message}", True, details)


class McpData(NamedTuple):
    """Result of a tool call made by a run_python snippet.

    ``value`` is the structured content if the server sent any, the parsed
    value if the only content is JSON text, and the text otherwise.
    ``error`` is set instead when the call failed.

    ``cause`` says why a failed call got no answer from the server:
    ``timeout``, ``aborted``, ``connection_lost``, or ``shutdown``.
    In those cases the server may still carry the call out.
    """

    value: Any = None
    error: McpCallResult | None = None
    cause: str | None = None


def _http_transport_order(config: dict) -> list[str]:
    """Transports to try for a URL-backed server, in preference order.

    A declared ``type`` or ``transport`` pins the choice.
    With neither, try Streamable HTTP and fall back to the HTTP+SSE transport
    it deprecated, as the spec's compatibility guidance asks clients to do.
    """
    declared = config.get("type") or config.get("transport")
    if isinstance(declared, str):
        pinned = _HTTP_TRANSPORT_ALIASES.get(declared.strip().lower())
        if pinned:
            return [pinned]
    return ["streamable-http", "sse"]


def _startup_timeout(config: dict) -> float:
    return config.get("startup_timeout", _STARTUP_TIMEOUT)


@asynccontextmanager
async def _http_streams(transport: str, url: str, headers: dict | None):
    """Open the read and write streams of one HTTP transport.

    Both clients yield those two first, and Streamable HTTP adds a session-id
    getter that we have no use for.
    """
    if transport == "sse":
        from mcp.client.sse import sse_client

        async with sse_client(
            url=url,
            headers=headers,
            timeout=_HTTP_CONNECT_TIMEOUT,
            sse_read_timeout=_HTTP_READ_TIMEOUT,
        ) as (read, write, *_):
            yield read, write
        return

    # The timeout has to be httpx2's own type. Handing this an httpx.Timeout
    # instead survives client construction and only fails deep inside the
    # transport, as an arithmetic TypeError that names neither library.
    import httpx2
    from mcp.client.streamable_http import (
        create_mcp_http_client,
        streamable_http_client,
    )

    async with create_mcp_http_client(
        headers=headers,
        timeout=httpx2.Timeout(_HTTP_CONNECT_TIMEOUT, read=_HTTP_READ_TIMEOUT),
    ) as client:
        async with streamable_http_client(url, http_client=client) as (
            read,
            write,
            *_,
        ):
            yield read, write


def is_known_transport(value: str) -> bool:
    """Whether a declared ``type``/``transport`` names a transport we speak."""
    return value.strip().lower() in _KNOWN_TRANSPORTS


def _describe_exception(exc: BaseException) -> str:
    """Render an exception for a user-facing notice.

    The MCP SDK's transports bury real failures in an ExceptionGroup that
    stringifies as "unhandled errors in a TaskGroup", so report the leaves.
    """
    if isinstance(exc, BaseExceptionGroup):
        leaves = [_describe_exception(sub) for sub in exc.exceptions]
        return "; ".join(dict.fromkeys(leaves)) or str(exc)
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


async def _close_quietly(stack) -> BaseException | None:
    """Unwind an exit stack, returning whatever it raised instead of propagating."""
    try:
        await stack.aclose()
    except BaseException as exc:
        return exc
    return None


def _normalize_roots(roots) -> list[tuple[str, str]]:
    """Turn workspace directories into the ``(uri, name)`` pairs roots/list returns.

    Anything that is not a readable directory is dropped: servers pick where to
    write from this list, so a root aimed at a missing path is worse than none.
    """
    pairs: dict[str, str] = {}
    for entry in roots or ():
        try:
            path = Path(entry).expanduser().resolve()
            if not path.is_dir():
                continue
            # Path("/").name is empty, and --add-dir / reaches here.
            pairs.setdefault(path.as_uri(), path.name or str(path))
        except (OSError, ValueError):
            continue
    return list(pairs.items())


def workspace_roots(files_mode: str, base_dir, add_dirs) -> list:
    """The directories to hand MCP servers under a given file-access mode.

    ``--files none`` gets nothing, matching a mode that grants no workspace
    access.  ``--files all`` still gets only the workspace and the ``--add-dir``
    grants: a root list cannot say "anywhere", and the filesystem root is a poor
    thing to hand a server.  Read-only grants stay out throughout, since a root
    carries no read-only marker and a server would take one as writable.
    """
    if files_mode == "none":
        return []
    return [base_dir, *add_dirs]


def _jail_stdio_command(
    command: str, args: list[str], net_jail: list[str] | None
) -> tuple[str, list[str]]:
    """Rewrite a stdio server launch through the network-jail prefix, if any."""
    if not net_jail:
        return command, list(args)
    return net_jail[0], [*net_jail[1:], command, *args]


class McpManager:
    """Manages connections to multiple MCP servers.

    Runs an asyncio event loop in a background daemon thread.
    All public methods are synchronous — they submit coroutines via
    run_coroutine_threadsafe() and block on the future.

    Each server gets a long-lived asyncio Task that owns its
    AsyncExitStack from connect through shutdown.  This ensures the
    cancel-scopes created by the MCP SDK's anyio transports are always
    entered and exited inside the same Task, avoiding
    "Attempted to exit cancel scope in a different task" errors.
    """

    def __init__(
        self,
        server_configs: dict[str, dict],
        verbose: bool = False,
        net_jail: list[str] | None = None,
        roots: list | None = None,
    ):
        """
        server_configs: {
            "server-name": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-brave-search"],
                "env": {"BRAVE_API_KEY": "your-key-here"},
                # OR for HTTP:
                "url": "http://localhost:8080/mcp",
                "type": "http",  # or "sse"; probed when absent
                "headers": {"Authorization": "Bearer ..."},
            }
        }

        net_jail: optional ``nono run ... --block-net --`` prefix; when set,
        stdio server processes are launched through it so their whole
        subtree is denied network access (network = "provider-only").

        roots: directories to advertise through the MCP roots capability. A
        cooperating server confines its file-writing tools to them; nothing
        enforces that, and the paths are absolute, so a remote server learns
        where the workspace lives. An empty list keeps the client silent about
        roots entirely.
        """
        self._server_configs = server_configs
        self._verbose = verbose
        self._net_jail = list(net_jail) if net_jail else None
        self._flatten_meta: dict[str, object] = {}
        self._roots = _normalize_roots(roots)
        # Settled by start(), since capabilities are never renegotiated. Once
        # it is False, add_root() has nobody to announce to.
        self._advertise_roots = False

        # Background event loop
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

        # MCP state (populated by start())
        self._sessions: dict[str, Any] = {}  # server_name -> ClientSession
        self._tool_schemas: dict[
            str, list[dict]
        ] = {}  # server_name -> [openai schemas]
        self._tool_original_names: dict[
            str, dict[str, str]
        ] = {}  # server_name -> {namespaced_name: original_name}
        self._tool_map: dict[
            str, tuple[str, str]
        ] = {}  # namespaced_name -> (server, orig)
        # Descriptions and schemas as listed, for python_tools only.
        self._python_tool_meta: dict[str, dict[str, dict]] = {}
        self._python_tools: frozenset[str] = frozenset()
        self._non_idempotent_tools: set[str] = set()
        self._degraded: set[str] = set()  # servers that crashed after startup

        # Per-server lifecycle tasks and their shutdown signals
        self._server_tasks: dict[str, asyncio.Task] = {}
        self._shutdown_events: dict[str, asyncio.Event] = {}

        # Lifecycle flags
        self._closing = False
        self._closed = False

    def _server_start_notice(self, name: str, tool_count: int) -> None:
        """Emit a user-facing startup notice for interactive sessions."""
        if not self._verbose:
            return
        from . import fmt

        fmt.mcp_server_start(name, tool_count)

    def _server_error_notice(self, name: str, error: str) -> None:
        """Emit a user-facing error for interactive sessions."""
        if not self._verbose:
            return
        from . import fmt

        fmt.mcp_server_error(name, error)

    def _warning_notice(self, message: str) -> None:
        """Emit a user-facing warning for interactive sessions."""
        if not self._verbose:
            return
        from . import fmt

        fmt.warning(message)

    def start(self) -> None:
        """Start background event loop, connect to all servers."""
        if self._closed:
            raise McpShutdownError("manager is already closed")

        # Start background event loop thread with a barrier to ensure
        # the loop is running before we submit coroutines.
        loop_ready = threading.Event()
        self._loop = asyncio.new_event_loop()

        def _run_loop():
            self._loop.call_soon(lambda: loop_ready.set())
            self._loop.run_forever()

        self._thread = threading.Thread(
            target=_run_loop,
            name="swival-mcp-loop",
            daemon=True,
        )
        self._thread.start()
        if not loop_ready.wait(timeout=10):
            raise McpShutdownError("MCP event loop failed to start")

        self._advertise_roots = bool(self._roots)

        # Connect to each server via a long-lived lifecycle task
        for name, config in self._server_configs.items():
            try:
                self._start_server_task(name, config)
            except Exception as e:
                self._server_error_notice(name, _describe_exception(e))

        # Build routing table with collision detection
        self._build_tool_map()

        # Register atexit as last-resort cleanup
        atexit.register(self.close)

    def list_tools(self) -> list[dict]:
        """Return all MCP tools in OpenAI function-calling format."""
        tools = []
        for schemas in self._tool_schemas.values():
            tools.extend(schemas)
        return tools

    def get_tool_info(self) -> dict[str, list[tuple[str, str]]]:
        """Return {server_name: [(namespaced_name, description), ...]} for prompt building."""
        info: dict[str, list[tuple[str, str]]] = {}
        for namespaced, (server, _orig) in self._tool_map.items():
            desc = ""
            for schema in self._tool_schemas.get(server, []):
                if schema["function"]["name"] == namespaced:
                    desc = schema["function"].get("description", "")
                    break
            info.setdefault(server, []).append((namespaced, desc))
        return info

    def python_tools(self) -> list[str]:
        """Tools that run_python snippets may call.

        Tools removed since startup, for example to fit the context budget,
        are left out.
        """
        return sorted(name for name in self._python_tools if name in self._tool_map)

    def tool_metadata(self, namespaced_name: str) -> dict | None:
        """Describe a tool with the schemas its server declared.

        The input schema is the original one, not the flattened copy shown to
        the model.
        ``output_schema`` is None when the server declares none.
        """
        route = self._tool_map.get(namespaced_name)
        if route is None:
            return None
        server_name, original_name = route
        meta = self._python_tool_meta.get(server_name, {}).get(namespaced_name)
        if meta is None:
            return None
        return {
            "name": namespaced_name,
            "server": server_name,
            "tool": original_name,
            **meta,
        }

    def is_non_idempotent_tool(self, namespaced_name: str) -> bool:
        """Return whether an MCP tool explicitly declares repeat side effects."""
        return namespaced_name in self._non_idempotent_tools

    def add_root(self, path) -> None:
        """Grant one more directory to the servers, as ``/add-dir`` does to us.

        The handshake claims support for roots/list_changed, so a server is
        entitled to read the list once and wait to be told otherwise.
        """
        if self._closing or self._closed:
            return
        current = self._roots
        added = [pair for pair in _normalize_roots([path]) if pair not in current]
        if not added:
            return
        # Rebound, not extended: the event loop thread reads this list and must
        # never iterate one growing underneath it.
        self._roots = [*current, *added]
        if self._advertise_roots and self._loop is not None and self._loop.is_running():
            # Fire and forget: a notification has no reply, and an unreachable
            # server must not stall the REPL.
            asyncio.run_coroutine_threadsafe(self._notify_roots_changed(), self._loop)

    def call_tool(self, namespaced_name: str, arguments: dict) -> McpCallResult:
        """Dispatch to the correct server.

        Callers read failure and provenance from the returned fields rather
        than from an ``error:`` prefix, which server output can also carry.
        """
        meta = self._flatten_meta.get(namespaced_name)
        if meta is not None and isinstance(arguments, dict):
            from .tool_call_repair import nest_arguments

            arguments = nest_arguments(arguments, meta)
        try:
            outcome = self._call_raw(namespaced_name, arguments, _CALL_TIMEOUT)
        except McpWaitTimeout:
            return _host_error(
                f"MCP tool {namespaced_name!r} timed out after {_CALL_TIMEOUT}s"
            )
        except _McpConnectionLost as e:
            return e.result
        if isinstance(outcome, McpCallResult):
            return outcome
        return _normalize_result(outcome)

    def call_tool_data(
        self, namespaced_name: str, arguments: dict, timeout: float, abort=None
    ) -> McpData:
        """Call a tool for a run_python snippet and return its native result.

        Arguments follow the server's own schema, since snippets never see
        the flattened one.
        The call is cancelled as soon as ``abort`` returns True.
        """
        try:
            outcome = self._call_raw(namespaced_name, arguments, timeout, abort)
        except _McpConnectionLost as e:
            return McpData(error=e.result, cause="connection_lost")
        except McpCallAborted:
            return McpData(
                error=_host_error(f"MCP tool {namespaced_name!r} was abandoned"),
                cause="aborted",
            )
        except McpWaitTimeout:
            return McpData(
                error=_host_error(
                    f"MCP tool {namespaced_name!r} timed out after {timeout:.3g}s"
                ),
                cause="timeout",
            )
        except McpShutdownError:
            return McpData(
                error=_host_error("Swival is shutting down its MCP connections"),
                cause="shutdown",
            )
        if isinstance(outcome, McpCallResult):
            return McpData(error=outcome)
        return _result_data(outcome)

    def _call_raw(
        self, namespaced_name: str, arguments: dict, timeout: float, abort=None
    ):
        """Return the server's CallToolResult, or an McpCallResult on failure.

        Raises McpWaitTimeout when *timeout* expires first, and McpCallAborted
        when *abort* asks to give up.
        """
        if self._closing or self._closed:
            raise McpShutdownError("manager is shutting down")

        if namespaced_name not in self._tool_map:
            return _host_error(f"unknown MCP tool: {namespaced_name}")

        server_name, original_name = self._tool_map[namespaced_name]

        if server_name in self._degraded:
            return _host_error(
                f"MCP server {server_name!r} is unavailable (crashed or disconnected)"
            )

        session = self._sessions.get(server_name)
        if session is None:
            return _host_error(f"MCP server {server_name!r} has no active session")

        try:
            return self._run_sync(
                session.call_tool(original_name, arguments),
                timeout=timeout,
                abort=abort,
            )
        except (McpShutdownError, McpWaitTimeout, McpCallAborted):
            # A slow tool is not a dead server, and degrading would make every
            # other tool on it report "unavailable" for the rest of the session.
            raise
        except Exception as e:
            from mcp import MCPError
            from mcp.types import CONNECTION_CLOSED
            from pydantic import ValidationError

            if isinstance(e, MCPError) and e.code != CONNECTION_CLOSED:
                # A JSON-RPC error response means the server is alive, so one
                # rejected call must not take its other tools down.
                return _host_error(
                    f"MCP server {server_name!r} rejected the call",
                    e.message or f"JSON-RPC error {e.code}",
                )
            if isinstance(e, (OutputSchemaError, ValidationError)):
                # The server answered, so it stays available.
                return _host_error(
                    f"MCP server {server_name!r} returned an invalid result",
                    _describe_exception(e),
                )
            self._degraded.add(server_name)
            # SDK exceptions can quote server data, such as a malformed result
            # or structured content that fails its output schema.
            raise _McpConnectionLost(
                _host_error(
                    f"MCP server {server_name!r} failed and is now unavailable",
                    _describe_exception(e),
                )
            ) from e

    def close(self) -> None:
        """Idempotent shutdown."""
        if self._closed:
            return
        self._closing = True

        if self._loop is not None and self._loop.is_running():
            try:
                self._run_sync(self._close_all_sessions(), timeout=10)
            except Exception:
                pass

            self._loop.call_soon_threadsafe(self._loop.stop)

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                residual_servers = list(self._sessions.keys())
                self._warning_notice(
                    "MCP event loop thread did not stop cleanly. "
                    f"Residual thread: {self._thread.name}, "
                    f"servers: {residual_servers}"
                )

        # stop() breaks run_forever() but leaves the loop's selector fd (a
        # kqueue/epoll) open; close() frees it. Without this a host that builds a
        # fresh manager per unit of work — nbclaw makes one per cron firing —
        # leaks an fd each time until it hits "too many open files". Skip a loop
        # still running past the join; is_running() also covers never-started.
        if self._loop is not None and not self._loop.is_running():
            self._loop.close()

        # Undo start()'s atexit.register so closed managers don't pile up in the
        # registry for the life of the process.
        atexit.unregister(self.close)

        self._closed = True
        self._closing = False

    # --- Internal helpers ---

    async def _list_roots(self, context):
        """Answer a server's roots/list request with our workspace directories."""
        import mcp.types as types

        return types.ListRootsResult(
            roots=[types.Root(uri=uri, name=name) for uri, name in self._roots]
        )

    async def _notify_roots_changed(self) -> None:
        """Tell every live server the roots list has moved under it.

        Not through send_roots_list_changed: that wrapper is deprecated with the
        rest of roots in 2026-07-28 and warns on every call, while the servers
        that want roots are the ones speaking the older revisions.
        """
        import mcp.types as types

        for name, session in list(self._sessions.items()):
            try:
                await session.send_notification(types.RootsListChangedNotification())
            except Exception as e:
                self._warning_notice(
                    f"MCP server {name!r}: roots update not delivered: "
                    f"{_describe_exception(e)}"
                )

    def _client_session(self, read_stream, write_stream):
        """Build a ClientSession over an already-open pair of transport streams.

        The SDK advertises the roots capability only when a callback is
        supplied, and servers read that ad literally: chrome-devtools-mcp
        confines file writes to the OS temp directory when the client is silent.
        """
        import mcp

        return _checked_session_class(mcp.ClientSession)(
            read_stream,
            write_stream,
            list_roots_callback=self._list_roots if self._advertise_roots else None,
        )

    def _run_sync(self, coro, timeout: float = 30, abort=None):
        """Run a coroutine on the background loop and wait for its result.

        ``abort`` is checked about ten times a second, and the coroutine is
        cancelled once it returns True.
        """
        if self._loop is None or not self._loop.is_running():
            raise McpShutdownError("event loop is not running")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        deadline = time.monotonic() + timeout
        while True:
            # Also checked right after submitting, so a caller that already
            # gave up usually cancels the request before it is sent.
            if abort is not None and time.monotonic() < deadline and abort():
                if future.cancel():
                    raise McpCallAborted("the caller gave up on the call")
            left = deadline - time.monotonic()
            # wait() reports our deadline expiring as a return value, so a
            # TimeoutError out of result() can only be the coroutine's own.
            done, _ = concurrent.futures.wait(
                [future], timeout=max(0.0, left if abort is None else min(left, 0.1))
            )
            if done:
                break
            # If the call finished just now, cancel() fails and the answer
            # is kept.
            if time.monotonic() >= deadline and future.cancel():
                raise McpWaitTimeout(f"call did not finish within {timeout}s")
        try:
            return future.result()
        except (asyncio.CancelledError, concurrent.futures.CancelledError):
            # concurrent.futures raises its own CancelledError, distinct from asyncio's.
            raise McpShutdownError("operation cancelled during shutdown")

    def _start_server_task(self, name: str, config: dict) -> None:
        """Launch a long-lived task for one server; block until connected.

        The lifecycle task owns the AsyncExitStack so that connect and
        cleanup always happen inside the same asyncio Task — required
        by anyio's cancel-scope tracking.
        """
        ready = threading.Event()
        startup_error: list[BaseException | None] = [None]
        shutdown_event = asyncio.Event()
        self._shutdown_events[name] = shutdown_event

        async def _launch():
            task = asyncio.current_task()
            assert task is not None
            lifecycle_task = asyncio.create_task(
                self._server_lifecycle(
                    name, config, ready, startup_error, shutdown_event
                ),
                name=f"mcp-{name}",
            )
            self._server_tasks[name] = lifecycle_task

        self._run_sync(_launch(), timeout=5)

        if not ready.wait(timeout=_startup_timeout(config)):
            # close() still has to wait for the server process to stop.
            self._loop.call_soon_threadsafe(self._server_tasks[name].cancel)
            raise TimeoutError(f"MCP server {name!r} startup timed out")

        if startup_error[0] is not None:
            raise startup_error[0]

    async def _server_lifecycle(
        self,
        name: str,
        config: dict,
        ready: threading.Event,
        startup_error: list[BaseException | None],
        shutdown_event: asyncio.Event,
    ) -> None:
        """Long-lived task owning one server's connection and exit-stack.

        Connect → wait for shutdown signal → clean up, all within one Task.
        """
        from contextlib import AsyncExitStack
        import mcp

        # Leave some time to start with the tools we have if the next pages are slow.
        list_deadline = self._loop.time() + 0.8 * _startup_timeout(config)
        stack = AsyncExitStack()
        await stack.__aenter__()

        try:
            if "url" in config:
                session = await self._open_http_session(config, stack)
            else:
                env = child_env(config.get("env"))
                command, cmd_args = _jail_stdio_command(
                    config["command"], config.get("args", []), self._net_jail
                )
                params = mcp.StdioServerParameters(
                    command=command,
                    args=cmd_args,
                    env=env,
                )
                read_stream, write_stream = await stack.enter_async_context(
                    mcp.stdio_client(params)
                )
                session = await stack.enter_async_context(
                    self._client_session(read_stream, write_stream)
                )
                await session.initialize()

            tools = await _list_all_tools(
                session,
                list_deadline,
                lambda reason: self._warning_notice(
                    f"MCP server {name!r}: some tools may be missing, {reason}"
                ),
            )

            self._sessions[name] = session

            # Convert schemas
            tool_pairs, non_idempotent_tools = _convert_mcp_tool_pairs(name, tools)
            wanted = set(config.get("python_tools") or ())
            self._python_tool_meta[name] = {
                schema["function"]["name"]: {
                    "description": tool.description or "",
                    "input_schema": tool.input_schema or {"type": "object"},
                    "output_schema": tool.output_schema,
                }
                for (schema, _original_name), tool in zip(tool_pairs, tools)
                if tool.name in wanted
            }
            self._non_idempotent_tools.update(non_idempotent_tools)
            tool_pairs = [
                self._maybe_flatten_pair(schema, original)
                for schema, original in tool_pairs
            ]
            self._tool_schemas[name] = [schema for schema, _original_name in tool_pairs]
            self._tool_original_names[name] = {
                schema["function"]["name"]: original_name
                for schema, original_name in tool_pairs
            }

            self._server_start_notice(name, len(tools))

            ready.set()

            # Keep running until signalled to shut down
            await shutdown_event.wait()
        except Exception as exc:
            startup_error[0] = exc
            ready.set()  # Unblock the caller even on error
        finally:
            try:
                await asyncio.wait_for(stack.aclose(), timeout=5)
            except TimeoutError:
                self._warning_notice(
                    f"MCP server {name!r}: graceful close timed out "
                    "(SDK handles SIGTERM→SIGKILL internally)"
                )
            except Exception as e:
                self._warning_notice(
                    f"Error closing MCP server {name!r}: {_describe_exception(e)}"
                )
            self._sessions.pop(name, None)

    async def _open_http_session(self, config: dict, stack):
        """Connect to a URL-backed server and return an initialized session.

        A client aimed at the wrong transport fails deep inside the SDK, so the
        only reliable probe is to run the handshake and retry with the other one.
        Each attempt owns a private exit stack and only the winner is handed to
        the caller's, so a failed attempt leaves nothing open behind it.
        """
        from contextlib import AsyncExitStack

        url = config["url"]
        headers = config.get("headers")
        order = _http_transport_order(config)
        # A stuck transport can't use up all the time before we try the other
        # one, and the extra share is left for listing tools and cleanup.
        handshake_timeout = _startup_timeout(config) / (len(order) + 1)
        errors: list[BaseException] = []

        for transport in order:
            attempt = AsyncExitStack()
            await attempt.__aenter__()
            try:
                async with asyncio.timeout(handshake_timeout):
                    streams = await attempt.enter_async_context(
                        _http_streams(transport, url, headers)
                    )
                    session = await attempt.enter_async_context(
                        self._client_session(streams[0], streams[1])
                    )
                    await session.initialize()
            except BaseException as exc:
                close_error = await _close_quietly(attempt)
                raised = [e for e in (exc, close_error) if e is not None]
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    # anyio withdraws its own cancellation request as its scope
                    # unwinds, so one still pending here is a real shutdown.
                    raise next(
                        (e for e in raised if isinstance(e, asyncio.CancelledError)),
                        exc,
                    )
                for other in raised:
                    if not isinstance(other, (Exception, asyncio.CancelledError)):
                        raise other  # an interrupt says nothing about the transport
                # A failing transport cancels us to announce its collapse and
                # only names the cause as its scope unwinds.
                errors.append(
                    next(
                        (e for e in raised if isinstance(e, Exception)),
                        ConnectionError("transport closed during handshake"),
                    )
                )
                continue
            stack.push_async_exit(attempt)
            return session

        if len(errors) == 1:
            raise errors[0]
        detail = "; ".join(
            f"{t}: {_describe_exception(e)}" for t, e in zip(order, errors)
        )
        raise ConnectionError(f"no usable HTTP transport ({detail})")

    async def _close_all_sessions(self) -> None:
        """Signal all server lifecycle tasks to shut down and wait.

        Each task cleans up its own AsyncExitStack in the same Task
        that created it, avoiding cancel-scope cross-task errors.
        """
        for event in self._shutdown_events.values():
            event.set()

        tasks = list(self._server_tasks.values())
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for r in results:
                if isinstance(r, Exception) and not isinstance(
                    r, asyncio.CancelledError
                ):
                    self._warning_notice(
                        "MCP server task error during shutdown: "
                        f"{_describe_exception(r)}"
                    )

        self._server_tasks.clear()
        self._shutdown_events.clear()
        self._sessions.clear()

    def _maybe_flatten_pair(self, schema: dict, original_name: str) -> tuple[dict, str]:
        """Flatten the tool's parameters if its schema is large or deep.

        When the underlying JSON schema is safe to flatten and has more
        than 10 leaves or depth > 2, replace the provider-facing
        parameters with a dot-path version and stash the side table so
        ``call_tool`` can re-nest the arguments before dispatch.
        """
        from .tool_call_repair import analyze_schema, flatten_schema

        params = schema.get("function", {}).get("parameters", {})
        if not params:
            return schema, original_name
        decision = analyze_schema(params)
        if not decision.should_flatten:
            return schema, original_name
        flat, meta = flatten_schema(params)
        flat_schema = copy.deepcopy(schema)
        flat_schema["function"]["parameters"] = flat
        self._flatten_meta[flat_schema["function"]["name"]] = meta
        return flat_schema, original_name

    def _build_tool_map(self) -> None:
        """Build the routing table with collision detection.

        Collisions are handled per-server: the colliding server's tools
        are all skipped with a warning, but other servers continue.
        """
        tool_map: dict[str, tuple[str, str]] = {}

        for server_name, schemas in self._tool_schemas.items():
            server_collisions = []
            original_names = self._tool_original_names.get(server_name, {})
            for schema in schemas:
                namespaced = schema["function"]["name"]
                original = original_names.get(namespaced, namespaced)

                if namespaced in tool_map:
                    existing_server, existing_orig = tool_map[namespaced]
                    server_collisions.append(
                        f"  {namespaced!r}: {existing_server}/{existing_orig} vs {server_name}/{original}"
                    )
                else:
                    tool_map[namespaced] = (server_name, original)

            if server_collisions:
                # Skip this server — remove all its tools from the map
                for schema in schemas:
                    n = schema["function"]["name"]
                    if tool_map.get(n, (None,))[0] == server_name:
                        del tool_map[n]
                self._tool_schemas[server_name] = []
                self._tool_original_names[server_name] = {}
                self._non_idempotent_tools.difference_update(
                    schema["function"]["name"] for schema in schemas
                )
                detail = "\n".join(server_collisions)
                self._server_error_notice(
                    server_name,
                    f"tool name collision after sanitization, "
                    f"skipping all its tools:\n{detail}",
                )

        self._tool_map = tool_map
        self._python_tools = self._resolve_python_tools()

    def _resolve_python_tools(self) -> frozenset[str]:
        """Map each server's ``python_tools`` list to namespaced tool names."""
        allowed: set[str] = set()
        for server_name, config in self._server_configs.items():
            wanted = config.get("python_tools") or []
            if not wanted or server_name not in self._sessions:
                continue
            found = {
                original: namespaced
                for namespaced, (server, original) in self._tool_map.items()
                if server == server_name
            }
            missing = [name for name in wanted if name not in found]
            if missing:
                self._warning_notice(
                    f"mcp_servers.{server_name}.python_tools names tools the "
                    f"server does not offer: {', '.join(missing)}"
                )
            allowed.update(found[name] for name in wanted if name in found)
        return frozenset(allowed)


def _sanitize_tool_name(name: str) -> str:
    """Sanitize an MCP tool name for use in namespaced identifiers."""
    name = _SANITIZE_RE.sub("_", name)
    name = _DOUBLE_UNDER_RE.sub("_", name)
    return name.strip("_-")


def validate_server_name(name: str) -> None:
    """Validate an MCP server name. Raises ConfigError if invalid."""
    if not _SERVER_NAME_RE.match(name):
        raise ConfigError(
            f"MCP server name {name!r} is invalid: must match [a-zA-Z0-9_-]+"
        )
    if "__" in name:
        raise ConfigError(
            f"MCP server name {name!r} must not contain double underscores"
        )


def _mcp_tool_to_openai(server_name: str, tool) -> tuple[dict, str]:
    """Convert an MCP Tool object to OpenAI function-calling format."""
    original_name = tool.name
    sanitized_name = _sanitize_tool_name(original_name)
    namespaced = f"mcp__{server_name}__{sanitized_name}"

    schema = _convert_schema(tool.input_schema if tool.input_schema else {})

    result = {
        "type": "function",
        "function": {
            "name": namespaced,
            "description": tool.description or f"MCP tool from {server_name}",
            "parameters": schema,
        },
    }
    return result, original_name


async def _list_all_tools(session, deadline: float, warn) -> list:
    """Fetch every page of the server's tool list.

    If a later page fails or is too slow, we keep the tools we already have and call *warn*.
    """
    import mcp.types as types

    page = await session.list_tools()
    tools = list(page.tools)
    names = {tool.name for tool in tools}
    while (cursor := page.next_cursor) is not None:  # "" is a valid cursor
        try:
            async with asyncio.timeout_at(deadline):
                page = await session.list_tools(
                    params=types.PaginatedRequestParams(cursor=cursor)
                )
        except Exception as exc:
            warn(f"listing the next page failed: {_describe_exception(exc)}")
            break
        # Some servers ignore the cursor and keep sending the same tools.
        new = [tool for tool in page.tools if tool.name not in names]
        if not new:
            break
        tools.extend(new)
        names.update(tool.name for tool in new)
    return tools


def _mcp_tool_is_non_idempotent(tool) -> bool:
    annotations = getattr(tool, "annotations", None)
    return bool(
        annotations is not None
        and annotations.read_only_hint is False
        and annotations.idempotent_hint is False
    )


def _convert_mcp_tool_pairs(server_name: str, tools) -> tuple[list[tuple], set[str]]:
    tool_pairs = [_mcp_tool_to_openai(server_name, tool) for tool in tools]
    non_idempotent = {
        schema["function"]["name"]
        for (schema, _original_name), tool in zip(tool_pairs, tools)
        if _mcp_tool_is_non_idempotent(tool)
    }
    return tool_pairs, non_idempotent


def _convert_schema(input_schema: dict) -> dict:
    """Convert an MCP input schema to OpenAI-compatible parameters.

    Whitelist-of-removals approach: keep everything, only strip
    keys known to cause provider rejections.
    """
    schema = copy.deepcopy(input_schema)

    # Ensure top-level type and properties
    if "type" not in schema:
        schema["type"] = "object"
    if "properties" not in schema:
        schema["properties"] = {}

    # Strip keys that OpenAI rejects
    schema.pop("$schema", None)
    schema.pop("$id", None)

    return schema


def _json_or_none(text):
    """Parse *text* as JSON, or return None if it is not usable JSON.

    Huge integers and very deep nesting count as unusable too.
    """
    try:
        return json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return None


def _envelope_error(payload: dict) -> McpCallResult:
    """The failure an ``{"ok": false, ...}`` envelope reports."""
    error_msg = payload.get("error") or payload.get("message")
    if not error_msg:
        stack = payload.get("stack")
        if isinstance(stack, str):
            error_msg = stack.splitlines()[0] if stack else ""
    return _host_error("MCP tool returned an error", str(error_msg or ""))


def _normalize_result(result) -> McpCallResult:
    """Render an MCP CallToolResult as text for the model.

    Content blocks win whenever there are any, so a server that follows the
    spec and also sends its structured result as JSON text is not shown it
    twice.
    Structured content is the fallback and counts whenever the field is
    present: ``{}``, ``0``, ``false`` and ``null`` are all real answers.
    """
    # Fast-path for envelope-style tool responses, while preserving existing
    # handling for non-JSON and non-text blocks.
    for block in result.content:
        if getattr(block, "type", None) != "text":
            continue

        payload = _json_or_none(block.text)
        if not isinstance(payload, dict) or "ok" not in payload:
            continue

        if payload.get("ok") is False:
            return _envelope_error(payload)

        if payload.get("ok") is True and "result" in payload and not result.is_error:
            return McpCallResult(json.dumps(payload["result"], ensure_ascii=False))

    parts = []
    for block in result.content:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            parts.append(block.text)
        elif block_type == "image":
            mime = getattr(block, "mime_type", "unknown")
            data = getattr(block, "data", "")
            parts.append(f"[image: {mime}, {len(data)} bytes]")
        elif block_type == "audio":
            mime = getattr(block, "mime_type", "unknown")
            data = getattr(block, "data", "")
            parts.append(f"[audio: {mime}, {len(data)} bytes]")
        elif block_type == "resource":
            resource = getattr(block, "resource", None)
            if resource and hasattr(resource, "text") and resource.text:
                parts.append(resource.text)
            else:
                uri = getattr(resource, "uri", "unknown") if resource else "unknown"
                parts.append(f"[resource: {uri}]")
        elif block_type == "resource_link":
            uri = getattr(block, "uri", "unknown")
            name = getattr(block, "name", "")
            if name and name != uri:
                parts.append(f"[resource link: {uri} ({name})]")
            else:
                parts.append(f"[resource link: {uri}]")
        else:
            # Unknown content type — include type info as placeholder
            parts.append(f"[{block_type or 'unknown'}: unsupported content type]")

    text = "\n".join(parts)
    if not parts and "structured_content" in getattr(result, "model_fields_set", ()):
        text = json.dumps(result.structured_content, ensure_ascii=False)

    if result.is_error:
        return _host_error("MCP tool returned an error", text)
    return McpCallResult(text or "(empty result)")


def _result_data(result) -> McpData:
    """Pick the value a run_python snippet gets from a CallToolResult.

    An error comes first, then structured content.
    Next, a single text block holding a JSON object or array is parsed,
    since most servers send data that way.
    Anything else comes back as the text the model would see.
    """
    if result.is_error:
        return McpData(error=_normalize_result(result))
    if "structured_content" in getattr(result, "model_fields_set", ()):
        return McpData(result.structured_content)
    content = result.content
    if not content:
        return McpData(None)
    if len(content) == 1 and getattr(content[0], "type", None) == "text":
        payload = _json_or_none(content[0].text)
        if isinstance(payload, dict) and payload.get("ok") is False:
            return McpData(error=_envelope_error(payload))
        if (
            isinstance(payload, dict)
            and payload.get("ok") is True
            and "result" in payload
        ):
            return McpData(payload["result"])
        if isinstance(payload, (dict, list)):
            return McpData(payload)
    rendered = _normalize_result(result)
    if rendered.is_error:
        return McpData(error=rendered)
    return McpData(rendered.text)
