"""A2A (Agent-to-Agent) client integration for swival.

Manages connections to remote A2A agents and exposes their skills
as tools in OpenAI function-calling format, following the same
pattern as McpManager.
"""

import asyncio
import atexit
import concurrent.futures
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from .a2a_types import (
    A2A_VERSION,
    AGENT_CARD_PATH,
    METHOD_GET_TASK,
    METHOD_SEND_MESSAGE,
    STATE_AUTH_REQUIRED,
    STATE_COMPLETED,
    STATE_INPUT_REQUIRED,
    TERMINAL_STATES,
    VERSION_HEADER,
    AgentCard,
    AgentSkill,
    JsonRpcError,
    Message,
    SendMessageConfiguration,
    Task,
    extract_task_text,
    extract_text_from_parts,
    jsonrpc_request,
    parse_jsonrpc_response,
    sanitize_skill_id,
    state_label,
)
from .report import ConfigError

# Polling defaults for non-compliant servers
_POLL_INITIAL_DELAY = 0.5
_POLL_MAX_DELAY = 5.0
_POLL_BACKOFF_FACTOR = 1.5
_POLL_REQUEST_TIMEOUT = 30.0
_DEFAULT_TIMEOUT = 300


class A2aShutdownError(Exception):
    """Raised when call_tool() is invoked during or after shutdown."""


class A2aManager:
    """Manages connections to remote A2A agents.

    Runs an asyncio event loop in a background daemon thread.
    All public methods are synchronous -- they submit coroutines via
    run_coroutine_threadsafe() and block on the future.
    """

    def __init__(self, server_configs: dict[str, dict], verbose: bool = False):
        """
        server_configs: {
            "agent-name": {
                "url": "https://agent.example.com",
                "card_url": "https://...",  # optional override
                "auth_type": "bearer",      # optional
                "auth_token": "sk-...",     # optional
                "timeout": 120,             # optional
            }
        }
        """
        self._server_configs = server_configs
        self._verbose = verbose

        # Background event loop
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

        # A2A state (populated by start())
        self._agent_cards: dict[str, AgentCard] = {}
        self._tool_schemas: dict[str, list[dict]] = {}
        self._tool_map: dict[
            str, tuple[str, str]
        ] = {}  # namespaced -> (agent, skill_id)
        self._degraded: set[str] = set()

        # Lifecycle
        self._closing = False
        self._closed = False

    def _server_start_notice(self, name: str, tool_count: int) -> None:
        """Emit a user-facing startup notice for interactive sessions."""
        if not self._verbose:
            return
        from . import fmt

        fmt.a2a_server_start(name, tool_count)

    def _server_error_notice(self, name: str, error: str) -> None:
        """Emit a user-facing error for interactive sessions."""
        if not self._verbose:
            return
        from . import fmt

        fmt.a2a_server_error(name, error)

    def start(self) -> None:
        """Start background event loop, fetch Agent Cards from all configured agents."""
        if self._closed:
            raise A2aShutdownError("manager is already closed")

        loop_ready = threading.Event()
        self._loop = asyncio.new_event_loop()

        def _run_loop():
            self._loop.call_soon(lambda: loop_ready.set())
            self._loop.run_forever()

        self._thread = threading.Thread(
            target=_run_loop,
            name="swival-a2a-loop",
            daemon=True,
        )
        self._thread.start()
        if not loop_ready.wait(timeout=10):
            raise A2aShutdownError("A2A event loop failed to start")

        for name, config in self._server_configs.items():
            try:
                self._fetch_agent_card(name, config)
            except Exception as e:
                self._server_error_notice(name, str(e))

        self._build_tool_map()
        atexit.register(self.close)

    def list_tools(self) -> list[dict]:
        """Return all A2A tools in OpenAI function-calling format."""
        tools = []
        for schemas in self._tool_schemas.values():
            tools.extend(schemas)
        return tools

    def get_tool_info(self) -> dict[str, list[tuple[str, str]]]:
        """Return {agent_name: [(namespaced_name, description), ...]} for prompt building."""
        info: dict[str, list[tuple[str, str]]] = {}
        for namespaced, (agent, _skill) in self._tool_map.items():
            desc = ""
            for schema in self._tool_schemas.get(agent, []):
                if schema["function"]["name"] == namespaced:
                    desc = schema["function"].get("description", "")
                    break
            info.setdefault(agent, []).append((namespaced, desc))
        return info

    def call_tool(self, namespaced_name: str, arguments: dict) -> tuple[str, bool]:
        """Dispatch to the correct agent and return (result_text, is_error)."""
        import httpx2

        if self._closing or self._closed:
            raise A2aShutdownError("manager is shutting down")

        if namespaced_name not in self._tool_map:
            return (f"error: unknown A2A tool: {namespaced_name}", True)

        agent_name, skill_id = self._tool_map[namespaced_name]

        if agent_name in self._degraded:
            return (
                f"error: A2A agent {agent_name!r} is unavailable (connection failed)",
                True,
            )

        config = self._server_configs.get(agent_name, {})
        timeout = config.get("timeout", _DEFAULT_TIMEOUT)

        try:
            return self._run_sync(
                self._send_message(agent_name, arguments, config),
                timeout=timeout,
            )
        except A2aShutdownError:
            raise
        except TimeoutError:
            return (
                f"error: A2A agent {agent_name!r} timed out after {timeout}s",
                True,
            )
        except httpx2.TimeoutException as e:
            # httpx2 timeouts are not builtin TimeoutErrors, so without this
            # they hit the degrade branch and one slow reply disables the
            # agent for good.
            return (
                f"error: A2A agent {agent_name!r} timed out ({type(e).__name__})",
                True,
            )
        except JsonRpcError as e:
            # The agent works, it just didn't like this request.
            return (
                f"error: A2A agent {agent_name!r} rejected the request: {e}",
                True,
            )
        except Exception as e:
            if isinstance(e, httpx2.HTTPStatusError) and e.response.status_code == 429:
                return (
                    f"error: A2A agent {agent_name!r} is receiving too many requests "
                    "(HTTP 429). Wait a bit, then try again.",
                    True,
                )
            self._degraded.add(agent_name)
            return (f"error: A2A agent {agent_name!r} failed: {e}", True)

    def close(self) -> None:
        """Idempotent shutdown."""
        if self._closed:
            return
        self._closing = True

        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)

        # Free the loop's selector fd (kqueue/epoll); stop() leaves it open.
        # Mirrors McpManager.close() — the two are torn down together, so a host
        # that leaks one leaks both. Skip a loop still running past the join.
        if self._loop is not None and not self._loop.is_running():
            self._loop.close()

        # Undo start()'s atexit.register so closed managers don't pile up.
        atexit.unregister(self.close)

        self._closed = True
        self._closing = False

    # --- Internal helpers ---

    def _run_sync(self, coro, timeout: float = 30):
        """Submit a coroutine to the background loop and wait.

        McpManager's twin distinguishes our deadline expiring from a
        TimeoutError the coroutine raised, because those need opposite
        treatment there. Here nothing below raises a builtin TimeoutError
        (httpx2's timeouts derive from HTTPError), and both would be reported
        the same way anyway, so a bare re-raise is enough.
        """
        if self._loop is None or not self._loop.is_running():
            raise A2aShutdownError("event loop is not running")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout)
        except (asyncio.CancelledError, concurrent.futures.CancelledError):
            # concurrent.futures raises its own CancelledError, distinct from asyncio's.
            raise A2aShutdownError("operation cancelled during shutdown")
        except TimeoutError:
            future.cancel()
            raise

    def _fetch_agent_card(self, name: str, config: dict) -> None:
        """Fetch and parse an agent's Agent Card."""
        import httpx2

        base_url = config["url"].rstrip("/")
        card_url = config.get("card_url") or (base_url + AGENT_CARD_PATH)
        headers = self._headers(config)

        try:
            with httpx2.Client(timeout=15, headers=headers) as client:
                resp = client.get(card_url)
                resp.raise_for_status()
                data = resp.json()
        except Exception as e:
            raise ConfigError(f"Failed to fetch Agent Card from {card_url}: {e}")

        card = AgentCard.from_wire(data)
        if not card.url:
            raise ConfigError(
                f"The Agent Card at {card_url} doesn't offer A2A {A2A_VERSION} over "
                "JSON-RPC, the only interface Swival can use."
            )
        if (
            card.url.startswith("http://")
            and base_url.startswith("https://")
            and urlsplit(card.url).netloc == urlsplit(base_url).netloc
        ):
            # A server behind an HTTPS proxy may not know about it, but we must not send our token in plain text.
            card.url = card.url.replace("http://", "https://", 1)
        self._agent_cards[name] = card

        # Build tool schemas from skills
        schemas = []
        if card.skills:
            for skill in card.skills:
                schema = _skill_to_tool(name, skill)
                schemas.append(schema)
        else:
            # No skills declared: expose a single generic "ask" tool
            generic = AgentSkill(
                id="ask",
                name="ask",
                description=card.description or f"Send a message to {card.name}",
            )
            schemas.append(_skill_to_tool(name, generic))

        self._tool_schemas[name] = schemas

        self._server_start_notice(name, len(schemas))

    async def _send_message(
        self, agent_name: str, arguments: dict, config: dict
    ) -> tuple[str, bool]:
        """Send a message to a remote A2A agent and return (text, is_error)."""
        import httpx2

        card = self._agent_cards.get(agent_name)
        if card is None:
            return (f"error: no Agent Card for {agent_name!r}", True)

        message_text = arguments.get("message", "")
        context_id = arguments.get("context_id")
        task_id = arguments.get("task_id")

        # Build A2A Message
        msg = Message(
            parts=[{"text": message_text}],
            context_id=context_id,
            task_id=task_id,
        )

        send_config = SendMessageConfiguration()

        params: dict[str, Any] = {
            "message": msg.to_wire(),
            "configuration": send_config.to_wire(),
        }

        request = _request(card, METHOD_SEND_MESSAGE, params)
        headers = self._headers(config)
        timeout = config.get("timeout", _DEFAULT_TIMEOUT)

        async with httpx2.AsyncClient(timeout=timeout, headers=headers) as client:
            resp = await client.post(card.url, json=request)
            data = _json_reply(resp)

        result = parse_jsonrpc_response(data)

        if "message" in result:
            return self._format_message_result(result["message"], context_id)
        if "task" not in result:
            raise ValueError(
                "its reply has neither a task nor a message, so it isn't valid "
                f"A2A {A2A_VERSION}"
            )

        task = Task.from_wire(result["task"])

        # If the task is terminal or interrupted, return immediately
        if task.is_terminal or task.is_interrupted:
            return self._format_task_result(task)

        # If the task has no ID, we can't poll. Terminal/interrupted
        # tasks were already handled above, so a non-terminal task
        # without an ID is a protocol error.
        if not task.id:
            text = extract_task_text(task)
            return (
                f"error: A2A agent {agent_name!r} returned a non-terminal "
                f"task without an ID (state={state_label(task.state)!r}): {text}",
                True,
            )

        # Fallback: server didn't block -- poll with GetTask
        return await self._poll_task(agent_name, task.id, config, timeout)

    async def _poll_task(
        self,
        agent_name: str,
        task_id: str,
        config: dict,
        timeout: float,
    ) -> tuple[str, bool]:
        """Poll GetTask until the task reaches a terminal or interrupted state."""
        import httpx2

        card = self._agent_cards[agent_name]
        headers = self._headers(config)

        delay = _POLL_INITIAL_DELAY
        deadline = time.monotonic() + timeout

        async with httpx2.AsyncClient(
            timeout=_POLL_REQUEST_TIMEOUT, headers=headers
        ) as client:
            while time.monotonic() < deadline:
                await asyncio.sleep(delay)

                request = _request(
                    card, METHOD_GET_TASK, {"id": task_id, "historyLength": 0}
                )
                resp = await client.post(card.url, json=request)
                data = _json_reply(resp)

                result = parse_jsonrpc_response(data)
                task = Task.from_wire(result)

                if task.is_terminal or task.is_interrupted:
                    return self._format_task_result(task)

                delay = min(delay * _POLL_BACKOFF_FACTOR, _POLL_MAX_DELAY)

        return (f"error: A2A agent {agent_name!r} timed out after {timeout}s", True)

    @staticmethod
    def _format_message_result(
        msg_data: dict, context_id: str | None
    ) -> tuple[str, bool]:
        """Format a direct Message response as (text, is_error)."""
        msg = Message.from_wire(msg_data)
        text = extract_text_from_parts(msg.parts)
        if not text:
            text = "(empty response)"
        msg_ctx = msg.context_id or context_id
        if msg_ctx:
            return (f"[contextId={msg_ctx}]\n{text}", False)
        return (text, False)

    def _format_task_result(self, task: Task) -> tuple[str, bool]:
        """Format a completed/interrupted task as (text, is_error)."""
        text = extract_task_text(task)
        state = task.state

        if state in TERMINAL_STATES - {STATE_COMPLETED}:
            return (f"error: [{state_label(state)}] {text}", True)

        if state == STATE_INPUT_REQUIRED:
            if not task.id or not isinstance(task.id, str):
                raise ValueError("it asks for input but didn't give a task ID")
            header = f"[input-required] contextId={task.context_id} taskId={task.id}"
            return (f"{header}\n{text}", False)

        if state == STATE_AUTH_REQUIRED:
            return (f"error: [auth-required] {text}", True)

        # Completed tasks are the only successful terminal outcome.
        if task.context_id:
            return (f"[contextId={task.context_id}]\n{text}", False)
        return (text, False)

    @staticmethod
    def _headers(config: dict) -> dict[str, str]:
        """Build the headers that every request needs."""
        headers = {VERSION_HEADER: A2A_VERSION}
        auth_type = config.get("auth_type", "").lower()
        auth_token = config.get("auth_token", "")
        if auth_type == "bearer" and auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        elif auth_type == "api_key" and auth_token:
            headers["X-API-Key"] = auth_token
        return headers

    def _build_tool_map(self) -> None:
        """Build routing table with collision detection.

        Collisions are handled per-agent: the colliding agent's tools
        are all skipped with a warning, matching MCP's behavior.
        """
        tool_map: dict[str, tuple[str, str]] = {}

        for agent_name, schemas in self._tool_schemas.items():
            agent_collisions = []
            for schema in schemas:
                namespaced = schema["function"]["name"]
                # The skill id follows the last "__"; sanitize_skill_id never
                # emits a double underscore.
                skill_id = namespaced.rsplit("__", 1)[-1]

                if namespaced in tool_map:
                    existing_agent, existing_skill = tool_map[namespaced]
                    agent_collisions.append(
                        f"  {namespaced!r}: {existing_agent}/{existing_skill} "
                        f"vs {agent_name}/{skill_id}"
                    )
                else:
                    tool_map[namespaced] = (agent_name, skill_id)

            if agent_collisions:
                # Remove all this agent's tools from the map
                for schema in schemas:
                    n = schema["function"]["name"]
                    if tool_map.get(n, (None,))[0] == agent_name:
                        del tool_map[n]
                self._tool_schemas[agent_name] = []
                detail = "\n".join(agent_collisions)
                self._server_error_notice(
                    agent_name,
                    f"tool name collision after sanitization, "
                    f"skipping all its tools:\n{detail}",
                )

        self._tool_map = tool_map


def _json_reply(resp) -> dict:
    """Return the JSON body of a reply.

    Some agents send their JSON-RPC errors with an HTTP error status.
    """
    import httpx2

    try:
        resp.raise_for_status()
    except httpx2.HTTPStatusError:
        try:
            known = isinstance(resp.json()["error"]["code"], int)
        except (ValueError, KeyError, TypeError):
            known = False
        if not known or resp.status_code == 429:
            raise
    return resp.json()


def _request(card: AgentCard, method: str, params: dict) -> dict:
    if card.tenant:
        params = {"tenant": card.tenant, **params}
    return jsonrpc_request(method, params)


def _skill_to_tool(agent_name: str, skill: AgentSkill) -> dict:
    """Convert an A2A skill to an OpenAI function-calling tool schema."""
    skill_id = sanitize_skill_id(skill.id or skill.name or "ask")
    namespaced = f"a2a__{agent_name}__{skill_id}"

    description = f"Skill '{skill.name or skill.id}' on remote agent '{agent_name}'"
    if skill.description:
        description += f": {skill.description}"
    if skill.examples:
        examples_text = "; ".join(skill.examples[:3])
        description += f"\nExamples: {examples_text}"

    return {
        "type": "function",
        "function": {
            "name": namespaced,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "The message to send to the remote agent",
                    },
                    "context_id": {
                        "type": "string",
                        "description": (
                            "Optional. Pass a previous contextId to continue "
                            "a conversation"
                        ),
                    },
                    "task_id": {
                        "type": "string",
                        "description": (
                            "Optional. Pass a previous taskId to resume an "
                            "input-required task"
                        ),
                    },
                },
                "required": ["message"],
            },
        },
    }
