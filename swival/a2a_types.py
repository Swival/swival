"""A2A (Agent-to-Agent) protocol types and wire constants.

Centralizes all JSON-RPC method names, REST paths, and lightweight
dataclasses for the A2A v1.0 protocol. If the spec changes method
naming or adds HTTP/REST binding support, only this file changes.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

# --- JSON-RPC method names (v1.0 spec, unnamespaced) ---

METHOD_SEND_MESSAGE = "SendMessage"
METHOD_SEND_STREAMING_MESSAGE = "SendStreamingMessage"
METHOD_GET_TASK = "GetTask"
METHOD_LIST_TASKS = "ListTasks"
METHOD_CANCEL_TASK = "CancelTask"
METHOD_SUBSCRIBE_TO_TASK = "SubscribeToTask"
METHOD_CREATE_PUSH_CONFIG = "CreateTaskPushNotificationConfig"
METHOD_GET_PUSH_CONFIG = "GetTaskPushNotificationConfig"
METHOD_LIST_PUSH_CONFIGS = "ListTaskPushNotificationConfigs"
METHOD_DELETE_PUSH_CONFIG = "DeleteTaskPushNotificationConfig"
METHOD_GET_EXTENDED_CARD = "GetExtendedAgentCard"

# --- HTTP/REST paths (v1.0 proto definition) ---

REST_SEND_MESSAGE = "/message:send"
REST_SEND_STREAMING = "/message:stream"
REST_GET_TASK = "/tasks/{id=*}"
REST_LIST_TASKS = "/tasks"
REST_CANCEL_TASK = "/tasks/{id=*}:cancel"
REST_SUBSCRIBE = "/tasks/{id=*}:subscribe"
REST_EXTENDED_CARD = "/extendedAgentCard"

# --- Discovery ---

AGENT_CARD_PATH = "/.well-known/agent-card.json"

# --- Protocol version ---

A2A_VERSION = "1.0"
VERSION_HEADER = "A2A-Version"

# --- Task state constants ---

STATE_SUBMITTED = "TASK_STATE_SUBMITTED"
STATE_WORKING = "TASK_STATE_WORKING"
STATE_COMPLETED = "TASK_STATE_COMPLETED"
STATE_FAILED = "TASK_STATE_FAILED"
STATE_CANCELED = "TASK_STATE_CANCELED"
STATE_REJECTED = "TASK_STATE_REJECTED"
STATE_INPUT_REQUIRED = "TASK_STATE_INPUT_REQUIRED"
STATE_AUTH_REQUIRED = "TASK_STATE_AUTH_REQUIRED"

TERMINAL_STATES = frozenset(
    {STATE_COMPLETED, STATE_FAILED, STATE_CANCELED, STATE_REJECTED}
)
INTERRUPTED_STATES = frozenset({STATE_INPUT_REQUIRED, STATE_AUTH_REQUIRED})
TASK_STATES = TERMINAL_STATES | INTERRUPTED_STATES | {STATE_SUBMITTED, STATE_WORKING}


def state_label(state: str) -> str:
    """Turn "TASK_STATE_INPUT_REQUIRED" into "input-required"."""
    return state.removeprefix("TASK_STATE_").lower().replace("_", "-")


ROLE_USER = "ROLE_USER"
ROLE_AGENT = "ROLE_AGENT"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
TASK_NOT_FOUND = -32001
TASK_NOT_CANCELABLE = -32002
PUSH_NOTIFICATION_NOT_SUPPORTED = -32003
UNSUPPORTED_OPERATION = -32004
CONTENT_TYPE_NOT_SUPPORTED = -32005
VERSION_NOT_SUPPORTED = -32009

# --- Server name validation (same rules as MCP) ---

_SERVER_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_-]")
_DOUBLE_UNDER_RE = re.compile(r"__+")

# Matches A2A metadata header lines: [contextId=...] or [input-required]
A2A_META_PREFIX = re.compile(r"^\[(?:contextId=|input-required\])")


def validate_server_name(name: str) -> None:
    """Validate an A2A server name. Raises ValueError if invalid."""
    from .report import ConfigError

    if not _SERVER_NAME_RE.match(name):
        raise ConfigError(
            f"A2A server name {name!r} is invalid: must match [a-zA-Z0-9_-]+"
        )
    if "__" in name:
        raise ConfigError(
            f"A2A server name {name!r} must not contain double underscores"
        )


def sanitize_skill_id(name: str) -> str:
    """Sanitize a skill ID for use in namespaced tool names."""
    name = _SANITIZE_RE.sub("_", name)
    name = _DOUBLE_UNDER_RE.sub("_", name)
    return name.strip("_-") or "ask"


# --- camelCase serialization ---


def _to_camel(snake: str) -> str:
    """Convert snake_case to camelCase."""
    parts = snake.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def _convert_wire_keys(obj: dict, key_fn) -> dict:
    """Recursively convert dict keys while preserving existing list handling."""
    result = {}
    for k, v in obj.items():
        converted_key = key_fn(k)
        if isinstance(v, dict):
            result[converted_key] = _convert_wire_keys(v, key_fn)
        elif isinstance(v, list):
            result[converted_key] = [
                _convert_wire_keys(i, key_fn) if isinstance(i, dict) else i for i in v
            ]
        else:
            result[converted_key] = v
    return result


def to_wire(obj: dict) -> dict:
    """Recursively convert dict keys from snake_case to camelCase."""
    return _convert_wire_keys(obj, _to_camel)


def from_wire(obj: dict) -> dict:
    """Recursively convert dict keys from camelCase to snake_case."""
    return _convert_wire_keys(obj, _to_snake)


_CAMEL_RE = re.compile(r"(?<=[a-z0-9])([A-Z])")


def _to_snake(camel: str) -> str:
    """Convert camelCase to snake_case."""
    return _CAMEL_RE.sub(r"_\1", camel).lower()


# --- Dataclasses ---


@dataclass
class Message:
    """A2A Message object."""

    role: str = ROLE_USER
    parts: list[dict] = field(default_factory=list)
    context_id: str | None = None
    task_id: str | None = None
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_wire(self) -> dict:
        d: dict[str, Any] = {
            "messageId": self.message_id,
            "role": self.role,
            "parts": self.parts,
        }
        if self.context_id is not None:
            d["contextId"] = self.context_id
        if self.task_id is not None:
            d["taskId"] = self.task_id
        return d

    @classmethod
    def from_wire(cls, data: dict) -> Message:
        return cls(
            role=data.get("role", ROLE_AGENT),
            parts=data.get("parts", []),
            context_id=data.get("contextId"),
            task_id=data.get("taskId"),
            message_id=data.get("messageId", ""),
        )


@dataclass
class SendMessageConfiguration:
    """Configuration for SendMessage request."""

    accepted_output_modes: list[str] = field(
        default_factory=lambda: ["text/plain", "application/json"]
    )
    return_immediately: bool = False
    history_length: int = 0

    def to_wire(self) -> dict:
        return {
            "acceptedOutputModes": self.accepted_output_modes,
            "historyLength": self.history_length,
            "returnImmediately": self.return_immediately,
        }


@dataclass
class TaskStatus:
    """A2A task status."""

    state: str = STATE_WORKING
    message: Message | None = None

    @classmethod
    def from_wire(cls, data: dict) -> TaskStatus:
        message = data.get("message")
        state = data.get("state")
        if not isinstance(state, str) or state not in TASK_STATES:
            raise ValueError(f"its task has an unknown state: {state!r}")
        return cls(
            state=state,
            message=Message.from_wire(message) if message else None,
        )


@dataclass
class Artifact:
    """A2A artifact (output from a completed task)."""

    parts: list[dict] = field(default_factory=list)
    name: str | None = None
    description: str | None = None

    @classmethod
    def from_wire(cls, data: dict) -> Artifact:
        return cls(
            parts=data.get("parts", []),
            name=data.get("name"),
            description=data.get("description"),
        )


@dataclass
class Task:
    """A2A Task object (response from SendMessage/GetTask)."""

    id: str = ""
    context_id: str = ""
    status: TaskStatus = field(default_factory=TaskStatus)
    artifacts: list[Artifact] = field(default_factory=list)

    @classmethod
    def from_wire(cls, data: dict) -> Task:
        artifacts = [Artifact.from_wire(a) for a in data.get("artifacts", [])]
        return cls(
            id=data.get("id", ""),
            context_id=data.get("contextId", ""),
            status=TaskStatus.from_wire(data.get("status", {})),
            artifacts=artifacts,
        )

    @property
    def state(self) -> str:
        return self.status.state

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    @property
    def is_interrupted(self) -> bool:
        return self.state in INTERRUPTED_STATES


@dataclass
class AgentSkill:
    """A skill advertised in an Agent Card."""

    id: str = ""
    name: str = ""
    description: str = ""
    input_modes: list[str] = field(default_factory=lambda: ["text/plain"])
    output_modes: list[str] = field(default_factory=lambda: ["text/plain"])
    examples: list[str] = field(default_factory=list)

    @classmethod
    def from_wire(cls, data: dict) -> AgentSkill:
        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            description=data.get("description", ""),
            input_modes=data.get("inputModes", ["text/plain"]),
            output_modes=data.get("outputModes", ["text/plain"]),
            examples=data.get("examples", []),
        )


@dataclass
class AgentCard:
    """A2A Agent Card (discovery metadata)."""

    name: str = ""
    description: str = ""
    version: str = "0.1.0"
    url: str = ""  # empty if the agent has no interface we can use
    tenant: str | None = None
    skills: list[AgentSkill] = field(default_factory=list)
    capabilities: dict = field(default_factory=dict)
    default_input_modes: list[str] = field(default_factory=lambda: ["text/plain"])
    default_output_modes: list[str] = field(default_factory=lambda: ["text/plain"])

    @classmethod
    def from_wire(cls, data: dict) -> AgentCard:
        skills = [AgentSkill.from_wire(s) for s in data.get("skills", [])]
        usable = [
            i
            for i in data.get("supportedInterfaces", [])
            if i.get("protocolBinding") == "JSONRPC"
            and str(i.get("protocolVersion", "")).split(".")[0] == "1"
        ]
        # An agent may refuse our 1.0 requests on an interface made for 1.1.
        exact = (i for i in usable if i["protocolVersion"] == A2A_VERSION)
        interface = next(exact, usable[0] if usable else {})
        return cls(
            name=data.get("name", ""),
            description=data.get("description", ""),
            version=data.get("version", "0.1.0"),
            url=interface.get("url", ""),
            tenant=interface.get("tenant") or None,
            skills=skills,
            capabilities=data.get("capabilities", {}),
            default_input_modes=data.get("defaultInputModes", ["text/plain"]),
            default_output_modes=data.get("defaultOutputModes", ["text/plain"]),
        )


# --- JSON-RPC helpers ---


def jsonrpc_request(method: str, params: dict, req_id: int = 1) -> dict:
    """Build a JSON-RPC 2.0 request envelope."""
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": method,
        "params": params,
    }


class JsonRpcError(ValueError):
    """The peer answered a request with a JSON-RPC error."""


def parse_jsonrpc_response(data: dict) -> dict:
    """Extract the result from a JSON-RPC 2.0 response.

    Raises JsonRpcError on JSON-RPC error responses.
    """
    if "error" in data:
        err = data["error"]
        code = err.get("code", -1)
        message = err.get("message", "Unknown error")
        raise JsonRpcError(f"JSON-RPC error {code}: {message}")
    return data.get("result", {})


def extract_text_from_parts(parts: list[dict]) -> str:
    """Return the text of A2A parts, with data as JSON and files as a link or a name."""
    texts = []
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError("a part of its message isn't an object")
        if "text" in part:
            texts.append(part["text"])
        elif "data" in part:
            texts.append(json.dumps(part["data"], ensure_ascii=False))
        elif "url" in part:
            texts.append(f"[file: {part['url']}]")
        elif "raw" in part:
            name = part.get("filename") or part.get("mediaType") or "unnamed"
            texts.append(f"[file not shown: {name}]")
    return "\n".join(texts)


def extract_task_text(task: Task) -> str:
    """Extract all text from a task's artifacts and status message."""
    texts = []
    for artifact in task.artifacts:
        text = extract_text_from_parts(artifact.parts)
        if text:
            texts.append(text)
    if task.status.message:
        text = extract_text_from_parts(task.status.message.parts)
        # Some agents send their answer in both places.
        if text and text not in texts:
            texts.append(text)
    return "\n".join(texts) if texts else "(empty response)"


# --- Agent loop event callback types ---

# Event kinds emitted by run_agent_loop() via event_callback
EVENT_TEXT_CHUNK = "text_chunk"
EVENT_TOOL_START = "tool_start"
EVENT_TOOL_FINISH = "tool_finish"
EVENT_TOOL_ERROR = "tool_error"
EVENT_STATUS_UPDATE = "status_update"


@dataclass
class AgentEvent:
    """Event emitted by the agent loop for streaming consumers."""

    kind: str
    data: dict = field(default_factory=dict)
