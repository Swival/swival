"""Constants and wire helpers for ACP, the Agent Client Protocol.

ACP is JSON-RPC 2.0 over stdio, one JSON object per line, with no Content-Length header.
The server side lives in acp_server.py and the client side in acp_client.py.
Spec: https://agentclientprotocol.com
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


PROTOCOL_VERSION = 1

# Longest message line either side will read.
LINE_LIMIT = 16 * 1024 * 1024


METHOD_INITIALIZE = "initialize"
METHOD_AUTHENTICATE = "authenticate"
METHOD_SESSION_NEW = "session/new"
METHOD_SESSION_LOAD = "session/load"
METHOD_SESSION_CLOSE = "session/close"
METHOD_SESSION_PROMPT = "session/prompt"
METHOD_SESSION_CANCEL = "session/cancel"
METHOD_SESSION_UPDATE = "session/update"
METHOD_SESSION_SET_MODEL = "session/set_model"
METHOD_SESSION_SET_MODE = "session/set_mode"
METHOD_SESSION_SET_CONFIG_OPTION = "session/set_config_option"
METHOD_SESSION_REQUEST_PERMISSION = "session/request_permission"
METHOD_FS_READ_TEXT_FILE = "fs/read_text_file"
METHOD_FS_WRITE_TEXT_FILE = "fs/write_text_file"


STOP_END_TURN = "end_turn"
STOP_MAX_TOKENS = "max_tokens"
STOP_MAX_TURN_REQUESTS = "max_turn_requests"
STOP_REFUSAL = "refusal"
STOP_CANCELLED = "cancelled"


UPDATE_AGENT_MESSAGE_CHUNK = "agent_message_chunk"
UPDATE_AGENT_THOUGHT_CHUNK = "agent_thought_chunk"
UPDATE_TOOL_CALL = "tool_call"
UPDATE_TOOL_CALL_UPDATE = "tool_call_update"
UPDATE_PLAN = "plan"
UPDATE_USER_MESSAGE_CHUNK = "user_message_chunk"
UPDATE_AVAILABLE_COMMANDS = "available_commands_update"
UPDATE_CONFIG_OPTION = "config_option_update"
UPDATE_CURRENT_MODE = "current_mode_update"
UPDATE_USAGE = "usage_update"


PERM_ALLOW_ONCE = "allow_once"
PERM_ALLOW_ALWAYS = "allow_always"
PERM_REJECT_ONCE = "reject_once"
PERM_REJECT_ALWAYS = "reject_always"


TOOL_STATUS_PENDING = "pending"
TOOL_STATUS_IN_PROGRESS = "in_progress"
TOOL_STATUS_COMPLETED = "completed"
TOOL_STATUS_FAILED = "failed"


TOOL_KIND_READ = "read"
TOOL_KIND_EDIT = "edit"
TOOL_KIND_EXECUTE = "execute"
TOOL_KIND_THINK = "think"
TOOL_KIND_SEARCH = "search"
TOOL_KIND_DELETE = "delete"
TOOL_KIND_FETCH = "fetch"
TOOL_KIND_OTHER = "other"


JSONRPC_VERSION = "2.0"

ERROR_PARSE = -32700
ERROR_INVALID_REQUEST = -32600
ERROR_METHOD_NOT_FOUND = -32601
ERROR_INVALID_PARAMS = -32602
ERROR_INTERNAL = -32603

ERROR_AUTH_REQUIRED = -32000
ERROR_SESSION_NOT_FOUND = -32001
ERROR_UNSUPPORTED_OPERATION = -32002


_TOOL_NAME_TO_KIND: dict[str, str] = {
    "read_file": TOOL_KIND_READ,
    "read_multiple_files": TOOL_KIND_READ,
    "list_files": TOOL_KIND_READ,
    "outline": TOOL_KIND_READ,
    "view_image": TOOL_KIND_READ,
    "grep": TOOL_KIND_SEARCH,
    "write_file": TOOL_KIND_EDIT,
    "edit_file": TOOL_KIND_EDIT,
    "delete_file": TOOL_KIND_DELETE,
    "run_command": TOOL_KIND_EXECUTE,
    "run_shell_command": TOOL_KIND_EXECUTE,
    "fetch_url": TOOL_KIND_FETCH,
    "web_search": TOOL_KIND_FETCH,
    "think": TOOL_KIND_THINK,
}


def tool_kind_for(name: str) -> str:
    return _TOOL_NAME_TO_KIND.get(name, TOOL_KIND_OTHER)


def tool_title_for(name: str, arguments: Any) -> str:
    """Short title that ACP clients show for a tool call."""
    if not isinstance(arguments, dict):
        return name
    if name in ("read_file", "outline", "view_image"):
        path = arguments.get("file_path") or arguments.get("path")
        if path:
            return f"{name}: {path}"
    if name == "read_multiple_files":
        paths = arguments.get("file_paths") or []
        if isinstance(paths, list) and paths:
            return f"{name}: {len(paths)} file(s)"
    if name in ("write_file", "edit_file", "delete_file"):
        path = arguments.get("file_path") or arguments.get("path")
        if path:
            return f"{name}: {path}"
    if name in ("run_command", "run_shell_command"):
        cmd = arguments.get("command") or arguments.get("cmd")
        if isinstance(cmd, list):
            cmd = " ".join(str(c) for c in cmd)
        if cmd:
            preview = str(cmd)
            if len(preview) > 80:
                preview = preview[:77] + "..."
            return f"$ {preview}"
    if name == "fetch_url":
        url = arguments.get("url")
        if url:
            return f"fetch: {url}"
    if name == "web_search":
        from .websearch import query_from_args

        query = query_from_args(arguments)
        if query:
            if len(query) > 80:
                query = query[:77] + "..."
            return f"search: {query}"
    if name == "grep":
        pattern = arguments.get("pattern")
        if pattern:
            return f"grep: {pattern}"
    return name


@dataclass
class JsonRpcRequest:
    """A request, or a notification when it has no id."""

    method: str
    params: dict | None = None
    id: int | str | None = None

    @property
    def is_notification(self) -> bool:
        return self.id is None


@dataclass
class JsonRpcResponse:
    id: int | str | None
    result: Any = None
    error: dict | None = None

    def to_wire(self) -> dict:
        out: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "id": self.id}
        if self.error is not None:
            out["error"] = self.error
        else:
            out["result"] = self.result if self.result is not None else {}
        return out


@dataclass
class JsonRpcNotification:
    method: str
    params: dict = field(default_factory=dict)

    def to_wire(self) -> dict:
        return {
            "jsonrpc": JSONRPC_VERSION,
            "method": self.method,
            "params": self.params,
        }


def encode_message(msg: dict) -> bytes:
    """Serialize a message as one compact line, newline included."""
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


def _parse_frame(line: bytes | str) -> dict:
    if isinstance(line, bytes):
        line = line.decode("utf-8")
    obj = json.loads(line)
    if not isinstance(obj, dict):
        raise ValueError("JSON-RPC message must be an object")
    if obj.get("jsonrpc") != JSONRPC_VERSION:
        raise ValueError(f"Unsupported jsonrpc version: {obj.get('jsonrpc')!r}")
    return obj


def _parse_request(obj: dict) -> JsonRpcRequest:
    method = obj.get("method")
    if not isinstance(method, str):
        raise ValueError("missing or invalid 'method'")
    params = obj.get("params")
    if params is not None and not isinstance(params, dict):
        raise ValueError("'params' must be an object if present")
    return JsonRpcRequest(method=method, params=params, id=obj.get("id"))


def decode_message(line: bytes | str) -> JsonRpcRequest:
    """Decode a line received by the server, which only expects requests and notifications.

    Raises json.JSONDecodeError on malformed JSON and ValueError on anything else that is wrong.
    """
    return _parse_request(_parse_frame(line))


def decode_wire_message(line: bytes | str) -> JsonRpcRequest | JsonRpcResponse:
    """Decode a line received by the client.

    The client gets responses to its own requests, but also requests from the agent (permission prompts) and notifications (session updates).
    Raises json.JSONDecodeError on malformed JSON and ValueError on anything else that is wrong.
    """
    obj = _parse_frame(line)
    if "method" in obj:
        return _parse_request(obj)
    if "result" in obj or "error" in obj:
        error = obj.get("error")
        if error is not None and not isinstance(error, dict):
            raise ValueError("'error' must be an object if present")
        return JsonRpcResponse(id=obj.get("id"), result=obj.get("result"), error=error)
    raise ValueError("JSON-RPC message must contain 'method', 'result', or 'error'")


def make_request(
    request_id: int | str,
    method: str,
    params: dict | None = None,
) -> dict:
    out: dict[str, Any] = {
        "jsonrpc": JSONRPC_VERSION,
        "id": request_id,
        "method": method,
    }
    if params is not None:
        out["params"] = params
    return out


def make_error(
    request_id: int | str | None,
    code: int,
    message: str,
    data: Any = None,
) -> dict:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return JsonRpcResponse(id=request_id, error=err).to_wire()


def make_result(request_id: int | str | None, result: Any) -> dict:
    return JsonRpcResponse(id=request_id, result=result).to_wire()


def make_notification(method: str, params: dict) -> dict:
    return JsonRpcNotification(method=method, params=params).to_wire()


def permission_selected_result(option_id: str) -> dict:
    return {"outcome": {"outcome": "selected", "optionId": option_id}}


def permission_cancelled_result() -> dict:
    return {"outcome": {"outcome": "cancelled"}}


def extract_update_text(content: Any) -> str:
    """Plain text of an update's content.

    Message and thought chunks carry a single text block, while tool call updates carry a list of wrapped blocks, diffs and terminals.
    Diffs and terminals become short placeholders.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        ctype = content.get("type")
        if ctype == "text":
            text = content.get("text", "")
            return text if isinstance(text, str) else ""
        if ctype == "content":
            return extract_update_text(content.get("content"))
        if ctype == "diff":
            path = content.get("path", "")
            return f"[diff: {path}]" if path else "[diff]"
        if ctype == "terminal":
            tid = content.get("terminalId", "")
            return f"[terminal: {tid}]" if tid else "[terminal]"
        return ""
    if isinstance(content, list):
        parts = [extract_update_text(item) for item in content]
        return "\n".join(p for p in parts if p)
    return ""


def initialize_response(*, protocol_version: int = PROTOCOL_VERSION) -> dict:
    """Result of the server's initialize call.

    Sessions cannot be resumed yet, prompts only take text and resource links, clients cannot push MCP servers, and there is nothing to authenticate since provider credentials live in Swival's own config.
    """
    return {
        "protocolVersion": protocol_version,
        "agentCapabilities": {
            "loadSession": False,
            "promptCapabilities": {
                "image": False,
                "audio": False,
                "embeddedContext": False,
            },
            "mcpCapabilities": {
                "http": False,
                "sse": False,
            },
        },
        "authMethods": [],
    }


def session_update_payload(session_id: str, update: dict) -> dict:
    """Params of a session/update notification."""
    return {"sessionId": session_id, "update": update}


def available_commands_update(commands: list[dict]) -> dict:
    return {
        "sessionUpdate": UPDATE_AVAILABLE_COMMANDS,
        "availableCommands": commands,
    }


def acp_command_descriptors() -> list[dict]:
    """Slash commands the server advertises to ACP clients.

    Only commands that make sense in a persistent ACP session are listed.
    The registry's acp flag leaves out the ones tied to the terminal REPL, such as the !! shell escape, exit, quit, copy and the background loops.
    Names drop the leading slash, as ACP expects: the client adds it back and sends the command as plain prompt text.
    """
    from .input_commands import INPUT_COMMANDS

    out: list[dict] = []
    for cmd in sorted(INPUT_COMMANDS):
        info = INPUT_COMMANDS[cmd]
        if not info.acp or not cmd.startswith("/") or "repl" not in info.modes:
            continue
        descriptor: dict[str, Any] = {
            "name": cmd[1:],
            "description": info.desc,
        }
        if info.arg:
            descriptor["input"] = {"hint": info.arg}
        out.append(descriptor)
    return out


def text_chunk_update(text: str) -> dict:
    return {
        "sessionUpdate": UPDATE_AGENT_MESSAGE_CHUNK,
        "content": {"type": "text", "text": text},
    }


def thought_chunk_update(text: str) -> dict:
    return {
        "sessionUpdate": UPDATE_AGENT_THOUGHT_CHUNK,
        "content": {"type": "text", "text": text},
    }


def tool_call_update(
    *,
    tool_call_id: str,
    name: str,
    arguments: Any,
    status: str = TOOL_STATUS_IN_PROGRESS,
) -> dict:
    """Update announcing a new tool call."""
    body: dict[str, Any] = {
        "sessionUpdate": UPDATE_TOOL_CALL,
        "toolCallId": tool_call_id,
        "title": tool_title_for(name, arguments),
        "kind": tool_kind_for(name),
        "status": status,
    }
    if isinstance(arguments, dict):
        body["rawInput"] = arguments
    return body


def tool_call_update_update(
    *,
    tool_call_id: str,
    status: str,
    content: str | None = None,
    raw_output: Any = None,
) -> dict:
    """Update reporting a tool call's new status, and its output once it has one."""
    body: dict[str, Any] = {
        "sessionUpdate": UPDATE_TOOL_CALL_UPDATE,
        "toolCallId": tool_call_id,
        "status": status,
    }
    if content is not None:
        body["content"] = [
            {"type": "content", "content": {"type": "text", "text": content}}
        ]
    if raw_output is not None:
        body["rawOutput"] = raw_output
    return body


class UnsupportedContentBlockError(ValueError):
    """A prompt used a content type the server did not advertise, such as an image."""


def extract_prompt_text(prompt: Any) -> str:
    """Text of a session/prompt request.

    Text blocks are kept as they are.
    Resource links, which every ACP agent must accept, become their inline text when the client sent one, or a [name](uri) link otherwise.
    Images, audio and embedded resources raise UnsupportedContentBlockError because initialize does not advertise them.
    Unknown block types are skipped so newer clients still work.
    """
    if isinstance(prompt, str):
        return prompt
    if not isinstance(prompt, list):
        return ""
    parts: list[str] = []
    for block in prompt:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text = block.get("text", "")
            if isinstance(text, str):
                parts.append(text)
        elif btype == "resource_link":
            uri = block.get("uri", "")
            inline = block.get("text", "")
            if isinstance(inline, str) and inline:
                parts.append(inline)
                continue
            label = block.get("title") or block.get("name") or ""
            if isinstance(uri, str) and uri:
                if isinstance(label, str) and label:
                    parts.append(f"[{label}]({uri})")
                else:
                    parts.append(uri)
        elif btype in ("image", "audio", "resource"):
            raise UnsupportedContentBlockError(
                f"content block type {btype!r} is not supported by this agent "
                "(capability not advertised in initialize)"
            )
    return "\n\n".join(p for p in parts if p)
