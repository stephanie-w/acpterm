from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
import contextlib
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
import difflib
from functools import partial
import inspect
import json
import logging
import os
from pathlib import Path
import shutil
import stat
import sys
from typing import Any
import unicodedata

import acp
from acp import schema as acp_schema
from acp.client.connection import ClientSideConnection
from acp.connection import StreamDirection, StreamEvent
from acp.exceptions import RequestError
from acp.transports import spawn_stdio_transport
from pydantic import BaseModel
from rich.console import Console
from rich.markup import escape
from rich.prompt import Confirm

from .config import (
    McpServer,
    NonInteractivePermissions,
    OutputFormat,
    PermissionMode,
    resolve_agent_sandbox,
    resolve_agent_spawn,
)
from .hooks import HookDefinition, PermissionHookResult
from .output import (
    _tag,
    display_initial_session_info,
    emit_json_message,
    flush_output,
    format_stop_reason,
    format_suppressed_read,
    render_session_event,
    reset_state,
    SessionResponse,
)
from .sandbox import (
    resolve_effective_masked_paths,
    SandboxConfig,
    SandboxContext,
    SandboxOverride,
    wrap_command,
)
from .session_events import (
    AvailableCommandsEvent,
    CompactionEvent,
    CompactionSummaryChunkEvent,
    CompactionUpdateEvent,
    ConfigOptionsEvent,
    CurrentModeEvent,
    is_read_like_tool,
    ModelConfigEvent,
    normalize_session_update,
    SessionEvent,
    SessionEventObserver,
    SessionUpdate,
    ToolCallStartEvent,
)
from .session_store import get as get_saved_session
from .transcript import TranscriptRecorder


PROTOCOL_VERSION = 1
_console = Console(highlight=False)
_err_console = Console(stderr=True, highlight=False)
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PermissionStats:
    """Approved and denied permission request counts for a prompt turn."""

    approved: int = 0
    denied: int = 0

    @property
    def total(self) -> int:
        """Return the total number of permission requests recorded."""
        return self.approved + self.denied

    @property
    def all_denied(self) -> bool:
        """Return True when at least one request was made and none were approved."""
        return self.total > 0 and self.approved == 0


class PermissionPromptUnavailableError(RuntimeError):
    """Raised when non-interactive permission policy is ``fail`` but prompting is needed."""


def _can_prompt_interactively() -> bool:
    """Return True only when both stdin and stderr are interactive TTYs."""
    stdin = getattr(sys, "stdin", None)
    stderr = getattr(sys, "stderr", None)
    try:
        return bool(
            stdin is not None
            and stderr is not None
            and stdin.isatty() is True
            and stderr.isatty() is True
        )
    except (AttributeError, ValueError):
        return False


# Permission kinds that are safe to auto-approve in read-only mode.
# Only non-mutating reads and searches qualify; writes, deletes, executes, etc. remain blocked.
_READ_ONLY_SAFE_KINDS: frozenset[str] = frozenset({"read", "search"})

# Conservative leading verbs used only when an agent omits tool_call.kind.
# Matching is anchored at the start of the string so substrings such as
# "README.md" or "Truncate" never qualify.
_READ_ONLY_LEADING_WORDS: frozenset[str] = frozenset(
    {"read", "search", "find", "grep", "glob", "list", "view", "inspect"}
)

# Mutating verbs that disqualify an omitted-kind request even when its first
# word looks read-only (e.g. "List then delete all files"). This is a fail-closed
# guard against agent-supplied titles that smuggle a mutation behind a safe verb.
_READ_ONLY_TRAILING_DENY_WORDS: frozenset[str] = frozenset(
    {
        "append",
        "apply",
        "bash",
        "chmod",
        "chown",
        "commit",
        "copy",
        "create",
        "del",
        "delete",
        "drop",
        "edit",
        "exec",
        "execute",
        "insert",
        "kill",
        "modify",
        "move",
        "mv",
        "overwrite",
        "patch",
        "remove",
        "rename",
        "replace",
        "rm",
        "run",
        "shell",
        "sh",
        "truncate",
        "update",
        "write",
    }
)


def _trailing_words(text: str) -> set[str]:
    """Split trailing text into lowercase word tokens on separators and camelCase."""
    tokens: set[str] = set()
    start = 0
    for index, char in enumerate(text):
        if not char.isalnum():
            if index > start:
                tokens.add(text[start:index].casefold())
            start = index + 1
        elif (
            index > start
            and char.isupper()
            and (text[index - 1].islower() or text[index - 1].isdigit())
        ):
            tokens.add(text[start:index].casefold())
            start = index
    if start < len(text):
        tokens.add(text[start:].casefold())
    return tokens


def _has_safe_leading_word(text: str | None) -> bool:
    """Return whether ``text`` begins with a conservative read/search verb."""
    if not text:
        return False
    lowered = text.casefold()
    for word in _READ_ONLY_LEADING_WORDS:
        if not lowered.startswith(word):
            continue
        index = len(word)
        if index == len(text):
            return True
        next_char = text[index]
        if not (
            next_char.isspace()
            or next_char in "_-/:"
            or (
                index + 1 < len(text)
                and next_char.isupper()
                and text[index + 1].islower()
            )
        ):
            continue
        trailing = _trailing_words(text[index:])
        if trailing & _READ_ONLY_TRAILING_DENY_WORDS:
            return False
        return True
    return False


def _is_read_only_safe_request(
    raw_kind: str | None,
    *,
    title: str | None = None,
    name: str | None = None,
) -> bool:
    """Classify a permission request as a safe read/search operation.

    Explicit kinds are authoritative. When the agent omits ``kind``, fall back
    to a conservative leading-word check on the title and tool name; when both
    are present, both must look safe.
    """
    if raw_kind:
        return raw_kind in _READ_ONLY_SAFE_KINDS
    if title and name:
        return _has_safe_leading_word(title) and _has_safe_leading_word(name)
    if title:
        return _has_safe_leading_word(title)
    if name:
        return _has_safe_leading_word(name)
    return False


# Permission option kinds that represent an explicit approval.
_ALLOW_OPTION_KINDS: frozenset[str] = frozenset({"allow_once", "allow_always"})

# Permission option kinds an agent offers to decline a call without ending the turn.
_REJECT_OPTION_KINDS: frozenset[str] = frozenset({"reject_once", "reject_always"})

# Bound the tool-call metadata retained per session so a misbehaving agent that
# never reports terminal statuses cannot grow client memory without limit.
_MAX_CACHED_TOOL_CALLS = 256
_MAX_PROMPT_FIELD_CHARS = 500
_TERMINAL_TOOL_CALL_STATUSES: frozenset[str] = frozenset({"completed", "failed"})


type ToolContentBlock = (
    acp_schema.ContentToolCallContent
    | acp_schema.FileEditToolCallContent
    | acp_schema.TerminalToolCallContent
    | acp_schema.ToolCallContentSession
)


def _select_allow_option_id(
    options: Sequence[acp_schema.PermissionOption],
) -> str | None:
    """Return the agent's first allow-kind option id.

    Empty option lists fall back to ``"allow_always"`` so explicit approvals
    stay valid for agents that omit options. When options are supplied but none
    is an allow kind, return ``None`` so the request is denied instead of
    selecting a reject option.
    """
    if not options:
        return "allow_always"
    for option in options:
        if option.kind in _ALLOW_OPTION_KINDS:
            return str(option.option_id)
    return None


def _select_reject_option_id(
    options: Sequence[acp_schema.PermissionOption],
) -> str | None:
    """Return the agent's first reject-kind option id, if one was offered.

    Selecting a reject option tells the agent the call was declined, so it can
    continue the turn. Cancellation is reserved for agents that supply no
    reject option and would otherwise be told the user aborted.
    """
    for option in options:
        if option.kind in _REJECT_OPTION_KINDS:
            return str(option.option_id)
    return None


def _resolve_mode_id(
    requested: str,
    available_modes: Sequence[Mapping[str, Any]],
) -> str | None:
    """Resolve a requested mode to the agent's canonical mode id.

    Agents such as Copilot advertise full ACP URIs as ids, so portable configs
    may name a mode by its ``#fragment`` or display name. Exact ids win over
    fragments, which win over names, and ties keep advertised order.
    """
    candidates: list[tuple[str, str | None, str | None]] = []
    for mode in available_modes:
        if not isinstance(mode, Mapping):
            continue
        mode_id = mode.get("id")
        if not isinstance(mode_id, str) or not mode_id:
            continue
        fragment = mode_id.partition("#")[2] or None
        name = mode.get("name")
        candidates.append(
            (mode_id, fragment, name if isinstance(name, str) and name else None)
        )

    folded = requested.casefold()
    for mode_id, _fragment, _name in candidates:
        if mode_id == requested:
            return mode_id
    for mode_id, fragment, _name in candidates:
        if fragment is not None and fragment.casefold() == folded:
            return mode_id
    for mode_id, _fragment, name in candidates:
        if name is not None and name.casefold() == folded:
            return mode_id
    return None


def _agent_capabilities(
    init_resp: acp_schema.InitializeResponse | None,
) -> acp_schema.AgentCapabilities | None:
    """Read agent capabilities from an initialize response."""
    if init_resp is None:
        return None
    return init_resp.agent_capabilities


def _supports_resume(init_resp: acp_schema.InitializeResponse | None) -> bool:
    """Return whether the agent advertises support for ``session/resume``."""
    agent_caps = _agent_capabilities(init_resp)
    if agent_caps is None:
        return False
    session_caps = agent_caps.session_capabilities
    return session_caps is not None and session_caps.resume is not None


def _supports_load_session(init_resp: acp_schema.InitializeResponse | None) -> bool:
    """Return whether the agent advertises support for ``session/load``."""
    agent_caps = _agent_capabilities(init_resp)
    if agent_caps is None:
        return False
    return bool(agent_caps.load_session)


def _supports_fork(init_resp: acp_schema.InitializeResponse | None) -> bool:
    """Return whether the agent advertises support for ``session/fork``."""
    agent_caps = _agent_capabilities(init_resp)
    if agent_caps is None:
        return False
    session_caps = agent_caps.session_capabilities
    return session_caps is not None and session_caps.fork is not None


def _supports_delete_session(
    init_resp: acp_schema.InitializeResponse | None,
) -> bool:
    """Return whether the agent advertises support for ``session/delete``."""
    agent_caps = _agent_capabilities(init_resp)
    if agent_caps is None:
        return False
    session_caps = agent_caps.session_capabilities
    return session_caps is not None and session_caps.delete is not None


def _supports_close_session(
    init_resp: acp_schema.InitializeResponse | None,
) -> bool:
    """Return whether the agent advertises support for ``session/close``."""
    agent_caps = _agent_capabilities(init_resp)
    if agent_caps is None:
        return False
    session_caps = agent_caps.session_capabilities
    return session_caps is not None and session_caps.close is not None


def _supports_list_sessions(
    init_resp: acp_schema.InitializeResponse | None,
) -> bool:
    """Return whether the agent advertises support for ``session/list``."""
    agent_caps = _agent_capabilities(init_resp)
    if agent_caps is None:
        return False
    session_caps = agent_caps.session_capabilities
    return session_caps is not None and session_caps.list is not None


def _supports_session_title(init_resp: acp_schema.InitializeResponse | None) -> bool:
    """Return whether the agent advertises support for ``session/set_title``."""
    agent_caps = _agent_capabilities(init_resp)
    if agent_caps is None:
        return False
    session_caps = agent_caps.session_capabilities
    return session_caps is not None and session_caps.title is not None


def _supports_additional_directories(
    init_resp: acp_schema.InitializeResponse | None,
) -> bool:
    """Return whether the agent accepts ``additionalDirectories`` on sessions."""
    agent_caps = _agent_capabilities(init_resp)
    if agent_caps is None:
        return False
    session_caps = agent_caps.session_capabilities
    return session_caps is not None and session_caps.additional_directories is not None


def _has_model_config_option(session_resp: SessionResponse | None) -> bool:
    """Return whether the session handshake exposes a ``model`` config option."""
    if session_resp is None:
        return False
    config_options = session_resp.config_options
    if not config_options:
        return False
    return any(option.id == "model" for option in config_options)


def _is_method_not_found(exc: BaseException) -> bool:
    """Return whether ``exc`` is a JSON-RPC ``-32601 Method not found`` error."""
    return isinstance(exc, RequestError) and exc.code == -32601


_USAGE_TOKEN_FIELDS: tuple[str, ...] = (
    "total_tokens",
    "input_tokens",
    "output_tokens",
    "thought_tokens",
    "cached_read_tokens",
    "cached_write_tokens",
)


def _extract_usage_tokens(
    usage: acp_schema.Usage | Mapping[str, object] | None,
) -> dict[str, int]:
    """Extract non-None token-count fields from an ACP ``Usage`` payload."""
    if usage is None:
        return {}
    if isinstance(usage, acp_schema.Usage):
        data: Mapping[str, object] = usage.model_dump(exclude_none=True)
    else:
        data = usage
    result: dict[str, int] = {}
    for name in _USAGE_TOKEN_FIELDS:
        val = data.get(name)
        if isinstance(val, int) and not isinstance(val, bool):
            result[name] = val
    return result


def _json_stream_observer(event: StreamEvent) -> None:
    """Emit each raw wire-level JSON-RPC message as a compact NDJSON line."""
    emit_json_message(event.message)


def _redact_tool_content_item(item: object) -> object:
    """Return a copied tool content item with read payloads masked."""
    if not isinstance(item, Mapping):
        return item
    item_type = item.get("type")
    if item_type == "text":
        text = item.get("text")
        if isinstance(text, str) and text:
            copied = dict(item)
            copied["text"] = format_suppressed_read(text)
            return copied
        return item
    if item_type != "content":
        return item
    block = item.get("content")
    if not isinstance(block, Mapping):
        return item
    block_type = block.get("type")
    if block_type == "text":
        text = block.get("text")
        if isinstance(text, str) and text:
            copied_block = dict(block)
            copied_block["text"] = format_suppressed_read(text)
            copied_item = dict(item)
            copied_item["content"] = copied_block
            return copied_item
        return item
    if block_type != "resource":
        return item
    resource = block.get("resource")
    if not isinstance(resource, Mapping):
        return item
    text = resource.get("text")
    if not isinstance(text, str) or not text:
        return item
    copied_resource = dict(resource)
    copied_resource["text"] = format_suppressed_read(text)
    copied_block = dict(block)
    copied_block["resource"] = copied_resource
    copied_item = dict(item)
    copied_item["content"] = copied_block
    return copied_item


def _redact_tool_raw_output(raw_output: object) -> object:
    """Mask non-empty string or structured read output with a compact summary."""
    if isinstance(raw_output, str):
        return format_suppressed_read(raw_output) if raw_output else raw_output
    if isinstance(raw_output, dict | list):
        if not raw_output:
            return raw_output
        try:
            serialized = json.dumps(
                raw_output, separators=(",", ":"), ensure_ascii=False
            )
        except (TypeError, ValueError):
            return raw_output
        return format_suppressed_read(serialized)
    return raw_output


class _SuppressingJsonStreamObserver:
    """Emit NDJSON with read-like payloads redacted without mutating live traffic."""

    def __init__(self) -> None:
        self._pending_read_request_ids: dict[int | str, None] = {}
        self._tool_calls: dict[str, tuple[str | None, str | None]] = {}

    def __call__(self, event: StreamEvent) -> None:
        if event.direction == StreamDirection.INCOMING:
            emit_json_message(self._handle_incoming(event.message))
            return
        if event.direction == StreamDirection.OUTGOING:
            emit_json_message(self._handle_outgoing(event.message))
            return
        emit_json_message(event.message)

    def _handle_incoming(self, message: dict[str, Any]) -> dict[str, Any]:
        method = message.get("method")
        if method == "fs/read_text_file":
            request_id = message.get("id")
            if isinstance(request_id, int | str) and not isinstance(request_id, bool):
                self._pending_read_request_ids.pop(request_id, None)
                self._pending_read_request_ids[request_id] = None
                while len(self._pending_read_request_ids) > _MAX_CACHED_TOOL_CALLS:
                    del self._pending_read_request_ids[
                        next(iter(self._pending_read_request_ids))
                    ]
            return message
        if method == "session/update":
            redacted = self._redact_session_update(message)
            if redacted is not None:
                return redacted
        return message

    def _redact_session_update(self, message: dict[str, Any]) -> dict[str, Any] | None:
        params = message.get("params")
        if not isinstance(params, Mapping):
            return None
        update = params.get("update")
        if not isinstance(update, Mapping):
            return None
        session_update = update.get("sessionUpdate")
        if session_update not in ("tool_call", "tool_call_update"):
            return None
        raw_kind = update.get("kind")
        kind = raw_kind if isinstance(raw_kind, str) else None
        raw_title = update.get("title")
        title = raw_title if isinstance(raw_title, str) else None
        tool_call_id = update.get("toolCallId")
        stored_kind: str | None = None
        stored_title: str | None = None
        if isinstance(tool_call_id, str):
            stored_kind, stored_title = self._tool_calls.get(tool_call_id, (None, None))
        if session_update == "tool_call_update":
            effective_kind = kind if kind is not None else stored_kind
            effective_title = title if title is not None else stored_title
        else:
            effective_kind = kind
            effective_title = title
        if isinstance(tool_call_id, str):
            status = update.get("status")
            if isinstance(status, str) and (
                status in _TERMINAL_TOOL_CALL_STATUSES or status == "cancelled"
            ):
                self._tool_calls.pop(tool_call_id, None)
            else:
                self._tool_calls.pop(tool_call_id, None)
                self._tool_calls[tool_call_id] = (effective_kind, effective_title)
                while len(self._tool_calls) > _MAX_CACHED_TOOL_CALLS:
                    del self._tool_calls[next(iter(self._tool_calls))]
        if not is_read_like_tool(effective_kind, effective_title):
            return None
        copied_update = dict(update)
        content = update.get("content")
        if isinstance(content, list):
            copied_update["content"] = [
                _redact_tool_content_item(item) for item in content
            ]
        if "rawOutput" in update:
            copied_update["rawOutput"] = _redact_tool_raw_output(update["rawOutput"])
        copied_params = dict(params)
        copied_params["update"] = copied_update
        copied_message = dict(message)
        copied_message["params"] = copied_params
        return copied_message

    def _handle_outgoing(self, message: dict[str, Any]) -> dict[str, Any]:
        if "method" in message:
            return message
        response_id = message.get("id")
        if not isinstance(response_id, int | str) or isinstance(response_id, bool):
            return message
        if response_id not in self._pending_read_request_ids:
            return message
        self._pending_read_request_ids.pop(response_id, None)
        result = message.get("result")
        if not isinstance(result, dict):
            return message
        content = result.get("content")
        if not isinstance(content, str) or not content:
            return message
        copied_result = dict(result)
        copied_result["content"] = format_suppressed_read(content)
        copied_message = dict(message)
        copied_message["result"] = copied_result
        return copied_message


def _verbose_stream_observer(
    event: StreamEvent, console: Console | None = None
) -> None:
    """Log every JSON-RPC message sent or received when --verbose is active."""
    import json

    target = _console if console is None else console
    msg = event.message
    direction = "\u2192" if event.direction == StreamDirection.OUTGOING else "\u2190"
    method = msg.get("method", "")
    has_id = "id" in msg

    if method:
        label = f"{direction} {method}"
    elif has_id:
        label = f"{direction} response (id={msg['id']})"
    else:
        label = f"{direction} message"

    # Streaming notifications: compact single-line summary, no body dump
    is_notification = method and not has_id
    if is_notification and method == "session/update":
        params = msg.get("params")
        update = params.get("update", params) if isinstance(params, dict) else None
        # Raw JSON-RPC notifications use the camelCase wire key before decoding.
        update_type = (
            update.get("sessionUpdate", "?") if isinstance(update, dict) else "?"
        )
        # Only collapse streaming text chunks -- tool calls, usage, etc. still dump full body
        if update_type in ("agent_message_chunk", "agent_thought_chunk"):
            target.print(f"[dim]  {direction} {update_type}[/dim]")
            return

    target.print(f"\n[dim]--- {label} ---[/dim]")
    if "result" in msg:
        body = msg["result"]
    elif "error" in msg:
        body = msg["error"]
    else:
        body = msg.get("params", {})
    rendered = (
        json.dumps(body, indent=2) if isinstance(body, (dict, list)) else repr(body)
    )
    target.print(rendered)
    target.print("[dim]---[/dim]")


def _validate_max_read_lines(max_read_lines: int | None) -> None:
    if max_read_lines is not None and max_read_lines < 0:
        raise ValueError("max_read_lines must be non-negative or None")


def _permission_payload_text(value: object) -> str:
    """Serialize an agent-supplied tool-call payload for hook evaluation.

    ``rawInput``/``content`` are untyped protocol fields. Only JSON-like values
    are forwarded: arbitrary objects (including test doubles) become an empty
    string so hooks never see incidental reprs as if they were commands.
    """
    if value is None:
        return ""
    if isinstance(value, BaseModel):
        value = value.model_dump(exclude_none=True)
    if not isinstance(value, str | Mapping | list | tuple):
        return ""
    try:
        return json.dumps(value, default=str, sort_keys=True)
    except (TypeError, ValueError):
        return ""


def _permission_command(raw_input: object) -> str:
    """Return the shell command carried by ``rawInput``, or an empty string."""
    if not isinstance(raw_input, Mapping):
        return ""
    for key in ("command", "cmd"):
        command = raw_input.get(key)
        if isinstance(command, str) and command.strip():
            return command
    return ""


def _permission_path_value(value: object) -> str:
    """Normalize one candidate permission path, rejecting blank or non-path values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str) and value.strip():
        return value
    return ""


@dataclass(frozen=True, slots=True)
class _CachedToolCall:
    """Tool-call metadata an agent may omit from a later permission delta."""

    kind: str | None = None
    title: str | None = None
    name: str | None = None
    locations: Sequence[acp_schema.ToolCallLocation] | None = None
    raw_input: object = None
    content: Sequence[ToolContentBlock] | None = None


def _sanitize_terminal_text(text: str) -> str:
    """Escape terminal control and format characters so untrusted text cannot spoof the TTY.

    C0 controls (including ESC and newlines), DEL, and C1 controls are rendered
    as visible lowercase ``\\xNN`` sequences. Unicode format characters (``Cf``,
    such as bidi overrides/isolates) and line/paragraph separators (``Zl``/``Zp``)
    are rendered as ``\\uXXXX`` (or ``\\UXXXXXXXX``) escapes. Printable Unicode is
    unchanged.
    """
    sanitized: list[str] = []
    for char in text:
        code = ord(char)
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            sanitized.append(f"\\x{code:02x}")
        elif unicodedata.category(char) in {"Cf", "Zl", "Zp"}:
            if code <= 0xFFFF:
                sanitized.append(f"\\u{code:04x}")
            else:
                sanitized.append(f"\\U{code:08x}")
        else:
            sanitized.append(char)
    return "".join(sanitized)


def _format_prompt_field(text: str, *, max_chars: int = _MAX_PROMPT_FIELD_CHARS) -> str:
    """Sanitize, bound, and Rich-escape an untrusted interactive prompt field."""
    sanitized = _sanitize_terminal_text(text)
    if len(sanitized) > max_chars:
        sanitized = f"{sanitized[:max_chars]}... (truncated, {len(text)} chars total)"
    return escape(sanitized)


def _validate_fs_target(file_path: Path, raw_path: str, *, write: bool) -> None:
    """Reject special files and hardlinked write targets before touching disk."""
    try:
        file_stat = file_path.stat()
    except FileNotFoundError:
        if write:
            return
        raise
    if (
        stat.S_ISFIFO(file_stat.st_mode)
        or stat.S_ISSOCK(file_stat.st_mode)
        or stat.S_ISBLK(file_stat.st_mode)
        or stat.S_ISCHR(file_stat.st_mode)
    ):
        raise RequestError.invalid_params(
            {"path": raw_path, "reason": "Special files are not supported"}
        )
    if write and file_stat.st_nlink > 1:
        raise RequestError.invalid_params(
            {"path": raw_path, "reason": "Refusing to write to hardlinked file"}
        )


def _permission_path(
    tool_call: acp_schema.ToolCallUpdate,
    raw_input: object,
    *,
    locations: Sequence[acp_schema.ToolCallLocation] | None = None,
) -> str:
    """Resolve the path an agent-supplied permission request refers to.

    Sources are tried in order: the first non-empty entry in ``locations``
    (falling back to the tool call's own ``locations`` when no override is
    supplied), then common path keys in raw input.
    """
    effective_locations = tool_call.locations if locations is None else locations
    if effective_locations is not None:
        for location in effective_locations:
            path = _permission_path_value(location.path)
            if path:
                return path

    if isinstance(raw_input, Mapping):
        for key in ("path", "file_path", "filePath", "uri", "target_path"):
            path = _permission_path_value(raw_input.get(key))
            if path:
                return path
    return ""


class AgentClient:
    """Implements the ACP `Client` protocol to receive session updates from the agent."""

    def __init__(
        self,
        auto_approve: bool = False,
        silent: bool = False,
        read_only: bool = False,
        recorder: TranscriptRecorder | None = None,
        agent_binary: str = "opencode",
        permission_hooks: list[HookDefinition] | None = None,
        project_root: Path | None = None,
        max_read_lines: int | None = 2000,
        observers: Sequence[SessionEventObserver] | None = None,
        additional_directories: Sequence[Path] | None = None,
        tool_call_hooks: list[HookDefinition] | None = None,
        verbose: bool = False,
        extra_observers: Sequence[SessionEventObserver] | None = None,
        read_only_delegate_execute: bool = False,
        enable_elicitation: bool = True,
        permission_mode: PermissionMode | None = None,
        non_interactive_permissions: NonInteractivePermissions = "deny",
        enable_fs: bool = True,
        output_format: OutputFormat = "text",
        json_strict: bool = False,
        masked_paths: Sequence[Path] | None = None,
    ) -> None:
        _validate_max_read_lines(max_read_lines)
        self._permission_mode = permission_mode
        self._non_interactive_permissions = non_interactive_permissions
        self._output_format = output_format
        self._json_strict = json_strict
        if permission_mode is None and auto_approve and not read_only:
            self._permission_mode = "approve-all"
        self._auto_approve = auto_approve or self._permission_mode == "approve-all"
        self._silent = silent
        self._read_only = read_only
        self._read_only_delegate_execute = read_only_delegate_execute
        self._enable_elicitation = enable_elicitation
        self._enable_fs = enable_fs
        self._permission_prompt_lock = asyncio.Lock()
        self._permission_approved = 0
        self._permission_denied = 0
        self._permission_prompt_error: PermissionPromptUnavailableError | None = None
        self._permission_abort_event = asyncio.Event()
        self._recorder = recorder
        self._agent_binary = agent_binary
        self._permission_hooks = permission_hooks or []
        self._tool_call_hooks = tool_call_hooks or []
        self._verbose = verbose
        self._project_root = project_root or Path.cwd()
        self._max_read_lines = max_read_lines
        self._additional_directories = tuple(additional_directories or ())
        self._masked_paths = tuple(
            dict.fromkeys(
                (self._project_root / masked).resolve()
                for masked in (masked_paths or ())
            )
        )
        self._tool_call_cache: dict[str, dict[str, _CachedToolCall]] = {}

        if observers is None:
            default_observers: list[SessionEventObserver] = []
            if not silent:
                default_observers.append(render_session_event)
            default_observers.append(self._cache_available_commands)
            if recorder is not None:
                default_observers.append(recorder.record_event)
            observers = default_observers
        self._observers: list[SessionEventObserver] = list(observers)
        self._observers.extend(extra_observers or ())

    @property
    def _show_chrome(self) -> bool:
        return not self._silent and self._output_format == "text"

    @property
    def permission_stats(self) -> PermissionStats:
        """Return read-only permission counts for the current prompt turn."""
        return PermissionStats(
            approved=self._permission_approved,
            denied=self._permission_denied,
        )

    @property
    def permission_prompt_error(self) -> PermissionPromptUnavailableError | None:
        """Return the first non-interactive prompt failure recorded this turn."""
        return self._permission_prompt_error

    @property
    def permission_abort_event(self) -> asyncio.Event:
        """Return the event signaled when non-interactive ``fail`` aborts a turn."""
        return self._permission_abort_event

    def reset_turn_permissions(self) -> None:
        """Reset per-turn permission counters and abort state."""
        self._permission_approved = 0
        self._permission_denied = 0
        self._permission_prompt_error = None
        self._permission_abort_event.clear()

    def _emit_non_interactive_denial_notice(self, title: str, kind_str: str) -> None:
        """Emit a stderr notice explaining why prompting was skipped."""
        if self._silent or (self._output_format == "json" and self._json_strict):
            return
        safe_title = escape(_sanitize_terminal_text(title))
        safe_kind = escape(_sanitize_terminal_text(kind_str))
        _err_console.print(
            f"[yellow][perm][/yellow] Denied {safe_title} ({safe_kind}): "
            "interactive permission prompting is unavailable "
            "(stdin/stderr is not a TTY)"
        )

    def on_connect(self, conn: acp.Agent) -> None:
        pass

    def _record_cached_tool_call(
        self,
        session_id: str,
        update: acp_schema.ToolCallStart | acp_schema.ToolCallProgress,
        *,
        replace: bool,
    ) -> None:
        """Store or merge metadata from a raw tool-call session update."""
        tool_call_id = update.tool_call_id
        if not tool_call_id.strip():
            return

        session_cache = self._tool_call_cache.setdefault(session_id, {})
        previous = None if replace else session_cache.get(tool_call_id)
        kind = update.kind
        title = update.title
        name = update.name
        locations = update.locations
        raw_input = update.raw_input
        content = update.content
        if previous is not None:
            kind = kind if kind is not None else previous.kind
            title = title if title is not None else previous.title
            name = name if name is not None else previous.name
            locations = locations if locations is not None else previous.locations
            raw_input = raw_input if raw_input is not None else previous.raw_input
            content = content if content is not None else previous.content

        # Reinsert to refresh recency; dict insertion order doubles as LRU order.
        session_cache.pop(tool_call_id, None)
        session_cache[tool_call_id] = _CachedToolCall(
            kind=kind,
            title=title,
            name=name,
            locations=locations,
            raw_input=raw_input,
            content=content,
        )
        while len(session_cache) > _MAX_CACHED_TOOL_CALLS:
            del session_cache[next(iter(session_cache))]

    def _evict_cached_tool_call(
        self,
        session_id: str,
        update: acp_schema.ToolCallStart | acp_schema.ToolCallProgress,
    ) -> None:
        """Drop a tool call once it reaches a terminal status."""
        tool_call_id = update.tool_call_id
        if not tool_call_id.strip():
            return
        session_cache = self._tool_call_cache.get(session_id)
        if not session_cache:
            return
        session_cache.pop(tool_call_id, None)
        if not session_cache:
            self._tool_call_cache.pop(session_id, None)

    def _update_tool_call_cache(self, session_id: str, update: SessionUpdate) -> None:
        """Keep raw tool-call metadata available for sparse permission deltas."""
        if not isinstance(
            update, acp_schema.ToolCallStart | acp_schema.ToolCallProgress
        ):
            return
        if update.status in _TERMINAL_TOOL_CALL_STATUSES:
            self._evict_cached_tool_call(session_id, update)
            return
        self._record_cached_tool_call(
            session_id,
            update,
            replace=isinstance(update, acp_schema.ToolCallStart),
        )

    def clear_tool_call_cache(self, session_id: str | None = None) -> None:
        """Clear cached tool-call metadata for one session, or all sessions."""
        if session_id is None:
            self._tool_call_cache.clear()
        else:
            self._tool_call_cache.pop(session_id, None)

    def _cache_available_commands(self, event: SessionEvent) -> None:
        """Cache commands advertised by the agent; failures are non-fatal."""
        if not isinstance(event, AvailableCommandsEvent) or not event.commands:
            return
        from . import agent_cache

        with contextlib.suppress(Exception):
            agent_cache.update_commands(self._agent_binary, event.commands)

    async def session_update(
        self,
        session_id: str,
        update: SessionUpdate,
        **kwargs: object,
    ) -> None:
        self._update_tool_call_cache(session_id, update)
        event = normalize_session_update(update)
        if event is None:
            return
        for observer in self._observers:
            try:
                observer(event)
            except Exception:
                # One broken observer (e.g. rendering) must not starve the rest
                # (e.g. the transcript recorder) of the event.
                logger.exception("Session event observer %r failed", observer)

        if self._tool_call_hooks and isinstance(event, ToolCallStartEvent):
            await self._dispatch_tool_call_hooks(session_id, event)

    async def _dispatch_tool_call_hooks(
        self, session_id: str, event: ToolCallStartEvent
    ) -> None:
        """Run ``tool_call`` hooks for a newly announced tool call.

        Hook failures never abort ``session_update`` because a broken hook must
        not take down the agent stream. Chained prompts are not executed here:
        this runs mid-turn with no prompt handle, so they are ignored with a
        warning instead of queued.
        """
        from .hooks import HookEvent, run_hooks

        hook_event = HookEvent(
            event_type="tool_call",
            session_id=session_id,
            agent_name=self._agent_binary,
            cwd=self._project_root,
            extra={
                "tool_call_id": event.tool_call_id,
                "tool_name": event.name,
                "tool_title": event.title,
                "tool_kind": event.kind,
                "tool_status": event.status,
            },
        )
        try:
            chained = await run_hooks(
                hook_event,
                self._tool_call_hooks,
                verbose=self._verbose and not self._silent,
            )
        except Exception:
            logger.exception("tool_call hook dispatch failed")
            return

        if chained and not self._silent:
            if self._output_format == "json" and self._json_strict:
                return
            console = _err_console if self._output_format != "text" else _console
            console.print(
                "[yellow][hook:warning][/yellow] Ignoring chain_prompt on "
                "tool_call hook (only supported for turn_end)"
            )

    def _permission_response(
        self,
        title: str,
        kind_str: str,
        options: Sequence[acp_schema.PermissionOption],
    ) -> acp_schema.RequestPermissionResponse:
        """Record and build a response selecting an allow-kind option if any."""
        option_id = _select_allow_option_id(options)
        if option_id is None:
            return self._deny_response(
                title, kind_str, options, source="no allow option"
            )
        self._permission_approved += 1
        if self._recorder:
            self._recorder.add_permission(title, kind_str, "approved")
        return acp_schema.RequestPermissionResponse(
            outcome=acp_schema.AllowedOutcome(
                outcome="selected",
                option_id=option_id,
            )
        )

    def _deny_response(
        self,
        title: str,
        kind_str: str,
        options: Sequence[acp_schema.PermissionOption],
        *,
        source: str | None = None,
        reason: str | None = None,
        force_cancel: bool = False,
    ) -> acp_schema.RequestPermissionResponse:
        """Record a denial and decline via the agent's reject option if offered.

        Agents may treat ``cancelled`` as the user aborting the whole turn, so a
        reject selection is preferred whenever the agent offers one. Only when
        no reject option exists do we fall back to the schema-valid cancellation.
        """
        self._permission_denied += 1
        if self._recorder:
            self._recorder.add_permission(
                title, kind_str, "denied", source=source, reason=reason
            )
        reject_option_id = None if force_cancel else _select_reject_option_id(options)
        if reject_option_id is None:
            return acp_schema.RequestPermissionResponse(
                outcome=acp_schema.DeniedOutcome(outcome="cancelled")
            )
        return acp_schema.RequestPermissionResponse(
            outcome=acp_schema.AllowedOutcome(
                outcome="selected",
                option_id=reject_option_id,
            )
        )

    def _permission_display_parts(
        self, title: str, name: str | None, kind_str: str
    ) -> tuple[str, str, str]:
        """Sanitize and escape permission fields for terminal chrome."""
        safe_title = escape(_sanitize_terminal_text(title))
        name_suffix = f" {_tag(_sanitize_terminal_text(name))}" if name else ""
        safe_kind = escape(_sanitize_terminal_text(kind_str))
        return safe_title, name_suffix, safe_kind

    def _print_permission_header(
        self, title: str, name: str | None, kind_str: str
    ) -> None:
        """Print the compact permission header used outside interactive prompts."""
        if not self._show_chrome:
            return
        safe_title, name_suffix, safe_kind = self._permission_display_parts(
            title, name, kind_str
        )
        _console.print(
            f"\n{_tag('perm', 'yellow')} {safe_title}{name_suffix} "
            f"[dim]({safe_kind})[/dim]"
        )

    def _print_permission_request(
        self, title: str, name: str | None, kind_str: str
    ) -> None:
        """Identify a hook-denied request without duplicating the ``[perm]`` tag."""
        if not self._show_chrome:
            return
        safe_title, name_suffix, safe_kind = self._permission_display_parts(
            title, name, kind_str
        )
        _console.print(f"[dim]  Request: {safe_title}{name_suffix} ({safe_kind})[/dim]")

    def _print_interactive_permission_prompt(
        self,
        *,
        title: str,
        name: str | None,
        kind_str: str,
        command: str,
        target_path: str,
        hook_result: PermissionHookResult | None,
    ) -> None:
        """Print the framed permission block immediately before confirmation."""
        if not self._show_chrome:
            return
        safe_title, name_suffix, safe_kind = self._permission_display_parts(
            title, name, kind_str
        )
        lines = [
            f"\n[yellow]── \\[perm] ──[/yellow] [bold]{safe_title}[/bold]"
            f"{name_suffix} [dim]({safe_kind})[/dim]"
        ]
        if command:
            safe_command = _format_prompt_field(command)
            lines.append(f"  [bold]Command:[/bold] {safe_command}")
        if target_path:
            safe_path = _format_prompt_field(target_path)
            lines.append(f"  [bold]Path:[/bold]    {safe_path}")
        if hook_result is not None and hook_result.code == 2 and hook_result.reason:
            safe_hook_label = escape(_sanitize_terminal_text(hook_result.hook_label))
            safe_reason = escape(_sanitize_terminal_text(hook_result.reason))
            lines.append(f"  [dim]Hook ({safe_hook_label}):[/dim] {safe_reason}")
        _console.print("\n".join(lines))

    async def _run_permission_hooks(
        self,
        session_id: str,
        *,
        title: str,
        kind_str: str,
        name: str | None,
        target_path: str | Path | None,
        raw_input: object = None,
        content: object = None,
    ) -> PermissionHookResult | None:
        """Evaluate the registered permission hooks for a request."""
        from .hooks import evaluate_permission_hook, HookEvent

        event = HookEvent(
            event_type="permission",
            session_id=session_id,
            agent_name=self._agent_binary,
            cwd=self._project_root,
            extra={
                "title": title,
                "kind": kind_str,
                "name": name,
                "path": str(target_path) if target_path else "",
                "command": _permission_command(raw_input),
                "raw_input": _permission_payload_text(raw_input),
                "content": _permission_payload_text(content),
            },
        )
        return await evaluate_permission_hook(
            event,
            self._permission_hooks,
            verbose=self._verbose and not self._silent,
        )

    async def request_permission(
        self,
        session_id: str,
        tool_call: acp_schema.ToolCallUpdate,
        options: list[acp_schema.PermissionOption],
        **kwargs: object,
    ) -> acp_schema.RequestPermissionResponse:
        tool_call_id = tool_call.tool_call_id
        cached = self._tool_call_cache.get(session_id, {}).get(tool_call_id)
        raw_title = tool_call.title or (cached.title if cached else None)
        title = raw_title or "unknown"
        name = (
            tool_call.name
            if tool_call.name is not None
            else (cached.name if cached else None)
        )
        raw_kind = tool_call.kind or (cached.kind if cached else None)
        kind_str = raw_kind or "unknown"
        is_read_safe = _is_read_only_safe_request(raw_kind, title=raw_title, name=name)
        locations = (
            tool_call.locations
            if tool_call.locations is not None
            else (cached.locations if cached else None)
        )
        raw_input = (
            tool_call.raw_input
            if tool_call.raw_input is not None
            else (cached.raw_input if cached else None)
        )
        content = (
            tool_call.content
            if tool_call.content is not None
            else (cached.content if cached else None)
        )
        command = _permission_command(raw_input)
        target_path = _permission_path(tool_call, raw_input, locations=locations)

        async with self._permission_prompt_lock:
            hook_result: PermissionHookResult | None = None

            # In read-only mode, auto-approve non-mutating reads without prompting.
            # Registered permission hooks still get the first say so policies such as
            # workspace-boundary checks apply to reads too.
            if self._read_only and is_read_safe:
                if self._permission_hooks:
                    hook_result = await self._run_permission_hooks(
                        session_id,
                        title=title,
                        kind_str=kind_str,
                        name=name,
                        target_path=target_path,
                        raw_input=raw_input,
                        content=content,
                    )
                    if hook_result is not None:
                        if hook_result.code == 0:
                            self._print_permission_header(title, name, kind_str)
                            return self._permission_response(title, kind_str, options)
                        if hook_result.code not in (0, 2):
                            self._print_permission_request(title, name, kind_str)
                            return self._deny_response(
                                title,
                                kind_str,
                                options,
                                source=hook_result.hook_label,
                                reason=hook_result.reason,
                            )
                self._print_permission_header(title, name, kind_str)
                if self._show_chrome:
                    _console.print("[dim]  Auto-approved (read-only safe)[/dim]")
                return self._permission_response(title, kind_str, options)

            # Read-only is a hard boundary for mutating kinds. An explicit opt-in may
            # delegate shell-command decisions to permission hooks. Hooks only see
            # agent-supplied fields and rawInput.command, which are not verified
            # against the command the agent actually executes. Hooks, --yes/silent
            # auto-approval, and the interactive prompt must never approve anything
            # else.
            if self._read_only:
                if (
                    self._read_only_delegate_execute
                    and kind_str == "execute"
                    and self._permission_hooks
                ):
                    hook_result = await self._run_permission_hooks(
                        session_id,
                        title=title,
                        kind_str=kind_str,
                        name=name,
                        target_path=target_path,
                        raw_input=raw_input,
                        content=content,
                    )
                    if hook_result is not None and hook_result.code == 0:
                        self._print_permission_header(title, name, kind_str)
                        return self._permission_response(title, kind_str, options)
                hook_denied = (
                    hook_result
                    if hook_result is not None and hook_result.code not in (0, 2)
                    else None
                )
                if hook_denied is not None:
                    self._print_permission_request(title, name, kind_str)
                else:
                    self._print_permission_header(title, name, kind_str)
                if self._show_chrome:
                    _console.print("[dim]  Denied (read-only)[/dim]")
                if hook_denied is not None:
                    return self._deny_response(
                        title,
                        kind_str,
                        options,
                        source=hook_denied.hook_label,
                        reason=hook_denied.reason,
                    )
                return self._deny_response(title, kind_str, options, source="read_only")

            # Check for permission hooks if defined
            if self._permission_hooks:
                hook_result = await self._run_permission_hooks(
                    session_id,
                    title=title,
                    kind_str=kind_str,
                    name=name,
                    target_path=target_path,
                    raw_input=raw_input,
                    content=content,
                )
                if hook_result is not None:
                    if hook_result.code == 0:
                        self._print_permission_header(title, name, kind_str)
                        return self._permission_response(title, kind_str, options)
                    # A broken hook now returns 1 too, so anything but an explicit
                    # fallback must deny rather than silently reach --yes or the prompt.
                    if hook_result.code not in (0, 2):
                        self._print_permission_request(title, name, kind_str)
                        return self._deny_response(
                            title,
                            kind_str,
                            options,
                            source=hook_result.hook_label,
                            reason=hook_result.reason,
                        )

            if self._permission_mode == "deny-all":
                self._print_permission_header(title, name, kind_str)
                if self._show_chrome:
                    _console.print("[dim]  Denied (--deny-all)[/dim]")
                return self._deny_response(
                    title, kind_str, options, source="--deny-all"
                )

            if self._permission_mode == "approve-reads":
                if is_read_safe:
                    self._print_permission_header(title, name, kind_str)
                    if self._show_chrome:
                        _console.print("[dim]  Auto-approved (--approve-reads)[/dim]")
                    return self._permission_response(title, kind_str, options)
                if self._silent:
                    return self._deny_response(
                        title, kind_str, options, source="--approve-reads"
                    )
            elif (
                self._permission_mode == "approve-all"
                or self._auto_approve
                or self._silent
            ):
                self._print_permission_header(title, name, kind_str)
                if self._show_chrome:
                    _console.print("[dim]  Auto-approved (--yes)[/dim]")
                return self._permission_response(title, kind_str, options)

            if not _can_prompt_interactively():
                non_interactive_reason = "stdin/stderr is not a TTY"
                if self._non_interactive_permissions == "fail":
                    response = self._deny_response(
                        title,
                        kind_str,
                        options,
                        source="non-interactive",
                        reason=non_interactive_reason,
                        force_cancel=True,
                    )
                    if self._permission_prompt_error is None:
                        safe_title = _sanitize_terminal_text(title)
                        safe_kind = _sanitize_terminal_text(kind_str)
                        self._permission_prompt_error = (
                            PermissionPromptUnavailableError(
                                "PERMISSION_PROMPT_UNAVAILABLE: interactive permission "
                                f"prompt required for '{safe_title}' ({safe_kind}) but "
                                "stdin/stderr is not a TTY"
                            )
                        )
                    self._permission_abort_event.set()
                    return response
                self._emit_non_interactive_denial_notice(title, kind_str)
                return self._deny_response(
                    title,
                    kind_str,
                    options,
                    source="non-interactive",
                    reason=non_interactive_reason,
                )

            # Print the framed request after hooks finish so no await can
            # interleave tool-progress updates between the request and prompt.
            self._print_interactive_permission_prompt(
                title=title,
                name=name,
                kind_str=kind_str,
                command=command,
                target_path=target_path,
                hook_result=hook_result,
            )

            # On a TTY stdin, Confirm.ask can still fail with EOFError when the
            # stream closes; Ctrl-C raises KeyboardInterrupt. Both fail closed.
            try:
                approved = Confirm.ask("  Allow?", default=False)
            except (EOFError, KeyboardInterrupt):
                approved = False
            if approved:
                return self._permission_response(title, kind_str, options)
            return self._deny_response(title, kind_str, options, source="user")

    def _resolve_workspace_path(
        self, path: str, *, allow_additional: bool = False
    ) -> Path:
        """Resolve an agent-supplied path and ensure it stays inside allowed roots.

        Args:
            path: Relative or absolute path supplied by the ACP agent.
            allow_additional: Whether configured additional directories are
                valid roots in addition to the project root.

        Returns:
            The resolved path guaranteed to live under an allowed root.

        Raises:
            RequestError: If the resolved path escapes all allowed roots.
        """
        resolved = (self._project_root / path).resolve()
        allowed_roots = [self._project_root.resolve()]
        if allow_additional:
            allowed_roots.extend(
                directory.resolve() for directory in self._additional_directories
            )
        if not any(resolved.is_relative_to(root) for root in allowed_roots):
            raise RequestError.invalid_params(
                {"path": path, "reason": "Path escapes workspace root"}
            )
        if any(resolved.is_relative_to(masked) for masked in self._masked_paths):
            raise RequestError.invalid_params(
                {"path": path, "reason": "Path is masked"}
            )
        return resolved

    async def write_text_file(
        self, session_id: str, path: str, content: str, **kwargs: object
    ) -> acp_schema.WriteTextFileResponse:
        if not self._enable_fs:
            raise RequestError.method_not_found("fs/write_text_file")
        if self._read_only:
            raise RequestError.invalid_params(
                {
                    "path": path,
                    "reason": "File modifications are disabled in read-only mode",
                }
            )
        try:
            file_path = self._resolve_workspace_path(path)
            _validate_fs_target(file_path, path, write=True)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content)
        except PermissionError as exc:
            raise RequestError.invalid_params(
                {"path": path, "reason": str(exc)}
            ) from exc
        if self._recorder:
            self._recorder.add_file_operation("write", path)
        return acp_schema.WriteTextFileResponse()

    async def read_text_file(
        self,
        session_id: str,
        path: str,
        line: int | None = None,
        limit: int | None = None,
        **kwargs: object,
    ) -> acp_schema.ReadTextFileResponse:
        if not self._enable_fs:
            raise RequestError.method_not_found("fs/read_text_file")
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        start = max(0, line - 1) if line else 0
        cap = limit if limit is not None else self._max_read_lines

        selected: list[str] = []
        total = 0
        try:
            file_path = self._resolve_workspace_path(path, allow_additional=True)
        except PermissionError as exc:
            raise RequestError.invalid_params(
                {"path": path, "reason": str(exc)}
            ) from exc
        try:
            _validate_fs_target(file_path, path, write=False)
            with file_path.open(encoding="utf-8") as f:
                for idx, raw_line in enumerate(f):
                    if idx < start:
                        continue
                    total += 1
                    if cap is None or len(selected) < cap:
                        selected.append(raw_line.removesuffix("\n"))
                    elif limit is not None:
                        break
        except FileNotFoundError as exc:
            raise RequestError.resource_not_found(str(file_path)) from exc
        except PermissionError as exc:
            raise RequestError.invalid_params(
                {"path": path, "reason": str(exc)}
            ) from exc

        truncated = (
            limit is None
            and self._max_read_lines is not None
            and total > self._max_read_lines
        )
        content = "\n".join(selected)
        if truncated and self._max_read_lines is not None:
            content += (
                f"\n\n[File truncated: showing {self._max_read_lines} of {total} lines."
                " Use line and limit parameters to paginate.]"
            )
        if self._recorder:
            self._recorder.add_file_operation("read", path, line=line, limit=limit)
        return acp_schema.ReadTextFileResponse(content=content)

    # Terminal support is not advertised (ClientCapabilities(terminal=False));
    # these stubs satisfy the static `Client` protocol and reject RPCs explicitly.
    async def create_terminal(
        self,
        session_id: str,
        command: str,
        args: list[str] | None = None,
        env: list[acp_schema.EnvVariable] | None = None,
        cwd: str | None = None,
        output_byte_limit: int | None = None,
        **kwargs: object,
    ) -> acp_schema.CreateTerminalResponse:
        raise RequestError.method_not_found("terminal/create")

    async def terminal_output(
        self, session_id: str, terminal_id: str, **kwargs: object
    ) -> acp_schema.TerminalOutputResponse:
        raise RequestError.method_not_found("terminal/output")

    async def release_terminal(
        self, session_id: str, terminal_id: str, **kwargs: object
    ) -> acp_schema.ReleaseTerminalResponse | None:
        raise RequestError.method_not_found("terminal/release")

    async def wait_for_terminal_exit(
        self, session_id: str, terminal_id: str, **kwargs: object
    ) -> acp_schema.WaitForTerminalExitResponse:
        raise RequestError.method_not_found("terminal/wait_for_exit")

    async def kill_terminal(
        self, session_id: str, terminal_id: str, **kwargs: object
    ) -> acp_schema.KillTerminalResponse | None:
        raise RequestError.method_not_found("terminal/kill")

    async def create_elicitation(
        self, message: str, mode: acp_schema.ElicitationMode, **kwargs: object
    ) -> acp_schema.CreateElicitationResponse:
        if not self._enable_elicitation:
            return acp_schema.DeclineElicitationResponse(action="decline")

        # URL mode is not supported by this CLI client
        if not isinstance(
            mode,
            acp_schema.ElicitationFormSessionMode
            | acp_schema.ElicitationFormRequestMode,
        ):
            return acp_schema.DeclineElicitationResponse(action="decline")
        requested_schema = mode.requested_schema

        if self._silent:
            return acp_schema.DeclineElicitationResponse(action="decline")

        from .elicitation import render_form

        result = render_form(
            message=message,
            schema=requested_schema,
            auto_accept=self._auto_approve,
        )
        if result is None:
            return acp_schema.DeclineElicitationResponse(action="decline")
        return acp_schema.AcceptElicitationResponse(action="accept", content=result)

    async def complete_elicitation(self, elicitation_id: str, **kwargs: object) -> None:
        pass

    # MCP-over-ACP is an unstable extension this client does not opt into.
    # Even when `use_unstable_protocol=True` is enabled for elicitation, this
    # handler explicitly rejects `mcp/message` with method_not_found while
    # satisfying the static `Client` protocol for `AgentClient`/`CachingClient`.
    async def mcp_message(
        self,
        server_id: str,
        request_id: str,
        method: str,
        params: dict[str, Any] | None = None,
        session_id: str | None = None,
        tool_call_id: str | None = None,
        **kwargs: object,
    ) -> acp_schema.MessageMcpResponse:
        raise RequestError.method_not_found("mcp/message")

    async def auth_status_update(
        self,
        state: str,
        accounts: list[acp_schema.AuthAccount] | None = None,
        **kwargs: object,
    ) -> None:
        pass

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise RequestError.method_not_found(method)

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        pass


def validate_config_option_value(
    agent_binary: str,
    config_id: str,
    raw_value: str | bool,
    known_options: Sequence[Mapping[str, Any]] | None,
) -> str | bool:
    """Validate and coerce a config option value against advertised options."""
    known_by_id = {
        str(opt["id"]): opt
        for opt in (known_options or [])
        if isinstance(opt, Mapping) and opt.get("id")
    }
    if not known_by_id:
        return raw_value

    option = known_by_id.get(config_id)
    if option is None:
        matches = difflib.get_close_matches(
            config_id, list(known_by_id), n=1, cutoff=0.5
        )
        if matches:
            message = (
                f"Config option '{config_id}' is not recognized for agent"
                f" '{agent_binary}'. Did you mean '{matches[0]}'?"
            )
        else:
            message = (
                f"Config option '{config_id}' is not recognized for agent"
                f" '{agent_binary}'. Available options:"
                f" {', '.join(known_by_id)}"
            )
        raise ValueError(message)

    option_type = option.get("type")
    if option_type == "boolean":
        if isinstance(raw_value, bool):
            return raw_value
        if isinstance(raw_value, str) and raw_value.lower() in ("true", "false"):
            return raw_value.lower() == "true"
        raise ValueError(
            f"Boolean option '{config_id}' expects 'true' or 'false',"
            f" got '{raw_value}'."
        )

    if option_type == "select":
        coerced = (
            "true"
            if raw_value is True
            else "false"
            if raw_value is False
            else str(raw_value)
        )
        raw_options = option.get("options")
        allowed_values: list[str] = []
        if isinstance(raw_options, Sequence) and not isinstance(
            raw_options, (str, bytes)
        ):
            allowed_values = [
                str(opt.get("id"))
                for opt in raw_options
                if isinstance(opt, Mapping) and opt.get("id")
            ]
        if allowed_values and coerced not in allowed_values:
            matches = difflib.get_close_matches(
                coerced, allowed_values, n=1, cutoff=0.5
            )
            if matches:
                message = (
                    f"Config option '{config_id}' value '{coerced}' is not"
                    f" recognized for agent '{agent_binary}'. Did you mean"
                    f" '{matches[0]}'?"
                )
            else:
                message = (
                    f"Config option '{config_id}' value '{coerced}' is not"
                    f" recognized for agent '{agent_binary}'. Available values:"
                    f" {', '.join(allowed_values)}"
                )
            raise ValueError(message)
        return coerced

    return raw_value


class ACPAgent:
    """Concrete agent that spawns an ACP-protocol subprocess and communicates via ClientSideConnection."""

    def __init__(
        self,
        project_root: Path,
        agent_binary: str = "opencode",
        session_name: str = "default",
        auto_approve: bool = False,
        verbose: bool = False,
        read_only: bool = False,
        silent: bool = False,
        transcript_recorder: TranscriptRecorder | None = None,
        permission_hooks: list[HookDefinition] | None = None,
        max_read_lines: int | None = 2000,
        additional_directories: Sequence[Path] | None = None,
        mcp_servers: Sequence[McpServer] | None = None,
        tool_call_hooks: list[HookDefinition] | None = None,
        enable_compaction: bool = True,
        on_compaction: Callable[[CompactionEvent], None] | None = None,
        read_only_delegate_execute: bool = False,
        enable_elicitation: bool = True,
        permission_mode: PermissionMode | None = None,
        non_interactive_permissions: NonInteractivePermissions = "deny",
        enable_fs: bool = True,
        output_format: OutputFormat = "text",
        json_strict: bool = False,
        suppress_reads: bool = False,
        stream_observer: Callable[[StreamEvent], None] | None = None,
        command: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        cleanup_callbacks: Sequence[Callable[[], Awaitable[None] | None]] | None = None,
        cleanup_paths: Sequence[Path] | None = None,
        masked_paths: Sequence[Path] | None = None,
        sandbox: SandboxConfig | SandboxOverride | None = None,
    ) -> None:
        if command is not None and len(command) == 0:
            raise ValueError("command must not be empty")
        _validate_max_read_lines(max_read_lines)
        self._non_interactive_permissions = non_interactive_permissions
        self._output_format = output_format
        self._json_strict = json_strict
        self._suppress_reads = suppress_reads
        self._stream_observer = stream_observer
        self.project_root_path = project_root
        self.agent_binary = agent_binary
        self.session_name = session_name
        self._auto_approve = auto_approve
        self._permission_mode = permission_mode
        self._verbose = verbose
        self._read_only = read_only
        self._read_only_delegate_execute = read_only_delegate_execute
        self._enable_elicitation = enable_elicitation
        self._enable_fs = enable_fs
        self._silent = silent
        self._transcript_recorder = transcript_recorder
        self._permission_hooks = permission_hooks or []
        self._tool_call_hooks = tool_call_hooks or []
        self._max_read_lines = max_read_lines
        self._additional_directories = tuple(
            dict.fromkeys(
                directory.resolve() for directory in (additional_directories or ())
            )
        )
        self._mcp_servers = tuple(mcp_servers or ())
        self._enable_compaction = enable_compaction
        self._on_compaction = on_compaction
        self._compaction_events: list[CompactionEvent] = []
        self._command = tuple(command) if command is not None else None
        self._env = dict(env) if env is not None else None
        self._cleanup_callbacks = tuple(cleanup_callbacks or ())
        self._cleanup_paths = tuple(cleanup_paths or ())
        self._masked_paths = tuple(
            dict.fromkeys(
                (project_root / masked).resolve() for masked in (masked_paths or ())
            )
        )
        self._sandbox = sandbox

        self._conn: ClientSideConnection | None = None
        self._client: AgentClient | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._transport_ctx: AbstractAsyncContextManager | None = None
        self._session_id: str | None = None
        self._initialize_response: acp_schema.InitializeResponse | None = None
        self._model_uses_config_option: bool | None = None
        self._supports_delete: bool = False
        self._supports_close: bool = False
        self._supports_list_sessions: bool = False
        self._supports_session_title: bool = False

    @property
    def _show_chrome(self) -> bool:
        return not self._silent and self._output_format == "text"

    @property
    def permission_stats(self) -> PermissionStats:
        """Return permission counts for the most recent prompt turn."""
        if self._client is None:
            return PermissionStats()
        return self._client.permission_stats

    def _print_warning(self, message: str) -> None:
        if self._silent:
            return
        if self._output_format == "json":
            if self._json_strict:
                return
            console = _err_console
        else:
            console = _err_console if self._output_format == "quiet" else _console
        safe_message = escape(_sanitize_terminal_text(message))
        console.print(f"[yellow]Warning: {safe_message}[/yellow]")

    @property
    def initialize_response(self) -> acp_schema.InitializeResponse | None:
        """Return the most recent ``initialize`` response, if any."""
        return self._initialize_response

    @property
    def compaction_events(self) -> tuple[CompactionEvent, ...]:
        """Return the compaction events observed during the current session."""
        return tuple(self._compaction_events)

    def _handle_compaction_event(self, event: SessionEvent) -> None:
        """Record compaction events and forward them to the optional callback."""
        if not isinstance(event, CompactionUpdateEvent | CompactionSummaryChunkEvent):
            return
        self._compaction_events.append(event)
        if self._on_compaction is not None:
            self._on_compaction(event)

    async def start(
        self,
        target: str | None = None,
        *,
        load_existing: bool = True,
        create_if_missing: bool = True,
        fork_from: str | None = None,
        model_override: str | None = None,
        mode_override: str | None = None,
        config_overrides: Mapping[str, str | bool] | None = None,
    ) -> None:
        try:
            if fork_from is not None:
                if target is not None:
                    raise ValueError("Cannot specify both 'target' and 'fork_from'.")
                if not fork_from.strip():
                    raise ValueError("fork_from must be a non-empty session ID.")
            if not self._silent:
                reset_state(
                    output_format=self._output_format,
                    json_strict=self._json_strict,
                    suppress_reads=self._suppress_reads,
                )
            self._compaction_events = []
            capabilities = acp_schema.ClientCapabilities(
                fs=acp_schema.FileSystemCapabilities(
                    read_text_file=self._enable_fs,
                    write_text_file=self._enable_fs and not self._read_only,
                ),
                elicitation=(
                    acp_schema.ElicitationCapabilities(
                        form=acp_schema.ElicitationFormCapabilities(),
                    )
                    if self._enable_elicitation
                    else None
                ),
                session=acp_schema.ClientSessionCapabilities(
                    config_options=acp_schema.SessionConfigOptionsCapabilities(
                        boolean=acp_schema.BooleanConfigOptionCapabilities()
                    ),
                    compaction=(
                        acp_schema.CompactionCapabilities()
                        if self._enable_compaction
                        else None
                    ),
                ),
                terminal=False,
                plan=acp_schema.PlanCapabilities(),
                field_meta={},
            )

            if self._command is not None:
                cmd = list(self._command)
                env = dict(self._env) if self._env is not None else None
                if isinstance(self._sandbox, SandboxConfig):
                    effective_sandbox = self._sandbox
                elif isinstance(self._sandbox, SandboxOverride):
                    effective_sandbox = resolve_agent_sandbox(
                        self.agent_binary, override=self._sandbox
                    )
                else:
                    effective_sandbox = SandboxConfig()
            else:
                cmd, resolved_env = resolve_agent_spawn(self.agent_binary)
                env = dict(self._env) if self._env is not None else resolved_env
                effective_sandbox = resolve_agent_sandbox(
                    self.agent_binary, override=self._sandbox
                )

            effective_masked_paths = self._masked_paths
            if effective_sandbox.backend != "none":
                sandbox_context = SandboxContext(
                    workspace=self.project_root_path,
                    read_only_workspace=self._read_only,
                    additional_directories=self._additional_directories,
                    agent_name=self.agent_binary,
                    env=env,
                )
                wrapped = wrap_command(cmd, effective_sandbox, sandbox_context)
                self._cleanup_paths = (*self._cleanup_paths, *wrapped.cleanup_paths)
                cmd = list(wrapped.command)
                if wrapped.extra_env:
                    merged_env = dict(os.environ) if env is None else dict(env)
                    merged_env.update(wrapped.extra_env)
                    env = merged_env
                sandbox_masked = resolve_effective_masked_paths(
                    effective_sandbox,
                    self.project_root_path.resolve(),
                    env=env,
                )
                effective_masked_paths = tuple(
                    dict.fromkeys((*self._masked_paths, *sandbox_masked))
                )

            client = AgentClient(
                auto_approve=self._auto_approve,
                permission_mode=self._permission_mode,
                non_interactive_permissions=self._non_interactive_permissions,
                read_only=self._read_only,
                silent=self._silent,
                recorder=self._transcript_recorder,
                agent_binary=self.agent_binary,
                permission_hooks=self._permission_hooks,
                project_root=self.project_root_path,
                max_read_lines=self._max_read_lines,
                additional_directories=self._additional_directories,
                tool_call_hooks=self._tool_call_hooks,
                verbose=self._verbose,
                extra_observers=(self._handle_compaction_event,),
                read_only_delegate_execute=self._read_only_delegate_execute,
                enable_elicitation=self._enable_elicitation,
                enable_fs=self._enable_fs,
                output_format=self._output_format,
                json_strict=self._json_strict,
                masked_paths=effective_masked_paths,
            )
            self._client = client

            self._transport_ctx = spawn_stdio_transport(
                cmd[0],
                *cmd[1:],
                env=env,
                cwd=str(self.project_root_path.absolute()),
                stderr=asyncio.subprocess.DEVNULL,
            )
            reader, writer, self._process = await self._transport_ctx.__aenter__()  # type: ignore[func-returns-value]

            await self._initialize_session(
                client,
                reader,
                writer,
                capabilities,
                target=target,
                load_existing=load_existing,
                create_if_missing=create_if_missing,
                fork_from=fork_from,
                model_override=model_override,
                mode_override=mode_override,
                config_overrides=config_overrides,
            )
        except BaseException:
            await self.stop()
            raise

    async def _initialize_session(
        self,
        client: AgentClient,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        capabilities: acp_schema.ClientCapabilities,
        *,
        target: str | None,
        load_existing: bool,
        create_if_missing: bool,
        fork_from: str | None,
        model_override: str | None,
        mode_override: str | None,
        config_overrides: Mapping[str, str | bool] | None = None,
    ) -> None:
        """Initialize the spawned connection and establish the session.

        When ``create_if_missing`` is ``False`` and no existing session can be
        restored, the session id stays ``None`` instead of creating a new
        session, so callers can operate on existing sessions only.

        Any exception propagates to :meth:`start`, which tears down the
        subprocess and transport exactly once.
        """
        self._conn = ClientSideConnection(
            client,
            writer,
            reader,
            use_unstable_protocol=self._enable_elicitation,
        )

        if self._output_format == "json" and not self._silent:
            observer = (
                _SuppressingJsonStreamObserver()
                if self._suppress_reads
                else _json_stream_observer
            )
            self._conn._conn.add_observer(observer)

        if self._verbose and not (self._output_format == "json" and self._json_strict):
            verbose_console = (
                _err_console if self._output_format != "text" else _console
            )
            self._conn._conn.add_observer(
                partial(_verbose_stream_observer, console=verbose_console)
            )

        if self._stream_observer is not None:
            self._conn._conn.add_observer(self._stream_observer)

        cwd = str(self.project_root_path.absolute())
        self._initialize_response = None
        self._supports_delete = False
        self._supports_close = False
        self._supports_list_sessions = False
        self._supports_session_title = False
        init_resp = await self._conn.initialize(
            protocol_version=PROTOCOL_VERSION,
            client_capabilities=capabilities,
            client_info=acp_schema.Implementation(
                name="acpterm",
                title="ACP Terminal Client",
                version="0.1.0",
            ),
        )
        self._initialize_response = init_resp
        self._supports_delete = _supports_delete_session(init_resp)
        self._supports_close = _supports_close_session(init_resp)
        self._supports_list_sessions = _supports_list_sessions(init_resp)
        self._supports_session_title = _supports_session_title(init_resp)

        additional_kwargs: dict[str, Any] = {}
        if self._additional_directories:
            if _supports_additional_directories(init_resp):
                additional_kwargs["additional_directories"] = [
                    str(directory) for directory in self._additional_directories
                ]
            else:
                message = (
                    f"Agent '{self.agent_binary}' does not support "
                    "additionalDirectories; ignoring --add-dir paths."
                )
                logger.warning(message)
                self._print_warning(message)

        mcp_list = list(self._mcp_servers)
        session_resp = None
        if fork_from is not None:
            if not _supports_fork(init_resp):
                raise RuntimeError(
                    f"Agent '{self.agent_binary}' does not support session/fork."
                )
            try:
                session_resp = await self._conn.fork_session(
                    session_id=fork_from, cwd=cwd, **additional_kwargs
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to fork session '{fork_from}': {exc}"
                ) from exc
            self._session_id = session_resp.session_id
        else:
            if target is None and load_existing:
                saved_session_id = get_saved_session(
                    self.agent_binary, cwd, self.session_name
                )
                if saved_session_id:
                    target = saved_session_id

            stale_session = False
            if target:
                if _supports_resume(init_resp):
                    restore = "resume"
                elif _supports_load_session(init_resp):
                    restore = "load"
                else:
                    restore = None

                if restore is None:
                    if not create_if_missing:
                        # Callers that only want to act on an existing session
                        # (e.g. `sessions close`) must not spawn a replacement.
                        logger.debug(
                            "Agent '%s' cannot restore session '%s'; not creating a new session",
                            self.agent_binary,
                            target,
                        )
                        self._session_id = None
                        return
                    # The agent cannot restore saved sessions, so forget the stale
                    # entry instead of calling an unsupported optional method.
                    from . import session_store

                    session_store.remove(self.agent_binary, cwd, self.session_name)
                    target = None
                else:
                    try:
                        if restore == "resume":
                            session_resp = await self._conn.resume_session(
                                session_id=target,
                                cwd=cwd,
                                mcp_servers=mcp_list or None,
                                **additional_kwargs,
                            )
                        else:
                            session_resp = await self._conn.load_session(
                                cwd=cwd,
                                session_id=target,
                                mcp_servers=mcp_list or None,
                                **additional_kwargs,
                            )
                        self._session_id = target
                    except RequestError as e:
                        if not create_if_missing:
                            logger.debug(
                                "Could not %s session '%s' (%s); not creating a new session",
                                restore,
                                target,
                                e,
                            )
                            self._session_id = None
                            return
                        logger.warning(
                            "Could not %s session '%s' (%s); starting a new session",
                            restore,
                            target,
                            e,
                        )
                        self._print_warning(
                            f"Could not resume session '{target}' ({e}). Starting a new session..."
                        )
                        target = None
                        session_resp = None
                        stale_session = True

            if session_resp is None:
                if not create_if_missing:
                    self._session_id = None
                    return
                session_resp = await self._conn.new_session(
                    cwd=cwd, mcp_servers=mcp_list, **additional_kwargs
                )
                self._session_id = session_resp.session_id if session_resp else None
                if stale_session:
                    # Only forget the saved mapping once a replacement session
                    # exists, so a failed fallback leaves it intact for retry.
                    from . import session_store

                    session_store.remove(self.agent_binary, cwd, self.session_name)

        self._model_uses_config_option = (
            _has_model_config_option(session_resp) if session_resp is not None else None
        )

        if not self._silent and session_resp:
            display_initial_session_info(session_resp)

        # Store updated config options & modes in cache automatically
        if session_resp:
            from . import agent_cache

            co = session_resp.config_options
            modes = session_resp.modes
            with contextlib.suppress(Exception):
                agent_cache.store(self.agent_binary, config_options=co, modes=modes)

        # Apply model override or config-defined default model if set
        from . import agent_cache
        from .config import Config

        is_explicit_model = bool(model_override)
        model_to_set = model_override
        if not model_to_set:
            with contextlib.suppress(Exception):
                config = Config.load()
                model_to_set = config.get_default_model(self.agent_binary)

        if model_to_set:
            valid_models: list[str] = []
            co_opts = agent_cache.get_config_options(self.agent_binary) or []
            for opt in co_opts:
                if opt.get("id") == "model":
                    valid_models = [
                        o["id"] for o in opt.get("options", []) if o.get("id")
                    ]

            if valid_models and model_to_set not in valid_models:
                matches = difflib.get_close_matches(
                    model_to_set, valid_models, n=1, cutoff=0.5
                )
                if matches:
                    message = (
                        f"Model '{model_to_set}' is not recognized for agent"
                        f" '{self.agent_binary}'. Did you mean '{matches[0]}'?"
                    )
                else:
                    message = (
                        f"Model '{model_to_set}' is not recognized for agent"
                        f" '{self.agent_binary}'. Available models:"
                        f" {', '.join(valid_models)}"
                    )
                if is_explicit_model:
                    raise ValueError(message)
                self._print_warning(message)
            else:
                try:
                    await self.set_model(model_to_set)
                    if not self._silent:
                        render_session_event(ModelConfigEvent(model=model_to_set))
                except RequestError as e:
                    if is_explicit_model:
                        raise RuntimeError(
                            f"Failed to set model '{model_to_set}': {e}"
                        ) from e
                    # Do not fail start if setting a config default fails
                    self._print_warning(
                        f"Failed to auto-set model '{model_to_set}': {e}"
                    )

        # Apply mode override or config-defined default mode if set
        is_explicit_mode = bool(mode_override)
        mode_to_set = mode_override
        if not mode_to_set:
            with contextlib.suppress(Exception):
                config = Config.load()
                mode_to_set = config.get_default_mode(self.agent_binary)

        if mode_to_set:
            valid_modes: list[str] = []
            available_modes: Sequence[Mapping[str, Any]] = []
            cached_modes = agent_cache.get_modes(self.agent_binary)
            if cached_modes and cached_modes.get("available_modes"):
                available_modes = [
                    mode
                    for mode in cached_modes["available_modes"]
                    if isinstance(mode, Mapping)
                ]
                valid_modes = [
                    m["id"]
                    for m in available_modes
                    if isinstance(m.get("id"), str) and m["id"]
                ]

            resolved_mode = (
                _resolve_mode_id(mode_to_set, available_modes) if valid_modes else None
            )
            if valid_modes and resolved_mode is None:
                matches = difflib.get_close_matches(
                    mode_to_set, valid_modes, n=1, cutoff=0.5
                )
                if matches:
                    message = (
                        f"Mode '{mode_to_set}' is not recognized for agent"
                        f" '{self.agent_binary}'. Did you mean '{matches[0]}'?"
                    )
                else:
                    message = (
                        f"Mode '{mode_to_set}' is not recognized for agent"
                        f" '{self.agent_binary}'. Available modes:"
                        f" {', '.join(valid_modes)}"
                    )
                if is_explicit_mode:
                    raise ValueError(message)
                self._print_warning(message)
            else:
                target_mode = (
                    resolved_mode if resolved_mode is not None else mode_to_set
                )
                try:
                    await self.set_mode(target_mode)
                    if not self._silent:
                        render_session_event(
                            CurrentModeEvent(current_mode_id=target_mode)
                        )
                except RequestError as e:
                    if is_explicit_mode:
                        raise RuntimeError(
                            f"Failed to set mode '{target_mode}': {e}"
                        ) from e
                    # Do not fail start if setting a config default fails
                    self._print_warning(f"Failed to auto-set mode '{target_mode}': {e}")

        # Apply arbitrary config overrides last so they can target any advertised
        # option, including ones that were not explicitly modelled above.
        if config_overrides:
            known_options = agent_cache.get_config_options(self.agent_binary) or []
            for config_id, raw_value in config_overrides.items():
                coerced = validate_config_option_value(
                    self.agent_binary, config_id, raw_value, known_options
                )

                try:
                    await self.set_config_option(config_id, coerced)
                    if not self._silent:
                        if config_id == "model":
                            render_session_event(ModelConfigEvent(model=str(coerced)))
                        else:
                            render_session_event(
                                ConfigOptionsEvent(options=((config_id, coerced),))
                            )
                except RequestError as e:
                    raise RuntimeError(
                        f"Failed to set config option '{config_id}' to '{coerced}': {e}"
                    ) from e

    async def _prompt_with_permission_abort(
        self,
        conn: ClientSideConnection,
        session_id: str,
        blocks: list[Any],
    ) -> acp_schema.PromptResponse:
        """Run the ACP prompt while racing against non-interactive fail aborts."""
        client = self._client
        prompt_task = asyncio.create_task(conn.prompt(session_id, blocks))
        if client is None:
            return await prompt_task
        abort_task = asyncio.create_task(client.permission_abort_event.wait())
        try:
            done, _ = await asyncio.wait(
                {prompt_task, abort_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if prompt_task in done:
                error = client.permission_prompt_error
                if error is not None:
                    with contextlib.suppress(BaseException):
                        prompt_task.result()
                    raise error
                return prompt_task.result()
            with contextlib.suppress(Exception):
                await self.cancel()
            prompt_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await prompt_task
            error = client.permission_prompt_error
            if error is None:
                msg = (
                    "PERMISSION_PROMPT_UNAVAILABLE: permission prompt aborted "
                    "without a recorded failure"
                )
                raise RuntimeError(msg)
            raise error
        finally:
            if not abort_task.done():
                abort_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await abort_task
            if not prompt_task.done():
                prompt_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await prompt_task

    async def send_prompt(
        self, prompt: str, resources: list[Path] | None = None
    ) -> str | None:
        if self._conn is None or self._session_id is None:
            raise RuntimeError("Agent not started")
        if self._client is not None:
            self._client.reset_turn_permissions()

        from acp.schema import (
            AudioContentBlock,
            EmbeddedResourceContentBlock,
            ImageContentBlock,
            ResourceContentBlock,
            TextContentBlock,
        )

        blocks: list[
            TextContentBlock
            | ImageContentBlock
            | AudioContentBlock
            | ResourceContentBlock
            | EmbeddedResourceContentBlock
        ] = [TextContentBlock(text=prompt)]
        if resources:
            for r_path in resources:
                blocks.append(
                    ResourceContentBlock(
                        name=r_path.name,
                        uri=f"file://{r_path.absolute()}",
                        size=r_path.stat().st_size if r_path.exists() else None,
                    )
                )

        try:
            resp = await self._prompt_with_permission_abort(
                self._conn,
                self._session_id,
                list(blocks),
            )
            stop_reason = str(resp.stop_reason)
            usage = _extract_usage_tokens(resp.usage)
            format_stop_reason(stop_reason, usage=usage)
            if self._transcript_recorder:
                self._transcript_recorder.set_stop_reason(stop_reason)
                if usage:
                    self._transcript_recorder.set_usage(usage)
            return stop_reason
        finally:
            flush_output()

    async def cancel(self) -> bool:
        if self._conn is None or self._session_id is None:
            return False
        await self._conn.cancel(session_id=self._session_id)
        return True

    async def set_config_option(
        self, config_id: str, value: str | bool
    ) -> acp_schema.SetSessionConfigOptionResponse | None:
        """Set a session config option and refresh the cached options."""
        conn = self._conn
        session_id = self._session_id
        if conn is None or session_id is None:
            raise RuntimeError("Agent not started")
        resp = await conn.set_config_option(
            config_id=config_id, session_id=session_id, value=value
        )
        if resp is not None and resp.config_options is not None:
            from . import agent_cache

            with contextlib.suppress(Exception):
                agent_cache.store(self.agent_binary, config_options=resp.config_options)
        return resp

    async def set_mode(self, mode_id: str) -> str | None:
        if self._conn is None or self._session_id is None:
            raise RuntimeError("Agent not started")
        resp = await self._conn.set_session_mode(
            session_id=self._session_id, mode_id=mode_id
        )
        return mode_id if resp else None

    async def set_model(self, model_id: str) -> None:
        conn = self._conn
        session_id = self._session_id
        if conn is None or session_id is None:
            raise RuntimeError("Agent not started")

        async def via_config_option() -> None:
            await conn.set_config_option(
                config_id="model",
                session_id=session_id,
                value=model_id,
            )

        async def via_set_model() -> None:
            # agent-client-protocol 1.0.0 lacks set_session_model(); this raw
            # request is the extension supported by opencode v1.2.24+.
            # TODO: replace with conn.set_session_model() when the SDK ships it.
            await conn._conn.send_request(
                "session/set_model",
                {"sessionId": session_id, "modelId": model_id},
            )

        if self._model_uses_config_option is False:
            primary, primary_name = via_set_model, "session/set_model"
            alternate, alternate_name = via_config_option, "session/set_config_option"
        else:
            primary, primary_name = via_config_option, "session/set_config_option"
            alternate, alternate_name = via_set_model, "session/set_model"

        try:
            await primary()
        except RequestError as exc:
            if not _is_method_not_found(exc):
                raise
            logger.warning(
                "%s is unavailable; falling back to %s", primary_name, alternate_name
            )
            if self._show_chrome:
                _console.print(
                    f"[dim]\\[model][/dim] {primary_name} unavailable; "
                    f"using {alternate_name}"
                )
            try:
                await alternate()
            except Exception:
                logger.warning(
                    "Model selection failed via both %s and %s",
                    primary_name,
                    alternate_name,
                )
                raise

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def supports_delete_session(self) -> bool:
        """Return whether the current agent connection supports ``session/delete``."""
        return self._supports_delete

    @property
    def supports_close_session(self) -> bool:
        """Return whether the current agent connection supports ``session/close``."""
        return self._supports_close

    @property
    def supports_list_sessions(self) -> bool:
        """Return whether the current agent connection supports ``session/list``."""
        return self._supports_list_sessions

    async def list_sessions(
        self,
        *,
        cwd: str | None = None,
        cursor: str | None = None,
    ) -> acp_schema.ListSessionsResponse | None:
        """List sessions on the agent when it advertises ``session/list``.

        Returns ``None`` when the agent is not connected, does not advertise
        support, or reports ``Method not found`` so callers can fall back to
        local records. Other request and transport errors propagate.
        """
        conn = self._conn
        if conn is None or not self._supports_list_sessions:
            return None
        try:
            return await conn.list_sessions(cwd=cwd, cursor=cursor)
        except RequestError as exc:
            if not _is_method_not_found(exc):
                raise
            logger.debug("session/list is not implemented by the agent: %s", exc)
            return None

    @property
    def supports_session_title(self) -> bool:
        """Return whether the agent supports ``session/set_title``."""
        return self._supports_session_title

    async def set_session_title(self, title: str) -> bool:
        """Set the active session's title when the agent advertises support.

        Args:
            title: The requested title. Surrounding whitespace is removed before
                sending.

        Returns:
            ``True`` when the agent accepted the title, otherwise ``False``.
            Unsupported agents, missing sessions, blank titles, and RPC failures
            are treated as no-ops so callers can always attempt a retitle.
        """
        if not isinstance(title, str):
            raise TypeError("title must be a string.")
        stripped_title = title.strip()
        if (
            not stripped_title
            or self._conn is None
            or not self._session_id
            or not self._session_id.strip()
            or not self._supports_session_title
        ):
            return False

        try:
            await self._conn.set_session_title(
                session_id=self._session_id, title=stripped_title
            )
        except RequestError as exc:
            logger.debug("session/set_title failed: %s", exc)
            return False
        except Exception as exc:
            logger.debug("session/set_title transport error: %s", exc)
            return False
        return True

    async def close_session(self) -> bool:
        """Close the active session when the agent advertises support.

        Returns:
            ``True`` when the agent closed the session, otherwise ``False``.
            Unsupported agents, missing connections, blank ids, and RPC
            failures are treated as no-ops so callers can always run cleanup.
        """
        if (
            self._conn is None
            or not self._session_id
            or not self._session_id.strip()
            or not self._supports_close
        ):
            return False

        closing_session_id = self._session_id
        try:
            await self._conn.close_session(session_id=closing_session_id)
        except RequestError as exc:
            logger.debug("session/close failed for '%s': %s", closing_session_id, exc)
            return False
        except Exception as exc:
            logger.debug(
                "session/close transport error for '%s': %s",
                closing_session_id,
                exc,
            )
            return False

        if self._client is not None:
            self._client.clear_tool_call_cache(closing_session_id)
        self._session_id = None
        return True

    async def delete_session(self, session_id: str | None = None) -> bool:
        """Delete a session on the agent when the agent advertises support.

        Args:
            session_id: Session to delete. Defaults to the active session.

        Returns:
            ``True`` when the agent deleted the session, otherwise ``False``.
            Unsupported agents, missing connections, blank ids, and RPC
            failures are treated as no-ops so callers can always run cleanup.
        """
        target_id = session_id if session_id is not None else self._session_id
        if (
            self._conn is None
            or not target_id
            or not target_id.strip()
            or not self._supports_delete
        ):
            return False

        try:
            await self._conn.delete_session(session_id=target_id)
        except RequestError as exc:
            logger.debug("session/delete failed for '%s': %s", target_id, exc)
            return False
        except Exception as exc:
            logger.debug("session/delete transport error for '%s': %s", target_id, exc)
            return False

        if self._client is not None:
            self._client.clear_tool_call_cache(target_id)
        if target_id == self._session_id:
            self._session_id = None
        return True

    async def stop(self) -> None:
        # Terminate the subprocess first so the receive loop exits
        # cleanly before we close the connection and its message queue.
        if self._process is not None:
            with contextlib.suppress(Exception):
                self._process.terminate()
                try:
                    await asyncio.wait_for(self._process.wait(), timeout=5.0)
                except TimeoutError:
                    # terminate() was ignored; kill() is the last chance to
                    # avoid leaving an orphaned subprocess behind.
                    self._process.kill()
                    try:
                        await asyncio.wait_for(self._process.wait(), timeout=5.0)
                    except TimeoutError:
                        logger.warning(
                            "Agent subprocess pid=%s did not exit after kill()",
                            self._process.pid,
                        )
        if self._conn:
            with contextlib.suppress(Exception):
                await self._conn.close()
            self._conn = None
        if self._transport_ctx:
            with contextlib.suppress(Exception):
                await self._transport_ctx.__aexit__(None, None, None)
            self._transport_ctx = None
        self._process = None
        self._session_id = None
        self._initialize_response = None
        self._supports_delete = False
        self._supports_close = False
        self._supports_list_sessions = False
        self._supports_session_title = False
        if self._client is not None:
            self._client.clear_tool_call_cache()
            self._client = None
        await self._run_cleanup()

    async def _run_cleanup(self) -> None:
        """Run cleanup callbacks and path removals once, in registration order."""
        callbacks = self._cleanup_callbacks
        paths = self._cleanup_paths
        self._cleanup_callbacks = ()
        self._cleanup_paths = ()
        for callback in callbacks:
            try:
                result = callback()
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                logger.warning("Cleanup callback failed: %s", exc)
        for path in paths:
            try:
                if path.is_symlink() or not path.is_dir():
                    path.unlink(missing_ok=True)
                else:
                    shutil.rmtree(path)
            except FileNotFoundError:
                continue
            except OSError as exc:
                logger.warning("Cleanup path removal failed for %s: %s", path, exc)
