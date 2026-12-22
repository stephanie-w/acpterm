"""Normalized session update events.

This module owns the boundary between ACP wire schemas and the rest of the
application. ``normalize_session_update`` casts a raw ``SessionUpdate`` into a
typed, immutable event; terminal rendering, transcript recording, and command
caching are observers of that single normalized stream and never need to know
about ACP schema classes.

Dependency direction: ``session_events`` imports only ``acp.schema`` and the
standard library, so it stays strictly below ``output``, ``transcript``, and
``acp_agent`` in the module graph.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import difflib
import json
import re
from typing import cast

from acp import schema as acp_schema


CONTENT_TRUNCATE_LEN = 300
DIFF_MAX_LINES = 50
_UTF8_ENCODE_CHUNK_SIZE = 64 * 1024
_LINE_BREAK_RE = re.compile(r"\r\n|[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]")

SessionUpdate = (
    acp_schema.UserMessageChunk
    | acp_schema.AgentMessageChunk
    | acp_schema.AgentThoughtChunk
    | acp_schema.ToolCallStart
    | acp_schema.ToolCallProgress
    | acp_schema.AgentPlanUpdate
    | acp_schema.AgentPlanContentUpdate
    | acp_schema.AgentPlanRemovedUpdate
    | acp_schema.AvailableCommandsUpdate
    | acp_schema.CurrentModeUpdate
    | acp_schema.ConfigOptionUpdate
    | acp_schema.SessionInfoUpdate
    | acp_schema.UsageUpdate
    | acp_schema.SessionUpdateNotice
    | acp_schema.SessionUpdateCompactionUpdate
    | acp_schema.SessionUpdateCompactionSummaryChunk
    | acp_schema.SessionUpdatePromptSuggestionsUpdate
    | acp_schema.SessionUpdateCursorUpdate
    | acp_schema.SessionUpdateSubagentUpdate
    | acp_schema.SessionUpdateSessionMessage
    | acp_schema.SessionUpdateSessionMessageChunk
)

ToolContentBlock = (
    acp_schema.ContentToolCallContent
    | acp_schema.FileEditToolCallContent
    | acp_schema.TerminalToolCallContent
    | acp_schema.ToolCallContentSession
)


@dataclass(frozen=True, slots=True)
class FileOperation:
    """A file-system operation extracted from a tool call diff block."""

    operation: str
    path: str


@dataclass(frozen=True, slots=True)
class ContentStats:
    """Pre-truncation line and byte size metrics for tool content."""

    line_count: int
    byte_size: int


_READ_LIKE_KINDS = frozenset({"read"})
_READ_LIKE_TITLE_VERBS = ("read", "cat", "open", "view")


def is_read_like_tool(kind: str | None, title: str | None = None) -> bool:
    """Return whether a tool call should be treated as read-like.

    Explicit non-read kinds always win; title heuristics apply only when the
    kind is omitted, empty, or ``"other"``, and require a complete-word leading
    verb so titles such as ``README.md`` or ``OpenAPI`` do not match.
    """
    if isinstance(kind, str) and kind:
        folded = kind.casefold()
        if folded in _READ_LIKE_KINDS:
            return True
        if folded != "other":
            return False
    if not title:
        return False
    stripped = title.lstrip()
    lowered = stripped.casefold()
    for verb in _READ_LIKE_TITLE_VERBS:
        if not lowered.startswith(verb):
            continue
        index = len(verb)
        if index == len(stripped):
            return True
        next_char = stripped[index]
        if next_char.isspace() or next_char in "_-/:":
            return True
        if (
            next_char.isupper()
            and index + 1 < len(stripped)
            and stripped[index + 1].islower()
        ):
            return True
    return False


@dataclass(frozen=True, slots=True)
class ThoughtChunkEvent:
    """A streamed chunk of the agent's reasoning."""

    message_id: str | None
    text: str


@dataclass(frozen=True, slots=True)
class MessageChunkEvent:
    """A streamed chunk of the agent's visible response."""

    message_id: str | None
    text: str


@dataclass(frozen=True, slots=True)
class ToolCallStartEvent:
    """The agent announced a new tool call."""

    tool_call_id: str
    title: str
    kind: str | None
    status: str | None
    name: str | None
    raw_input: object
    content_text: str | None = None
    diff_operations: tuple[FileOperation, ...] = ()
    content_stats: ContentStats | None = None


@dataclass(frozen=True, slots=True)
class ToolCallProgressEvent:
    """A progress update for an existing tool call."""

    tool_call_id: str
    title: str | None
    kind: str | None
    status: str | None
    name: str | None
    content_text: str | None
    raw_input: object
    raw_output: object
    diff_operations: tuple[FileOperation, ...]
    content_stats: ContentStats | None = None


@dataclass(frozen=True, slots=True)
class UsageEvent:
    """A context-window usage update."""

    used: int | None
    size: int | None
    cost: acp_schema.Cost | None


@dataclass(frozen=True, slots=True)
class CurrentModeEvent:
    """The agent switched session mode."""

    current_mode_id: str | None


@dataclass(frozen=True, slots=True)
class ModelConfigEvent:
    """The model reported by the session config options."""

    model: str | None


@dataclass(frozen=True, slots=True)
class ConfigOptionsEvent:
    """Updated values for one or more session config options."""

    options: tuple[tuple[str, str | bool], ...]


@dataclass(frozen=True, slots=True)
class PlanEvent:
    """A full snapshot of the agent's plan."""

    entries: tuple[acp_schema.PlanEntry, ...]


@dataclass(frozen=True, slots=True)
class AvailableCommandsEvent:
    """The agent advertised its available slash commands."""

    commands: list[acp_schema.AvailableCommand]


@dataclass(frozen=True, slots=True)
class CompactionUpdateEvent:
    """A lifecycle update for an agent-initiated context compaction."""

    compaction_id: str
    status: str
    summary_text: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class CompactionSummaryChunkEvent:
    """A streamed chunk appended to a compaction's summary."""

    compaction_id: str
    text: str


type CompactionEvent = CompactionUpdateEvent | CompactionSummaryChunkEvent

type SessionEvent = (
    ThoughtChunkEvent
    | MessageChunkEvent
    | ToolCallStartEvent
    | ToolCallProgressEvent
    | UsageEvent
    | CurrentModeEvent
    | ModelConfigEvent
    | ConfigOptionsEvent
    | PlanEvent
    | AvailableCommandsEvent
    | CompactionUpdateEvent
    | CompactionSummaryChunkEvent
)

type SessionEventObserver = Callable[[SessionEvent], None]


def _format_diff(path: str, old_text: str | None, new_text: str) -> str:
    """Render a file edit as a plain-text unified diff.

    ``old_text is None`` marks a new file, matching ACP's ``Diff`` semantics.
    Output is capped so large edits stay readable in terminals and transcripts.
    """
    if old_text is None:
        if not new_text:
            return f"create {path} (empty file)"
        lines = list(
            difflib.unified_diff(
                [],
                new_text.splitlines(),
                fromfile="/dev/null",
                tofile=path,
                lineterm="",
            )
        )
    else:
        if old_text == new_text:
            return f"diff {path} (no changes)"
        lines = list(
            difflib.unified_diff(
                old_text.splitlines(),
                new_text.splitlines(),
                fromfile=path,
                tofile=path,
                lineterm="",
            )
        )
    if len(lines) > DIFF_MAX_LINES:
        remaining = len(lines) - DIFF_MAX_LINES
        lines = [*lines[:DIFF_MAX_LINES], f"... ({remaining} more lines)"]
    return "\n".join(lines)


def _format_diff_object(content: object) -> str:
    """Render a duck-typed v1/v2 diff object that is not an ACP schema class."""
    path = getattr(content, "path", None)
    new_text = getattr(content, "new_text", None)
    if isinstance(path, str) and path and isinstance(new_text, str):
        old_text = getattr(content, "old_text", None)
        if old_text is not None and not isinstance(old_text, str):
            return ""
        return _format_diff(path, old_text, new_text)

    changes = getattr(content, "changes", None)
    if not changes:
        return ""
    lines: list[str] = []
    for change in changes:
        change_path = getattr(change, "path", None)
        if change_path:
            operation = getattr(change, "operation", None) or "modify"
            lines.append(f"{operation} {change_path}")
    return "\n".join(lines)


def _extract_mapping_text(content: Mapping[object, object]) -> str:
    """Extract text from a mapping content block, including diff payloads."""
    has_snake_diff_keys = "path" in content and "new_text" in content
    has_camel_diff_keys = "path" in content and "newText" in content
    if content.get("type") == "diff" or has_snake_diff_keys or has_camel_diff_keys:
        path = content.get("path")
        new_text = content.get("new_text", content.get("newText"))
        old_text = content.get("old_text", content.get("oldText"))
        if not isinstance(path, str) or not path or not isinstance(new_text, str):
            return ""
        if old_text is not None and not isinstance(old_text, str):
            return ""
        return _format_diff(path, old_text, new_text)

    nested = content.get("content")
    if nested is not None:
        return extract_text(nested)
    text_value = content.get("text")
    if text_value is not None:
        return str(text_value)
    return ""


def extract_text(content: object) -> str:
    """Extract plain text from an ACP content block."""
    if isinstance(content, acp_schema.TextContentBlock):
        return content.text or ""
    if isinstance(content, acp_schema.Diff):
        return _format_diff(content.path, content.old_text, content.new_text)
    if isinstance(content, Mapping):
        return _extract_mapping_text(content)
    if getattr(content, "type", None) == "diff":
        return _format_diff_object(content)
    if hasattr(content, "content"):
        return extract_text(content.content)
    text_value = getattr(content, "text", None)
    if text_value is not None:
        return str(text_value)
    return ""


def _utf8_byte_length(text: str) -> int:
    """Return the UTF-8 byte length without allocating a full-size copy."""
    total = 0
    for start in range(0, len(text), _UTF8_ENCODE_CHUNK_SIZE):
        chunk = text[start : start + _UTF8_ENCODE_CHUNK_SIZE]
        total += len(chunk.encode("utf-8", errors="surrogatepass"))
    return total


class _ContentStatsAccumulator:
    """Measure line breaks and bytes incrementally across joined text parts.

    Mirrors ``"\\n".join(parts)`` without retaining the full untruncated body
    or materializing the joined/encoded copies, so a large tool output cannot
    force multiple full-size transient allocations.
    """

    __slots__ = (
        "_break_count",
        "_byte_size",
        "_has_parts",
        "_last_is_break",
        "_last_is_cr",
    )

    def __init__(self) -> None:
        self._break_count = 0
        self._byte_size = 0
        self._has_parts = False
        self._last_is_break = False
        self._last_is_cr = False

    def add_part(self, text: str) -> None:
        """Append one rendered part as ``"\\n".join`` would concatenate it."""
        if self._has_parts:
            self._byte_size += 1
            if self._last_is_cr:
                # The separator completes an existing "\r" into one "\r\n".
                self._last_is_cr = False
            else:
                self._break_count += 1
            self._last_is_break = True
        self._has_parts = True
        if not text:
            return
        self._byte_size += _utf8_byte_length(text)
        last_end = 0
        for match in _LINE_BREAK_RE.finditer(text):
            self._break_count += 1
            last_end = match.end()
        if last_end:
            self._last_is_break = last_end == len(text)
            self._last_is_cr = self._last_is_break and text.endswith("\r")
        else:
            self._last_is_break = False
            self._last_is_cr = False

    def stats(self) -> ContentStats:
        """Return collected stats matching ``str.splitlines`` and UTF-8 bytes."""
        if not self._has_parts:
            return ContentStats(line_count=0, byte_size=0)
        line_count = self._break_count + (0 if self._last_is_break else 1)
        return ContentStats(line_count=line_count, byte_size=self._byte_size)


def format_content_blocks_with_stats(
    content_blocks: list[ToolContentBlock],
    *,
    tool_kind: str | None = None,
) -> tuple[str, ContentStats]:
    """Render ACP tool-call content blocks and measure pre-truncation content.

    ``tool_kind`` controls read-tool truncation; it is passed explicitly so
    formatting has no hidden dependency on terminal rendering state. Stats are
    measured incrementally from the full rendered text before truncation.
    """
    stats_accumulator = _ContentStatsAccumulator()
    parts: list[str] = []
    for block in content_blocks:
        # Handle terminal content references (type="terminal", terminal_id=...)
        if block.type == "terminal":
            terminal_id = block.terminal_id
            text = f"[terminal {terminal_id or 'unknown'}]"
            stats_accumulator.add_part(text)
            parts.append(text)
            continue

        if hasattr(block, "content"):
            inner = block.content
        else:
            inner = block
        text = extract_text(inner)
        if text:
            stats_accumulator.add_part(text)
            if tool_kind == "read" and len(text) > CONTENT_TRUNCATE_LEN:
                text = text[:CONTENT_TRUNCATE_LEN].rstrip() + "\n  ..."
            parts.append(text)
        elif isinstance(inner, Mapping):
            text = json.dumps(dict(inner), indent=2, sort_keys=True, default=str)
            stats_accumulator.add_part(text)
            parts.append(text)
        else:
            text = repr(inner)
            stats_accumulator.add_part(text)
            parts.append(text)
    return "\n".join(parts), stats_accumulator.stats()


def format_content_blocks(
    content_blocks: list[ToolContentBlock],
    *,
    tool_kind: str | None = None,
) -> str:
    """Render ACP tool-call content blocks as plain text.

    ``tool_kind`` controls read-tool truncation; it is passed explicitly so
    formatting has no hidden dependency on terminal rendering state.
    """
    text, _stats = format_content_blocks_with_stats(content_blocks, tool_kind=tool_kind)
    return text


def extract_diff_operations(
    content_blocks: list[ToolContentBlock],
) -> tuple[FileOperation, ...]:
    """Extract file paths from diff content blocks as file operations."""
    operations: list[FileOperation] = []
    for block in content_blocks:
        if block.type != "diff":
            continue
        # v1: path field directly on the diff block
        diff_path = block.path
        if diff_path:
            old_text = block.old_text
            op = "create" if old_text is None else "modify"
            operations.append(FileOperation(op, diff_path))
        # v2: changes[] array with structured operations
        changes = getattr(block, "changes", None)
        if changes:
            for change in changes:
                operation = getattr(change, "operation", "modify")
                change_path = getattr(change, "path", None)
                if change_path:
                    operations.append(FileOperation(operation, change_path))
    return tuple(operations)


def normalize_session_update(update: SessionUpdate) -> SessionEvent | None:
    """Normalize an ACP session update into a typed event.

    Returns ``None`` for update types this client does not surface.
    """
    session_update = update.session_update

    if session_update == "agent_thought_chunk":
        thought = cast(acp_schema.AgentThoughtChunk, update)
        return ThoughtChunkEvent(thought.message_id, extract_text(update))

    if session_update == "agent_message_chunk":
        message = cast(acp_schema.AgentMessageChunk, update)
        return MessageChunkEvent(message.message_id, extract_text(update))

    if session_update == "tool_call":
        tool_call = cast(acp_schema.ToolCallStart, update)
        content = tool_call.content
        content_text: str | None = None
        content_stats: ContentStats | None = None
        if content:
            content_text, content_stats = format_content_blocks_with_stats(
                content, tool_kind=tool_call.kind
            )
        return ToolCallStartEvent(
            tool_call_id=tool_call.tool_call_id or "call_default",
            title=tool_call.title or "Unknown tool",
            kind=tool_call.kind,
            status=tool_call.status,
            name=tool_call.name,
            raw_input=tool_call.raw_input or None,
            content_text=content_text,
            diff_operations=extract_diff_operations(content) if content else (),
            content_stats=content_stats,
        )

    if session_update == "tool_call_update":
        progress = cast(acp_schema.ToolCallProgress, update)
        content = progress.content
        content_text = None
        content_stats = None
        if content:
            content_text, content_stats = format_content_blocks_with_stats(
                content, tool_kind=progress.kind
            )
        return ToolCallProgressEvent(
            tool_call_id=progress.tool_call_id or "call_default",
            title=progress.title,
            kind=progress.kind,
            status=progress.status,
            name=progress.name,
            content_text=content_text,
            raw_input=progress.raw_input or None,
            raw_output=progress.raw_output or None,
            diff_operations=extract_diff_operations(content) if content else (),
            content_stats=content_stats,
        )

    if session_update == "usage_update":
        usage = cast(acp_schema.UsageUpdate, update)
        return UsageEvent(used=usage.used, size=usage.size, cost=usage.cost)

    if session_update == "current_mode_update":
        mode = cast(acp_schema.CurrentModeUpdate, update)
        return CurrentModeEvent(current_mode_id=mode.current_mode_id)

    if session_update == "config_option_update":
        config_options = cast(acp_schema.ConfigOptionUpdate, update).config_options
        if not config_options:
            return None
        pairs = tuple(
            (opt.id, opt.current_value)
            for opt in config_options
            if opt.current_value is not None
        )
        if not pairs:
            return None
        if all(config_id == "model" for config_id, _value in pairs):
            return ModelConfigEvent(model=str(pairs[0][1]))
        return ConfigOptionsEvent(options=pairs)

    if session_update == "plan":
        entries = cast(acp_schema.AgentPlanUpdate, update).entries or []
        return PlanEvent(entries=tuple(entries))

    if session_update == "available_commands_update":
        commands = cast(acp_schema.AvailableCommandsUpdate, update).available_commands
        return AvailableCommandsEvent(commands=list(commands or []))

    if session_update == "compaction_update":
        compaction = cast(acp_schema.SessionUpdateCompactionUpdate, update)
        summary_text: str | None = None
        if compaction.summary is not None:
            summary_text = "\n".join(
                text for block in compaction.summary if (text := extract_text(block))
            )
        return CompactionUpdateEvent(
            compaction_id=compaction.compaction_id,
            status=compaction.status,
            summary_text=summary_text,
            error=compaction.error,
        )

    if session_update == "compaction_summary_chunk":
        chunk = cast(acp_schema.SessionUpdateCompactionSummaryChunk, update)
        return CompactionSummaryChunkEvent(
            compaction_id=chunk.compaction_id,
            text=extract_text(chunk.content),
        )

    return None
