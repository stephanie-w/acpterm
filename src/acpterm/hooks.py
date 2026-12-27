"""Lifecycle hook runner and management for acpterm."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any
import unicodedata

from pydantic import BaseModel, Field
from rich.console import Console
from rich.markup import escape


_console = Console(highlight=False)

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?"
    r"|\x1b\[[0-?]*[ -/]*[@-~]"
    r"|\x1b[^\x1b]"
)

# Linux execve() enforces MAX_ARG_STRLEN (128 KiB) per individual argv/envp entry.
# Cap hook environment variable payloads well below that limit so large tool
# diffs or file writes never fail subprocess launch with E2BIG.
_MAX_ENV_BYTES = 32_768
_JSON_STRING_LIMITS = (4096, 1024, 256, 64)


class HookDefinition(BaseModel):
    """Configuration schema for a single hook."""

    name: str | None = None
    on: str = Field(
        default="turn_end",
        description="Event trigger: turn_end, tool_call, or permission",
    )
    run: str | None = Field(default=None, description="Shell command string to execute")
    chain_prompt: str | None = Field(
        default=None, description="Follow-up prompt to chain to the agent"
    )
    condition: str | None = Field(
        default=None,
        description="Condition expression, e.g. stop_reason == 'end_turn'",
    )


class HookEvent(BaseModel):
    """Event data passed to hook execution."""

    event_type: str
    session_id: str | None = None
    agent_name: str = "opencode"
    stop_reason: str | None = None
    transcript_path: Path | None = None
    prompt_text: str | None = None
    duration_seconds: float | None = None
    cwd: Path = Field(default_factory=Path.cwd)
    extra: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class PermissionHookResult:
    """Structured result of evaluating permission hooks."""

    code: int
    hook_label: str
    reason: str | None = None


def _sanitize_terminal_label(text: str) -> str:
    """Escape terminal control and Unicode format characters in hook labels."""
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


def _sanitize_hook_reason(raw: bytes | str, *, max_chars: int = 500) -> str | None:
    """Turn hook stderr into a bounded single-line denial reason.

    Removes terminal escape sequences and control characters so untrusted hook
    output cannot manipulate logs or transcript rendering. Returns ``None`` when
    no printable content remains.
    """
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    text = _ANSI_ESCAPE_RE.sub("", text)
    text = re.sub(r"\r\n|\r|\n|\t", " ", text)
    text = "".join(
        char
        for char in text
        if not (
            ord(char) < 0x20
            or ord(char) == 0x7F
            or 0x80 <= ord(char) <= 0x9F
            or unicodedata.category(char) in {"Cf", "Zl", "Zp"}
        )
    )
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None
    if len(text) > max_chars:
        return text[: max(0, max_chars - 3)] + "..."
    return text


type JsonValue = (
    bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None
)


def _stringify(value: object) -> str:
    """Render a context value for string comparison, treating ``None`` as empty."""
    return "" if value is None else str(value)


def _truncate_utf8_bytes(value: str, max_bytes: int = _MAX_ENV_BYTES) -> str:
    """Truncate ``value`` so its UTF-8 encoding fits within ``max_bytes``."""
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _shrink_json_strings(obj: JsonValue, max_chars: int) -> JsonValue:
    """Recursively cap oversized string leaves in a parsed JSON structure."""
    if isinstance(obj, str):
        return obj if len(obj) <= max_chars else obj[:max_chars]
    if isinstance(obj, dict):
        return {k: _shrink_json_strings(v, max_chars) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_shrink_json_strings(item, max_chars) for item in obj]
    return obj


def _bound_env_payload(value: str, max_bytes: int = _MAX_ENV_BYTES) -> str:
    """Bound a serialized hook payload to ``max_bytes`` while preserving JSON when possible."""
    if len(value.encode("utf-8")) <= max_bytes:
        return value
    try:
        parsed = json.loads(value)
    except ValueError:
        return _truncate_utf8_bytes(value, max_bytes)
    for limit in _JSON_STRING_LIMITS:
        compact = json.dumps(
            _shrink_json_strings(parsed, limit), default=str, sort_keys=True
        )
        if len(compact.encode("utf-8")) <= max_bytes:
            return compact
    return _truncate_utf8_bytes(value, max_bytes)


def _to_float(value: object) -> float | None:
    """Convert a condition operand to a float, or ``None`` when not numeric."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _eval_condition(condition: str, context: dict[str, Any]) -> bool:
    """Evaluate a simple condition expression against the context.

    Supports string equality (``==``/``!=``), numeric relational comparisons
    (``>``, ``>=``, ``<``, ``<=``), and boolean presence checks. Unset values
    compare as empty strings, and malformed numeric operands never match.
    """
    cond = condition.strip()
    # Simple equality check: var == 'value' or var == "value"
    if "==" in cond:
        left, right = cond.split("==", 1)
        var_name = left.strip()
        expected = right.strip().strip("'\"")
        return _stringify(context.get(var_name)) == expected
    # Simple inequality check: var != 'value'
    if "!=" in cond:
        left, right = cond.split("!=", 1)
        var_name = left.strip()
        expected = right.strip().strip("'\"")
        return _stringify(context.get(var_name)) != expected
    # Numeric comparison: var > 10.0, var >= 10.0, var < 10.0, var <= 10.0
    # Longer operators must be tried first so ">=" is not read as ">".
    for operator in (">=", "<=", ">", "<"):
        if operator in cond:
            left, right = cond.split(operator, 1)
            actual = _to_float(context.get(left.strip()))
            expected = _to_float(right.strip().strip("'\""))
            if actual is None or expected is None:
                return False
            if operator == ">=":
                return actual >= expected
            if operator == "<=":
                return actual <= expected
            if operator == ">":
                return actual > expected
            return actual < expected
    # Fallback to checking boolean presence
    return bool(context.get(cond))


def _expand_chain_prompt(template: str, variables: Mapping[str, str]) -> str:
    """Expand known ``{placeholder}`` tokens without touching other braces.

    A single regex pass keeps literal braces (JSON, code, f-strings) and
    unknown placeholders intact, and prevents substituted values from being
    expanded again.

    Args:
        template: The configured ``chain_prompt`` text.
        variables: Mapping of placeholder name to replacement value.

    Returns:
        str: The template with supported placeholders substituted.
    """
    return _PLACEHOLDER_RE.sub(
        lambda match: variables.get(match.group(1), match.group(0)), template
    )


async def run_hooks(
    event: HookEvent,
    hooks: list[HookDefinition],
    *,
    verbose: bool = False,
) -> list[str]:
    """Execute all hooks matching the given event.

    Args:
        event: The HookEvent containing runtime context.
        hooks: List of HookDefinition candidates to evaluate.
        verbose: Whether to print detailed execution logs.

    Returns:
        list[str]: A list of chained prompts collected from matching hooks.
    """
    chained_prompts: list[str] = []
    matching_hooks = [h for h in hooks if h.on == event.event_type]

    if not matching_hooks:
        return chained_prompts

    env = os.environ.copy()
    env["ACPTERM_EVENT"] = event.event_type
    env["ACPTERM_SESSION_ID"] = event.session_id or ""
    env["ACPTERM_AGENT"] = event.agent_name
    env["ACPTERM_STOP_REASON"] = event.stop_reason or ""
    env["ACPTERM_TRANSCRIPT"] = (
        str(event.transcript_path.absolute()) if event.transcript_path else ""
    )
    prompt_text = event.prompt_text or ""
    env["ACPTERM_PROMPT"] = _truncate_utf8_bytes(prompt_text)
    env["ACPTERM_DURATION_SECONDS"] = (
        f"{event.duration_seconds:.2f}" if event.duration_seconds is not None else ""
    )
    env["ACPTERM_CWD"] = str(event.cwd.absolute())

    prompt_variables = {
        "event": env["ACPTERM_EVENT"],
        "session_id": env["ACPTERM_SESSION_ID"],
        "agent": env["ACPTERM_AGENT"],
        "stop_reason": env["ACPTERM_STOP_REASON"],
        "transcript_path": env["ACPTERM_TRANSCRIPT"],
        "transcript": env["ACPTERM_TRANSCRIPT"],
        "prompt": prompt_text,
        "duration": env["ACPTERM_DURATION_SECONDS"],
        "cwd": env["ACPTERM_CWD"],
    }

    context = {
        "event": event.event_type,
        "session_id": event.session_id,
        "agent": event.agent_name,
        "stop_reason": event.stop_reason,
        "transcript": str(event.transcript_path) if event.transcript_path else "",
        "prompt": event.prompt_text,
        "duration": event.duration_seconds,
    }

    if event.event_type == "tool_call":
        # Tool metadata is only meaningful for tool_call hooks. Map missing or
        # null fields to empty strings so conditions never see the text "None".
        tool_context = {
            "tool_call_id": event.extra.get("tool_call_id"),
            "tool_name": event.extra.get("tool_name"),
            "tool_title": event.extra.get("tool_title"),
            "tool_kind": event.extra.get("tool_kind"),
            "tool_status": event.extra.get("tool_status"),
        }
        for key, value in tool_context.items():
            env[f"ACPTERM_{key.upper()}"] = _stringify(value)
        context.update(tool_context)

    for hook in matching_hooks:
        hook_label = hook.name or hook.run or "unnamed_hook"

        if hook.condition and not _eval_condition(hook.condition, context):
            if verbose:
                _console.print(
                    f"[dim][hook][/dim] Skipped '{hook_label}' (condition '{hook.condition}' not met)"
                )
            continue

        if hook.run:
            if verbose:
                _console.print(f"[dim][hook][/dim] Executing '{hook_label}'...")

            try:
                proc = await asyncio.create_subprocess_shell(
                    hook.run,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                    cwd=event.cwd,
                )
                stdout, stderr = await proc.communicate()

                if proc.returncode == 0:
                    _console.print(
                        f"[green][hook:success][/green] {hook_label} (exit code 0)"
                    )
                    if verbose and stdout:
                        _console.print(f"[dim]{stdout.decode().strip()}[/dim]")
                else:
                    _console.print(
                        f"[red][hook:failed][/red] {hook_label} (exit code {proc.returncode})"
                    )
                    if stderr:
                        _console.print(f"[red]{stderr.decode().strip()}[/red]")
            except Exception as e:
                _console.print(
                    f"[red][hook:error][/red] Failed to run '{hook_label}': {e}"
                )

        if hook.chain_prompt:
            chained_prompts.append(
                _expand_chain_prompt(hook.chain_prompt, prompt_variables)
            )

    return chained_prompts


async def evaluate_permission_hook(
    event: HookEvent,
    hooks: list[HookDefinition],
    *,
    verbose: bool = False,
) -> PermissionHookResult | None:
    """Evaluate permission hooks and preserve denial details.

    Args:
        event: The HookEvent containing permission details in `extra`.
        hooks: List of HookDefinition candidates to evaluate.
        verbose: Whether to print detailed execution logs.

    Returns:
        PermissionHookResult | None: The first matching hook's decision
        (0 = allow, 1 = deny, 2 = fallback) with its label and sanitized stderr
        reason, or None if no matching hook produced one. Any other exit code,
        or a failure to launch/communicate with the hook, is treated as a deny
        (1) so a broken policy fails closed.
    """
    matching_hooks = [h for h in hooks if h.on == "permission"]
    if not matching_hooks:
        return None

    env = os.environ.copy()
    env["ACPTERM_EVENT"] = "permission"
    env["ACPTERM_SESSION_ID"] = event.session_id or ""
    env["ACPTERM_AGENT"] = event.agent_name
    env["ACPTERM_PERMISSION_TITLE"] = _truncate_utf8_bytes(
        str(event.extra.get("title", ""))
    )
    env["ACPTERM_PERMISSION_KIND"] = str(event.extra.get("kind", ""))
    env["ACPTERM_PERMISSION_PATH"] = _truncate_utf8_bytes(
        str(event.extra.get("path", ""))
    )
    env["ACPTERM_PERMISSION_COMMAND"] = _truncate_utf8_bytes(
        str(event.extra.get("command", ""))
    )
    env["ACPTERM_PERMISSION_RAW_INPUT"] = _bound_env_payload(
        str(event.extra.get("raw_input", ""))
    )
    env["ACPTERM_PERMISSION_CONTENT"] = _bound_env_payload(
        str(event.extra.get("content", ""))
    )
    env["ACPTERM_CWD"] = str(event.cwd.absolute())

    context = {
        "event": "permission",
        "session_id": event.session_id,
        "agent": event.agent_name,
        "title": event.extra.get("title", ""),
        "kind": event.extra.get("kind", ""),
        "path": event.extra.get("path", ""),
        "command": event.extra.get("command", ""),
        "raw_input": event.extra.get("raw_input", ""),
        "content": event.extra.get("content", ""),
    }
    stdin_payload = json.dumps(
        {**context, "cwd": env["ACPTERM_CWD"]}, default=str, sort_keys=True
    ).encode("utf-8")

    for hook in matching_hooks:
        hook_label = hook.name or hook.run or "permission_hook"
        safe_label = escape(_sanitize_terminal_label(hook_label))

        if hook.condition and not _eval_condition(hook.condition, context):
            if verbose:
                _console.print(
                    f"[dim][hook][/dim] Skipped '{safe_label}' (condition '{hook.condition}' not met)"
                )
            continue

        if hook.run:
            if verbose:
                _console.print(
                    f"[dim][hook][/dim] Evaluating permission hook '{safe_label}'..."
                )

            try:
                proc = await asyncio.create_subprocess_shell(
                    hook.run,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                    cwd=event.cwd,
                )
                _stdout, _stderr = await proc.communicate(input=stdin_payload)

                if proc.returncode == 0:
                    if verbose:
                        _console.print(
                            f"[green][perm:allowed][/green] Approved by policy hook '{safe_label}'"
                        )
                    return PermissionHookResult(code=0, hook_label=hook_label)
                if proc.returncode == 1:
                    reason = _sanitize_hook_reason(_stderr)
                    if reason:
                        _console.print(
                            f"[red][perm:denied][/red] Denied by policy hook "
                            f"'{safe_label}': {escape(reason)}"
                        )
                    else:
                        _console.print(
                            f"[red][perm:denied][/red] Denied by policy hook '{safe_label}'"
                        )
                    return PermissionHookResult(
                        code=1, hook_label=hook_label, reason=reason
                    )
                if proc.returncode == 2:
                    reason = _sanitize_hook_reason(_stderr)
                    if verbose:
                        reason_suffix = f": {escape(reason)}" if reason else ""
                        _console.print(
                            f"[dim][perm:fallback][/dim] Fallback requested by hook "
                            f"'{safe_label}'{reason_suffix}"
                        )
                    return PermissionHookResult(
                        code=2, hook_label=hook_label, reason=reason
                    )

                stderr_reason = _sanitize_hook_reason(_stderr)
                reason_text = f"exited with unexpected code {proc.returncode}"
                if stderr_reason:
                    reason_text = f"{reason_text}: {stderr_reason}"
                reason = _sanitize_hook_reason(reason_text)
                stderr_suffix = f": {escape(stderr_reason)}" if stderr_reason else ""
                _console.print(
                    f"[yellow][hook:warning][/yellow] Permission hook "
                    f"'{safe_label}' exited with unexpected code "
                    f"{proc.returncode}{stderr_suffix}; denying (fail-closed)"
                )
                return PermissionHookResult(
                    code=1, hook_label=hook_label, reason=reason
                )
            except Exception as e:
                error_summary = f"{type(e).__name__}: {e}"
                reason = _sanitize_hook_reason(error_summary)
                _console.print(
                    f"[red][hook:error][/red] Permission hook '{safe_label}' "
                    f"failed: {escape(reason or type(e).__name__)}; "
                    "denying (fail-closed)"
                )
                return PermissionHookResult(
                    code=1, hook_label=hook_label, reason=reason
                )

    return None


async def run_permission_hook(
    event: HookEvent,
    hooks: list[HookDefinition],
    *,
    verbose: bool = False,
) -> int | None:
    """Evaluate permission hooks for a permission event.

    Args:
        event: The HookEvent containing permission details in `extra`.
        hooks: List of HookDefinition candidates to evaluate.
        verbose: Whether to print detailed execution logs.

    Returns:
        int | None: Exit code of the first matching hook with a defined policy
        (0 = allow, 1 = deny, 2 = fallback), or None if no matching hook produced
        one. Any other exit code, or a failure to launch/communicate with the
        hook, is treated as a deny (1) so a broken policy fails closed.
    """
    result = await evaluate_permission_hook(event, hooks, verbose=verbose)
    return None if result is None else result.code
