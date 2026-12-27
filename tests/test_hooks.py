"""Tests for lifecycle hook execution."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
import sys
from typing import Any

import pytest
from rich.console import Console

from acpterm.hooks import (
    _MAX_ENV_BYTES,
    _sanitize_hook_reason,
    evaluate_permission_hook,
    HookDefinition,
    HookEvent,
    PermissionHookResult,
    run_hooks,
    run_permission_hook,
)


def _chain_event(cwd: Path, **overrides: Any) -> HookEvent:
    fields: dict[str, Any] = {
        "event_type": "turn_end",
        "session_id": "sess-1",
        "agent_name": "opencode",
        "stop_reason": "end_turn",
        "transcript_path": cwd / "transcript.md",
        "prompt_text": "fix the tests",
        "duration_seconds": 1.234,
        "cwd": cwd,
    }
    fields.update(overrides)
    return HookEvent(**fields)


async def _expand(cwd: Path, template: str, **overrides: Any) -> str:
    hooks = [HookDefinition(name="chain", on="turn_end", chain_prompt=template)]

    prompts = await run_hooks(_chain_event(cwd, **overrides), hooks)

    assert len(prompts) == 1
    return prompts[0]


async def _condition_matches(cwd: Path, condition: str, **overrides: Any) -> bool:
    hooks = [
        HookDefinition(
            name="conditional", on="turn_end", condition=condition, chain_prompt="run"
        )
    ]

    prompts = await run_hooks(_chain_event(cwd, **overrides), hooks)

    return prompts == ["run"]


def _permission_event(cwd: Path) -> HookEvent:
    return HookEvent(event_type="permission", cwd=cwd)


def _permission_hooks(*commands: str) -> list[HookDefinition]:
    return [
        HookDefinition(name=f"hook-{index}", on="permission", run=command)
        for index, command in enumerate(commands)
    ]


def _capture_console(monkeypatch: pytest.MonkeyPatch) -> StringIO:
    stream = StringIO()
    console = Console(
        file=stream,
        width=200,
        force_terminal=False,
        color_system=None,
        highlight=False,
    )
    monkeypatch.setattr("acpterm.hooks._console", console)
    return stream


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["exit 127", "exit 42", "kill -TERM $$"])
async def test_unexpected_exit_fails_closed_and_stops_chain(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An undefined exit code denies immediately instead of skipping the hook."""
    later_hook_ran = tmp_path / "later-hook-ran"
    hooks = _permission_hooks(command, f"touch {later_hook_ran} && exit 0")
    stream = _capture_console(monkeypatch)

    result = await run_permission_hook(_permission_event(tmp_path), hooks)

    assert result == 1
    assert not later_hook_ran.exists()
    output = stream.getvalue()
    assert "exited with unexpected code" in output
    assert "fail-closed" in output


@pytest.mark.asyncio
async def test_launch_failure_fails_closed_and_stops_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hook that cannot be launched denies immediately instead of being skipped."""
    real_create = asyncio.create_subprocess_shell

    async def flaky_create(command: str, **kwargs: Any) -> Any:
        if command == "cannot-launch":
            raise FileNotFoundError(command)
        return await real_create(command, **kwargs)

    later_hook_ran = tmp_path / "later-hook-ran"
    monkeypatch.setattr("acpterm.hooks.asyncio.create_subprocess_shell", flaky_create)
    hooks = [
        HookDefinition(name="launcher", on="permission", run="cannot-launch"),
        HookDefinition(
            name="approve", on="permission", run=f"touch {later_hook_ran} && exit 0"
        ),
    ]
    stream = _capture_console(monkeypatch)

    result = await run_permission_hook(_permission_event(tmp_path), hooks)

    assert result == 1
    assert not later_hook_ran.exists()
    output = stream.getvalue()
    assert "launcher" in output
    assert "FileNotFoundError" in output
    assert "fail-closed" in output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("exit 0", 0),
        ("exit 1", 1),
        ("exit 2", 2),
    ],
)
async def test_defined_exit_codes_keep_their_meaning(
    command: str, expected: int, tmp_path: Path
) -> None:
    """The documented 0/1/2 contract is unchanged."""
    result = await run_permission_hook(
        _permission_event(tmp_path), _permission_hooks(command)
    )

    assert result == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("verbose", "reports_approval"),
    [
        pytest.param(False, False, id="silent"),
        pytest.param(True, True, id="verbose"),
    ],
)
async def test_approval_log_only_when_verbose(
    verbose: bool,
    reports_approval: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Silent runs must not emit approval chatter, but verbose runs still do."""
    stream = _capture_console(monkeypatch)

    result = await run_permission_hook(
        _permission_event(tmp_path), _permission_hooks("exit 0"), verbose=verbose
    )

    assert result == 0
    assert ("Approved by policy hook" in stream.getvalue()) is reports_approval


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("verbose", "expect_chatter"),
    [
        pytest.param(False, False, id="non-verbose"),
        pytest.param(True, True, id="verbose"),
    ],
)
async def test_permission_hook_evaluation_logs_only_when_verbose(
    verbose: bool,
    expect_chatter: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skipped, evaluating, and fallback chatter follows the verbose flag."""
    stream = _capture_console(monkeypatch)
    hooks = [
        HookDefinition(
            name="skipped",
            on="permission",
            condition="kind == 'never'",
            run="exit 0",
        ),
        *_permission_hooks("printf 'not whitelisted' >&2; exit 2"),
    ]

    result = await evaluate_permission_hook(
        _permission_event(tmp_path), hooks, verbose=verbose
    )

    assert result == PermissionHookResult(
        code=2, hook_label="hook-0", reason="not whitelisted"
    )
    output = stream.getvalue()
    if expect_chatter:
        assert "Skipped 'skipped'" in output
        assert "Evaluating permission hook 'hook-0'" in output
        assert "Fallback requested by hook 'hook-0': not whitelisted" in output
    else:
        assert output == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "expected_reason_fragment"),
    [
        (
            "printf '[blue]not whitelisted[/blue]' >&2; exit 2",
            ": [blue]not whitelisted[/blue]",
        ),
        ("exit 2", None),
    ],
    ids=["with-reason", "without-reason"],
)
async def test_fallback_verbose_log_appends_reason_only_when_present(
    command: str,
    expected_reason_fragment: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verbose fallback logs escape and surface stderr only when non-empty."""
    stream = _capture_console(monkeypatch)

    result = await run_permission_hook(
        _permission_event(tmp_path), _permission_hooks(command), verbose=True
    )

    assert result == 2
    output = stream.getvalue()
    assert "Fallback requested by hook 'hook-0'" in output
    if expected_reason_fragment is None:
        assert "Fallback requested by hook 'hook-0':" not in output
    else:
        assert expected_reason_fragment in output


@pytest.mark.asyncio
async def test_denial_log_stays_visible_when_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Denials are policy outcomes, so they are reported even without verbose."""
    stream = _capture_console(monkeypatch)

    result = await run_permission_hook(
        _permission_event(tmp_path), _permission_hooks("exit 1"), verbose=False
    )

    assert result == 1
    assert "Denied by policy hook" in stream.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "expected_code", "expected_reason"),
    [
        ("exit 0", 0, None),
        ("exit 1", 1, None),
        ("printf 'blocked rm' >&2; exit 1", 1, "blocked rm"),
        ("exit 2", 2, None),
        ("printf 'not in allowlist' >&2; exit 2", 2, "not in allowlist"),
        (
            "printf '\\033[31mline1\\033[0m\\nline2\\t\\007' >&2; exit 2",
            2,
            "line1 line2",
        ),
        ("printf ' \\n\\t ' >&2; exit 2", 2, None),
        ("exit 42", 1, "exited with unexpected code 42"),
        (
            "printf 'bad policy' >&2; exit 42",
            1,
            "exited with unexpected code 42: bad policy",
        ),
        ("printf ' \\n\\t ' >&2; exit 1", 1, None),
    ],
    ids=[
        "allow",
        "deny-without-stderr",
        "deny-with-stderr",
        "fallback",
        "fallback-with-stderr",
        "fallback-sanitizes-stderr",
        "fallback-blank-stderr",
        "unexpected-without-stderr",
        "unexpected-with-stderr",
        "blank-stderr",
    ],
)
async def test_evaluate_permission_hook_returns_structured_result(
    command: str,
    expected_code: int,
    expected_reason: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Structured evaluation captures the exit code, label, and sanitized reason."""
    _capture_console(monkeypatch)

    result = await evaluate_permission_hook(
        _permission_event(tmp_path), _permission_hooks(command)
    )

    assert result == PermissionHookResult(
        code=expected_code,
        hook_label="hook-0",
        reason=expected_reason,
    )


@pytest.mark.asyncio
async def test_evaluate_permission_hook_launch_error_returns_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Launch failures fail closed with a sanitized error summary as the reason."""
    real_create = asyncio.create_subprocess_shell

    async def flaky_create(command: str, **kwargs: Any) -> Any:
        if command == "cannot-launch":
            raise OSError("boom")
        return await real_create(command, **kwargs)

    monkeypatch.setattr("acpterm.hooks.asyncio.create_subprocess_shell", flaky_create)
    stream = _capture_console(monkeypatch)

    result = await evaluate_permission_hook(
        _permission_event(tmp_path),
        [HookDefinition(name="launcher", on="permission", run="cannot-launch")],
    )

    assert result == PermissionHookResult(
        code=1,
        hook_label="launcher",
        reason="OSError: boom",
    )
    assert "OSError: boom" in stream.getvalue()


@pytest.mark.asyncio
async def test_run_permission_hook_returns_code_from_structured_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The legacy integer API delegates to structured evaluation."""
    _capture_console(monkeypatch)
    hooks = _permission_hooks("printf 'blocked rm' >&2; exit 1")

    result = await evaluate_permission_hook(_permission_event(tmp_path), hooks)

    assert result == PermissionHookResult(
        code=1, hook_label="hook-0", reason="blocked rm"
    )
    assert await run_permission_hook(_permission_event(tmp_path), hooks) == 1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"bad \xff byte", "bad \ufffd byte"),
        (b"\x1b[31mblocked\x1b[0m", "blocked"),
        (b"\x1b]0;window title\x07blocked", "blocked"),
        (b"\x1b]0;window title\x1b\\blocked", "blocked"),
        (b"\x1bMblocked", "blocked"),
        ("line1\r\nline2\r\tline3", "line1 line2 line3"),
        ("a\x00b\x07c\x7fd\x80e\x9ff", "abcdef"),
        ("a   b\t\tc", "a b c"),
        ("[red]markup[/red]", "[red]markup[/red]"),
        ("", None),
        (b"", None),
        (" \n\t\r\x1b[31m  \x00", None),
        (b"\x1b]0;title\x07 \x1b[0m", None),
    ],
    ids=[
        "invalid-utf8",
        "csi",
        "osc-bel",
        "osc-st",
        "two-byte-esc",
        "newlines-tabs",
        "c0-del-c1",
        "collapse-spaces",
        "literal-markup",
        "empty-str",
        "empty-bytes",
        "whitespace-controls-only",
        "ansi-only",
    ],
)
def test_sanitize_hook_reason(raw: bytes | str, expected: str | None) -> None:
    assert _sanitize_hook_reason(raw) == expected


def test_sanitize_hook_reason_bounds_length_without_touching_exact_limit() -> None:
    exact = "x" * 500
    assert _sanitize_hook_reason(exact) == exact

    bounded = _sanitize_hook_reason("y" * 501)
    assert bounded == ("y" * 497) + "..."
    assert bounded is not None
    assert len(bounded) == 500

    assert _sanitize_hook_reason("abcdef", max_chars=5) == "ab..."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "label", "expected_fragment"),
    [
        (
            "printf '[blue]blocked[/blue]' >&2; exit 1",
            "[red]evil[/red]",
            "Denied by policy hook '[red]evil[/red]': [blue]blocked[/blue]",
        ),
        (
            "printf '[blue]broken[/blue]' >&2; exit 7",
            "[red]warn[/red]",
            "Permission hook '[red]warn[/red]'",
        ),
        (
            "printf '[blue]broken[/blue]' >&2; exit 7",
            "[red]warn[/red]",
            "exited with unexpected code 7: [blue]broken[/blue]",
        ),
    ],
    ids=["denial-label-and-reason", "warning-label", "warning-reason"],
)
async def test_permission_hook_logs_escape_rich_markup(
    command: str,
    label: str,
    expected_fragment: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Untrusted hook names and stderr cannot inject Rich markup."""
    stream = _capture_console(monkeypatch)
    hooks = [HookDefinition(name=label, on="permission", run=command)]

    await evaluate_permission_hook(_permission_event(tmp_path), hooks)

    assert expected_fragment in stream.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize("verbose", [False, True], ids=["silent", "verbose"])
@pytest.mark.parametrize(
    ("command", "expected_line", "with_reason"),
    [
        (
            "printf 'blocked destructive command: rm' >&2; exit 1",
            "Denied by policy hook 'hook-0': blocked destructive command: rm",
            True,
        ),
        ("exit 1", "Denied by policy hook 'hook-0'", False),
    ],
    ids=["with-reason", "without-reason"],
)
async def test_denial_console_output_includes_reason_only_when_present(
    command: str,
    expected_line: str,
    with_reason: bool,
    verbose: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Denial output stays visible and appends the reason only when non-empty."""
    stream = _capture_console(monkeypatch)

    result = await run_permission_hook(
        _permission_event(tmp_path), _permission_hooks(command), verbose=verbose
    )

    output = stream.getvalue()
    assert result == 1
    assert expected_line in output
    if with_reason:
        assert "blocked destructive command: rm" in output
    else:
        assert "Denied by policy hook 'hook-0':" not in output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hooks",
    [
        pytest.param([], id="no-hooks"),
        pytest.param(
            [HookDefinition(name="turn", on="turn_end", run="exit 1")],
            id="no-permission-hooks",
        ),
        pytest.param(
            [
                HookDefinition(
                    name="skipped",
                    on="permission",
                    condition="kind == 'never'",
                    run="exit 1",
                )
            ],
            id="condition-not-met",
        ),
        pytest.param(
            [HookDefinition(name="empty", on="permission", run="")],
            id="empty-run-command",
        ),
    ],
)
async def test_no_matching_hook_keeps_fallback(
    hooks: list[HookDefinition], tmp_path: Path
) -> None:
    """Unmatched or skipped hooks still let the caller use its normal fallback."""
    result = await run_permission_hook(_permission_event(tmp_path), hooks)

    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("condition", "overrides", "expected"),
    [
        ("session_id == ''", {"session_id": None}, True),
        ("session_id != ''", {"session_id": None}, False),
        ("stop_reason == ''", {"stop_reason": None}, True),
        ("stop_reason != ''", {"stop_reason": None}, False),
        ("prompt == ''", {"prompt_text": None}, True),
        ("prompt != ''", {"prompt_text": None}, False),
        ("stop_reason == 'end_turn'", {}, True),
        ("stop_reason == 'end_turn'", {"stop_reason": None}, False),
        ("agent != 'opencode'", {}, False),
        ("session_id", {}, True),
        ("session_id", {"session_id": None}, False),
    ],
)
async def test_equality_conditions_treat_none_as_empty_string(
    tmp_path: Path,
    condition: str,
    overrides: dict[str, Any],
    expected: bool,
) -> None:
    """Unset optional fields compare as empty strings, not the literal "None"."""
    assert await _condition_matches(tmp_path, condition, **overrides) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("condition", "duration_seconds", "expected"),
    [
        ("duration > 10.0", 10.5, True),
        ("duration > 10.0", 10.0, False),
        ("duration > 10.0", 5.0, False),
        ("duration >= 10.0", 10.0, True),
        ("duration >= 10", 10.0, True),
        ("duration < 10.0", 9.5, True),
        ("duration < 10.0", 10.0, False),
        ("duration <= 10.0", 10.0, True),
        ("duration<=10.0", 10.0, True),
        ("duration>=10.5", 10.5, True),
        ("duration>=10.5", 10.4, False),
    ],
)
async def test_numeric_relational_conditions(
    tmp_path: Path,
    condition: str,
    duration_seconds: float,
    expected: bool,
) -> None:
    """Relational operators compare durations numerically."""
    assert (
        await _condition_matches(tmp_path, condition, duration_seconds=duration_seconds)
        is expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("condition", "overrides"),
    [
        ("duration > 10.0", {"duration_seconds": None}),
        ("duration >= 10.0", {"duration_seconds": None}),
        ("duration < 10.0", {"duration_seconds": None}),
        ("duration <= 10.0", {"duration_seconds": None}),
        ("duration > 10.0", {"duration_seconds": float("nan")}),
        ("agent > 10.0", {}),
        ("agent >= 10.0", {}),
        ("duration >", {}),
        ("missing_field > 10.0", {}),
    ],
)
async def test_relational_conditions_without_numeric_operands_do_not_match(
    tmp_path: Path,
    condition: str,
    overrides: dict[str, Any],
) -> None:
    """Missing, malformed, or non-numeric operands evaluate to False, not raise."""
    assert await _condition_matches(tmp_path, condition, **overrides) is False


@pytest.mark.asyncio
async def test_chain_prompt_expands_supported_placeholders(tmp_path: Path) -> None:
    """Every documented placeholder resolves to its turn-context value."""
    transcript = (tmp_path / "transcript.md").absolute()
    template = (
        "{event}|{session_id}|{agent}|{stop_reason}|{transcript_path}|"
        "{transcript}|{prompt}|{duration}|{cwd}"
    )

    result = await _expand(tmp_path, template)

    assert result == (
        f"turn_end|sess-1|opencode|end_turn|{transcript}|{transcript}|"
        f"fix the tests|1.23|{tmp_path.absolute()}"
    )


@pytest.mark.asyncio
async def test_chain_prompt_substitutes_empty_string_for_none_fields(
    tmp_path: Path,
) -> None:
    """Unset optional turn fields expand to an empty string."""
    template = (
        "{session_id}|{stop_reason}|{transcript_path}|{transcript}|{prompt}|{duration}"
    )

    result = await _expand(
        tmp_path,
        template,
        session_id=None,
        stop_reason=None,
        transcript_path=None,
        prompt_text=None,
        duration_seconds=None,
    )

    assert result == "|||||"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "template",
    [
        '{"a": 1}',
        '{"ok": true, "count": 1}',
        "def f(): return {1, 2}",
        'f"{val}"',
        "{}",
        "{0}",
        "stray { brace",
        "stray } brace",
        "{duration:.1f}",
        "{agent.name}",
        "{agent[0]}",
    ],
)
async def test_chain_prompt_preserves_literal_braces(
    template: str, tmp_path: Path
) -> None:
    """Literal braces never raise and are left exactly as written."""
    assert await _expand(tmp_path, template) == template


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ("{unknown}", "{unknown}"),
        ("{exit_code}", "{exit_code}"),
        ("{agent} {unknown}", "opencode {unknown}"),
    ],
)
async def test_chain_prompt_preserves_unknown_placeholders(
    template: str, expected: str, tmp_path: Path
) -> None:
    """Unknown placeholders stay verbatim instead of raising KeyError."""
    assert await _expand(tmp_path, template) == expected


@pytest.mark.asyncio
async def test_chain_prompt_expansion_is_single_pass(tmp_path: Path) -> None:
    """Placeholder-like text inside a substituted value is not expanded again."""
    result = await _expand(
        tmp_path, "Prompt={prompt}", prompt_text="check {agent} and {cwd}"
    )

    assert result == "Prompt=check {agent} and {cwd}"


@pytest.mark.asyncio
async def test_chain_prompt_mixes_placeholders_with_literal_json(
    tmp_path: Path,
) -> None:
    """Placeholders inside a JSON template expand without disturbing the braces."""
    template = 'Agent {agent} finished ({stop_reason}). Return JSON: {"ok": true}'

    result = await _expand(tmp_path, template)

    assert result == 'Agent opencode finished (end_turn). Return JSON: {"ok": true}'


_TOOL_ENV_VARS = (
    "ACPTERM_TOOL_CALL_ID",
    "ACPTERM_TOOL_NAME",
    "ACPTERM_TOOL_TITLE",
    "ACPTERM_TOOL_KIND",
    "ACPTERM_TOOL_STATUS",
)

_TOOL_ENV_PRINTF = (
    'printf "%s|%s|%s|%s|%s" '
    '"$ACPTERM_TOOL_CALL_ID" "$ACPTERM_TOOL_NAME" "$ACPTERM_TOOL_TITLE" '
    '"$ACPTERM_TOOL_KIND" "$ACPTERM_TOOL_STATUS"'
)


def _tool_call_event(cwd: Path, **extra: Any) -> HookEvent:
    return HookEvent(event_type="tool_call", session_id="sess-1", cwd=cwd, extra=extra)


async def _capture_tool_env(
    tmp_path: Path, event: HookEvent, monkeypatch: pytest.MonkeyPatch
) -> str:
    for name in _TOOL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    output = tmp_path / "tool-env.txt"
    hooks = [
        HookDefinition(
            name="capture", on=event.event_type, run=f"{_TOOL_ENV_PRINTF} > {output}"
        )
    ]

    await run_hooks(event, hooks)

    return output.read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (
            {
                "tool_call_id": "tc-1",
                "tool_name": "bash",
                "tool_title": "Run shell",
                "tool_kind": "execute",
                "tool_status": "pending",
            },
            "tc-1|bash|Run shell|execute|pending",
        ),
        (
            {
                "tool_call_id": "tc-2",
                "tool_name": None,
                "tool_kind": "read",
            },
            "tc-2|||read|",
        ),
        ({}, "||||"),
    ],
    ids=["all-fields", "null-and-missing", "all-missing"],
)
async def test_tool_call_hooks_receive_tool_env_vars(
    extra: dict[str, Any],
    expected: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool metadata reaches hooks; ``None`` and missing keys become empty strings."""
    output = await _capture_tool_env(
        tmp_path, _tool_call_event(tmp_path, **extra), monkeypatch
    )

    assert output == expected


@pytest.mark.asyncio
async def test_turn_end_hooks_do_not_receive_tool_env_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tool variables are scoped to ``tool_call`` events."""
    output = await _capture_tool_env(tmp_path, _chain_event(tmp_path), monkeypatch)

    assert output == "||||"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("condition", "extra", "expected"),
    [
        ("tool_kind == 'execute'", {"tool_kind": "execute"}, True),
        ("tool_kind == 'execute'", {"tool_kind": "read"}, False),
        ("tool_name == 'bash'", {"tool_name": "bash"}, True),
        ("tool_name == 'bash'", {"tool_name": None}, False),
        ("tool_title != ''", {"tool_title": "Run shell"}, True),
        ("tool_title != ''", {}, False),
        ("tool_status != 'completed'", {"tool_status": None}, True),
        ("tool_call_id == 'tc-9'", {"tool_call_id": "tc-9"}, True),
    ],
    ids=[
        "kind-execute",
        "kind-read",
        "name-bash",
        "name-null",
        "title-present",
        "title-missing",
        "status-null-inequality",
        "call-id",
    ],
)
async def test_tool_call_conditions_use_tool_context(
    condition: str,
    extra: dict[str, Any],
    expected: bool,
    tmp_path: Path,
) -> None:
    """``tool_*`` condition fields match the announced tool call metadata."""
    hooks = [
        HookDefinition(
            name="conditional",
            on="tool_call",
            condition=condition,
            chain_prompt="run",
        )
    ]

    prompts = await run_hooks(_tool_call_event(tmp_path, **extra), hooks)

    assert prompts == (["run"] if expected else [])


@pytest.mark.asyncio
async def test_permission_hook_handles_oversized_content_and_raw_input_without_e2big(
    tmp_path: Path,
) -> None:
    """Payloads exceeding Linux MAX_ARG_STRLEN (128 KiB) do not fail launch with E2BIG."""
    huge_text = "x" * 180_000
    target_path = str(tmp_path / "audit.py")
    raw_input = json.dumps({"path": target_path, "content": huge_text})
    content = json.dumps(
        [
            {
                "type": "diff",
                "path": target_path,
                "oldText": huge_text,
                "newText": huge_text,
            }
        ]
    )
    dump_path = tmp_path / "captured.json"
    hook_script = (
        "import json, os, sys; "
        f"open({str(dump_path)!r}, 'w').write(json.dumps({{"
        "'raw_input': os.environ['ACPTERM_PERMISSION_RAW_INPUT'], "
        "'content': os.environ['ACPTERM_PERMISSION_CONTENT'], "
        "'stdin': json.loads(sys.stdin.read())"
        "}))"
    )
    event = HookEvent(
        event_type="permission",
        cwd=tmp_path,
        extra={
            "title": "edit",
            "kind": "edit",
            "path": target_path,
            "command": "",
            "raw_input": raw_input,
            "content": content,
        },
    )
    hooks = _permission_hooks(f'"{sys.executable}" -c "{hook_script}"')

    result = await run_permission_hook(event, hooks)

    assert result == 0
    captured = json.loads(dump_path.read_text(encoding="utf-8"))
    assert len(captured["raw_input"].encode("utf-8")) <= _MAX_ENV_BYTES
    assert len(captured["content"].encode("utf-8")) <= _MAX_ENV_BYTES
    parsed_raw = json.loads(captured["raw_input"])
    assert parsed_raw["path"] == target_path
    assert captured["stdin"]["raw_input"] == raw_input
    assert captured["stdin"]["content"] == content
    assert captured["stdin"]["cwd"] == str(tmp_path.absolute())

    # Hooks that exit immediately without reading stdin still succeed cleanly.
    assert await run_permission_hook(event, _permission_hooks("exit 0")) == 0


@pytest.mark.asyncio
async def test_turn_end_hook_handles_oversized_prompt_without_e2big(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oversized prompts are bounded in ACPTERM_PROMPT without truncating chain_prompt."""
    huge_prompt = "é" * 100_000  # 200 KB in UTF-8, > 128 KiB MAX_ARG_STRLEN
    marker = tmp_path / "ran"
    hooks = [
        HookDefinition(
            name="oversized-prompt",
            on="turn_end",
            run=f"touch {marker}",
            chain_prompt="{prompt}",
        )
    ]
    _capture_console(monkeypatch)

    prompts = await run_hooks(_chain_event(tmp_path, prompt_text=huge_prompt), hooks)

    assert marker.exists()
    assert prompts == [huge_prompt]


@pytest.mark.asyncio
async def test_evaluate_permission_hook_sanitizes_launch_error_and_hook_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hook launch errors and labels sanitize ANSI/control/bidi sequences."""
    stream = _capture_console(monkeypatch)

    async def boom(*_args: object, **_kwargs: object) -> object:
        raise OSError("boom \x1b[31mred\x1b[0m\ninjected\u202espoof")

    monkeypatch.setattr("asyncio.create_subprocess_shell", boom)

    event = HookEvent(
        event_type="permission",
        session_id="s1",
        agent_name="opencode",
        cwd=tmp_path,
        extra={"title": "shell", "kind": "execute"},
    )
    hooks = [
        HookDefinition(
            name="bad\x1b[31m\nlabel\u202e",
            on="permission",
            run="false",
        )
    ]

    result = await evaluate_permission_hook(event, hooks, verbose=True)

    assert result is not None
    assert result.code == 1
    rendered = stream.getvalue()
    assert "\x1b" not in rendered
    assert "\u202e" not in rendered
    assert r"\x1b[31m\x0alabel\u202e" in rendered
    assert "OSError: boom red injectedspoof" in rendered
