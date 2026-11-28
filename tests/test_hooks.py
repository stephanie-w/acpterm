"""Tests for lifecycle hook execution."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from acpterm.hooks import HookDefinition, HookEvent, run_hooks, run_permission_hook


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


@pytest.mark.asyncio
async def test_unexpected_exit_continues_to_later_approving_hook(
    tmp_path: Path,
) -> None:
    """A broken hook must not prevent a later hook from approving."""
    hooks = _permission_hooks("exit 127", "exit 0")

    result = await run_permission_hook(_permission_event(tmp_path), hooks)

    assert result == 0


@pytest.mark.asyncio
async def test_unexpected_exit_continues_to_later_denying_hook(tmp_path: Path) -> None:
    """A broken hook must not prevent a later hook from denying."""
    hooks = _permission_hooks("exit 127", "exit 1")

    result = await run_permission_hook(_permission_event(tmp_path), hooks)

    assert result == 1


@pytest.mark.asyncio
async def test_all_unexpected_exits_fall_through(tmp_path: Path) -> None:
    """If every hook is broken, the caller keeps its normal fallback path."""
    hooks = _permission_hooks("exit 127", "exit 42")

    result = await run_permission_hook(_permission_event(tmp_path), hooks)

    assert result is None


@pytest.mark.asyncio
async def test_unexpected_exit_then_fallback_hook_returns_fallback(
    tmp_path: Path,
) -> None:
    """A later hook's exit code still wins after a broken hook."""
    hooks = _permission_hooks("exit 127", "exit 2")

    result = await run_permission_hook(_permission_event(tmp_path), hooks)

    assert result == 2


@pytest.mark.asyncio
async def test_launch_failure_continues_to_later_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hook that cannot be launched is skipped like an unexpected exit."""
    real_create = asyncio.create_subprocess_shell

    async def flaky_create(command: str, **kwargs: Any) -> Any:
        if command == "cannot-launch":
            raise FileNotFoundError(command)
        return await real_create(command, **kwargs)

    monkeypatch.setattr("acpterm.hooks.asyncio.create_subprocess_shell", flaky_create)
    hooks = _permission_hooks("cannot-launch", "exit 0")

    result = await run_permission_hook(_permission_event(tmp_path), hooks)

    assert result == 0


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
