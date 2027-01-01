from __future__ import annotations

import asyncio
from io import StringIO
import json
import os
from pathlib import Path
import re
import signal
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

from acp import schema as acp_schema
from acp.exceptions import RequestError
import pytest
from rich.console import Console
import typer
from typer.testing import CliRunner

from acpterm import agent_cache, output, session_store
from acpterm.acp_agent import PermissionPromptUnavailableError, PermissionStats
from acpterm.cli import (
    _fetch_and_cache_agent_info,
    _resolve_non_interactive_permissions,
    _resolve_output_format,
    _resolve_permission_mode,
    _resolve_prompt_text,
    _resolve_suppress_reads,
    _run_prompt,
    _set_config_option_on_agent,
    _set_mode_on_agent,
    _set_model_on_agent,
    _SetConfigOptionResult,
    app,
    complete_session,
    ExitCode,
)
from acpterm.config import resolve_agent_sandbox
from acpterm.sandbox import SandboxOverride, SandboxProbeResult


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate config and session storage so tests never touch the home directory."""
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(
        "acpterm.session_store.SESSIONS_FILE", tmp_path / "sessions.json"
    )
    return tmp_path


def _invoke(args: list[str]) -> Any:
    return CliRunner().invoke(app, args)


def _save_session(agent: str, directory: Path, name: str, session_id: str) -> None:
    session_store.save(agent, str(directory.resolve()), session_id, name)


def test_exit_code_enum_values_and_no_magic_exit_literals() -> None:
    assert {member.name: member.value for member in ExitCode} == {
        "SUCCESS": 0,
        "RUNTIME_ERROR": 1,
        "USAGE_ERROR": 2,
        "TIMEOUT": 3,
        "SESSION_NOT_FOUND": 4,
        "PERMISSION_DENIED": 5,
        "INTERRUPTED": 130,
    }
    cli_source = (
        Path(__file__).parent.parent / "src" / "acpterm" / "cli.py"
    ).read_text(encoding="utf-8")
    assert re.search(r"typer\.Exit\(code=[0-9]", cli_source) is None


def test_help_lists_cwd_option(cli_env: Path) -> None:
    result = _invoke(["--help"])

    assert result.exit_code == 0
    assert "-C" in result.output
    plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--cwd" in plain_output
    assert "Working directory" in plain_output


@pytest.mark.parametrize("bad_target", ["missing", "file"])
def test_invalid_cwd_exits_2(cli_env: Path, tmp_path: Path, bad_target: str) -> None:
    target = tmp_path / "not-a-directory"
    if bad_target == "file":
        target.write_text("data")
    else:
        target = tmp_path / "missing-dir"

    result = _invoke(["-C", str(target), "sessions", "list"])

    assert result.exit_code == 2
    assert "Invalid value" in result.output


def test_sessions_list_scopes_to_absolute_cwd(cli_env: Path, tmp_path: Path) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")
    _save_session("fake-agent", tmp_path / "other-repo", "other-session", "sid-other")

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), "sessions", "list", "--local"]
    )

    assert result.exit_code == 0
    assert "target-session" in result.output
    assert "other-session" not in result.output


def test_sessions_list_accepts_relative_cwd(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")
    monkeypatch.chdir(tmp_path)

    result = _invoke(
        ["-a", "fake-agent", "-C", "target-repo", "sessions", "list", "--local"]
    )

    assert result.exit_code == 0
    assert "target-session" in result.output


def test_sessions_list_defaults_to_shell_cwd(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _save_session("fake-agent", tmp_path, "shell-session", "sid-shell")
    monkeypatch.chdir(tmp_path)

    result = _invoke(["-a", "fake-agent", "sessions", "list", "--local"])

    assert result.exit_code == 0
    assert "shell-session" in result.output


class _FakeListAgent:
    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.supports_list_sessions = True
        self.response: acp_schema.ListSessionsResponse | None = None
        self.start_error: BaseException | None = None
        self.list_error: BaseException | None = None
        self.start_kwargs: dict[str, Any] = {}
        self.list_kwargs: dict[str, Any] | None = None
        self.stopped = False

    async def start(self, **kwargs: Any) -> None:
        self.start_kwargs = kwargs
        if self.start_error is not None:
            raise self.start_error

    async def list_sessions(
        self, *, cwd: str | None = None, cursor: str | None = None
    ) -> acp_schema.ListSessionsResponse | None:
        self.list_kwargs = {"cwd": cwd, "cursor": cursor}
        if self.list_error is not None:
            raise self.list_error
        return self.response

    async def stop(self) -> None:
        self.stopped = True


def _install_list_agent(
    monkeypatch: pytest.MonkeyPatch,
    *,
    supports: bool = True,
    response: acp_schema.ListSessionsResponse | None = None,
    start_error: BaseException | None = None,
    list_error: BaseException | None = None,
) -> list[_FakeListAgent]:
    created: list[_FakeListAgent] = []

    def factory(**kwargs: Any) -> _FakeListAgent:
        agent = _FakeListAgent(**kwargs)
        agent.supports_list_sessions = supports
        agent.response = response
        agent.start_error = start_error
        agent.list_error = list_error
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)
    return created


def _agent_sessions_response(
    sessions: list[acp_schema.SessionInfo] | None = None,
    *,
    next_cursor: str | None = "cursor-token-2",
) -> acp_schema.ListSessionsResponse:
    return acp_schema.ListSessionsResponse(
        sessions=(
            sessions
            if sessions is not None
            else [
                acp_schema.SessionInfo(
                    session_id="sess-agent-1",
                    cwd="/repo/app",
                    title="Fix bug",
                    updated_at="2026-01-02T03:04:05Z",
                ),
                acp_schema.SessionInfo(session_id="sess-agent-2", cwd="/repo/other"),
            ]
        ),
        next_cursor=next_cursor,
    )


def test_sessions_list_local_skips_agent_spawn(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_session("fake-agent", tmp_path, "local-only", "sid-local")

    def fail_factory(**_kwargs: Any) -> Any:
        raise AssertionError("ACPAgent must not be instantiated for --local")

    monkeypatch.setattr("acpterm.cli.ACPAgent", fail_factory)

    result = _invoke(
        ["-a", "fake-agent", "-C", str(tmp_path), "sessions", "list", "--local"]
    )

    assert result.exit_code == 0
    assert "local-only" in result.output


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--local", "--filter-cwd", "."],
        ["--local", "--cursor", "cursor-1"],
        ["--cursor", ""],
        ["--cursor", "   "],
    ],
    ids=["local-filter-cwd", "local-cursor", "empty-cursor", "blank-cursor"],
)
def test_sessions_list_rejects_invalid_flags_before_spawn(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
) -> None:
    def fail_factory(**_kwargs: Any) -> Any:
        raise AssertionError("ACPAgent must not be instantiated for invalid flags")

    monkeypatch.setattr("acpterm.cli.ACPAgent", fail_factory)

    result = _invoke(["-a", "fake-agent", "sessions", "list", *extra_args])

    assert result.exit_code == 2


def test_sessions_list_queries_agent_and_renders(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = _install_list_agent(monkeypatch, response=_agent_sessions_response())

    result = _invoke(["-a", "fake-agent", "-C", str(tmp_path), "sessions", "list"])

    assert result.exit_code == 0
    assert "sess-agent-1" in result.output
    assert "Fix bug" in result.output
    assert "/repo/app" in result.output
    assert "2026-01-02T03:04:05" in result.output
    assert "Next cursor:" in result.output
    assert "cursor-token-2" in result.output
    assert created[0].init_kwargs["silent"] is True
    assert created[0].start_kwargs["load_existing"] is False
    assert created[0].start_kwargs["create_if_missing"] is False
    assert created[0].list_kwargs == {"cwd": None, "cursor": None}
    assert created[0].stopped is True


def test_sessions_list_renders_empty_agent_response(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = _install_list_agent(
        monkeypatch, response=_agent_sessions_response([], next_cursor=None)
    )

    result = _invoke(["-a", "fake-agent", "-C", str(tmp_path), "sessions", "list"])

    assert result.exit_code == 0
    assert "No sessions found" in result.output
    assert "Next cursor:" not in result.output
    assert created[0].stopped is True


def test_sessions_list_filter_cwd_relative_to_effective_cwd(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "workspace"
    caller = tmp_path / "caller"
    target.mkdir()
    caller.mkdir()
    monkeypatch.chdir(caller)
    created = _install_list_agent(monkeypatch, response=_agent_sessions_response())

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "sessions",
            "list",
            "--filter-cwd",
            "subproject",
            "--cursor",
            "cursor-1",
        ]
    )

    assert result.exit_code == 0
    assert created[0].list_kwargs == {
        "cwd": str((target / "subproject").resolve(strict=False)),
        "cursor": "cursor-1",
    }


def test_sessions_list_filter_cwd_absolute_path(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "workspace"
    other = tmp_path / "other-repo"
    target.mkdir()
    other.mkdir()
    created = _install_list_agent(monkeypatch, response=_agent_sessions_response())

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "sessions",
            "list",
            "--filter-cwd",
            str(other),
        ]
    )

    assert result.exit_code == 0
    assert created[0].list_kwargs == {
        "cwd": str(other.resolve(strict=False)),
        "cursor": None,
    }


@pytest.mark.parametrize(
    "supports,response",
    [(False, None), (True, None)],
    ids=["unsupported-capability", "list-returns-none"],
)
def test_sessions_list_falls_back_to_local_sessions(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    supports: bool,
    response: acp_schema.ListSessionsResponse | None,
) -> None:
    _save_session("fake-agent", tmp_path, "local-fallback", "sid-local")
    created = _install_list_agent(monkeypatch, supports=supports, response=response)

    result = _invoke(["-a", "fake-agent", "-C", str(tmp_path), "sessions", "list"])

    assert result.exit_code == 0
    assert "does not support session/list; showing local sessions." in result.output
    assert "local-fallback" in result.output
    assert created[0].stopped is True
    if not supports:
        assert created[0].list_kwargs is None


@pytest.mark.parametrize(
    "phase,error",
    [
        ("start", RuntimeError("spawn boom")),
        ("start", OSError("exec failed")),
        ("list", RequestError(-32602, "invalid cursor")),
    ],
    ids=["start-runtime", "start-oserror", "list-request-error"],
)
def test_sessions_list_agent_errors_exit_1(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    error: BaseException,
) -> None:
    created = _install_list_agent(
        monkeypatch,
        response=_agent_sessions_response(),
        start_error=error if phase == "start" else None,
        list_error=error if phase == "list" else None,
    )

    result = _invoke(["-a", "fake-agent", "-C", str(tmp_path), "sessions", "list"])

    assert result.exit_code == 1
    assert str(error) in result.output
    assert created[0].stopped is True


def test_sessions_list_help_lists_new_flags(cli_env: Path) -> None:
    result = _invoke(["sessions", "list", "--help"])

    assert result.exit_code == 0
    plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--local" in plain_output
    assert "--filter-cwd" in plain_output
    assert "--cursor" in plain_output


def test_sessions_show_scopes_to_cwd(cli_env: Path, tmp_path: Path) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), "sessions", "show", "target-session"]
    )

    assert result.exit_code == 0
    assert "target-session" in result.output


class _FakeAgent:
    delete_result: bool = True
    close_result: bool = True

    def __init__(self, **_kwargs: object) -> None:
        self.session_id: str | None = None
        self.start_kwargs: dict[str, object] = {}
        self.close_session_calls = 0
        self.deleted_session_ids: list[str | None] = []

    async def start(self, **kwargs: object) -> None:
        self.start_kwargs = kwargs
        target = kwargs.get("target")
        self.session_id = target if isinstance(target, str) else None

    async def close_session(self) -> bool:
        self.close_session_calls += 1
        return self.close_result

    async def delete_session(self, session_id: str | None = None) -> bool:
        self.deleted_session_ids.append(session_id)
        return self.delete_result

    async def stop(self) -> None:
        pass


class _StaleAgent(_FakeAgent):
    """Fake agent whose stored session no longer exists agent-side."""

    async def start(self, **kwargs: object) -> None:
        self.start_kwargs = kwargs
        self.session_id = None


class _UndeletableAgent(_FakeAgent):
    """Fake agent that does not support session/delete."""

    delete_result = False


class _UnclosableAgent(_FakeAgent):
    """Fake agent that does not support session/close."""

    close_result = False


class _LocalOnlyAgent(_UnclosableAgent):
    """Fake agent that supports neither session/close nor session/delete."""

    delete_result = False


def test_sessions_close_scopes_lookup_and_removal(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")
    created: list[_FakeAgent] = []

    def factory(**_kwargs: object) -> _FakeAgent:
        agent = _FakeAgent()
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), "sessions", "close", "target-session"]
    )

    assert result.exit_code == 0
    assert "closed and removed" in result.output
    assert created[0].start_kwargs["create_if_missing"] is False
    assert created[0].close_session_calls == 1
    assert created[0].deleted_session_ids == []
    assert (
        session_store.get_entry("fake-agent", str(target.resolve()), "target-session")
        is None
    )


def test_sessions_close_unsupported_removes_local_entry(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")
    created: list[_UnclosableAgent] = []

    def factory(**_kwargs: object) -> _UnclosableAgent:
        agent = _UnclosableAgent()
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), "sessions", "close", "target-session"]
    )

    assert result.exit_code == 0
    assert (
        "local entry removed (server-side close not supported or failed)"
        in result.output
    )
    assert created[0].close_session_calls == 1
    assert (
        session_store.get_entry("fake-agent", str(target.resolve()), "target-session")
        is None
    )


def test_sessions_close_delete_unsupported_reports_local_only(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")
    created: list[_LocalOnlyAgent] = []

    def factory(**_kwargs: object) -> _LocalOnlyAgent:
        agent = _LocalOnlyAgent()
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "sessions",
            "close",
            "--delete",
            "target-session",
        ]
    )

    assert result.exit_code == 0
    assert (
        "local entry removed "
        "(server-side close and delete not supported or failed)" in result.output
    )
    assert created[0].close_session_calls == 1
    assert created[0].deleted_session_ids == ["sid-target"]
    assert (
        session_store.get_entry("fake-agent", str(target.resolve()), "target-session")
        is None
    )


def test_sessions_close_entry_without_session_id_removes_entry_without_agent(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "")
    monkeypatch.setattr(
        "acpterm.cli.ACPAgent",
        lambda **_kwargs: pytest.fail("close must not spawn an agent"),
    )

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), "sessions", "close", "target-session"]
    )

    assert result.exit_code == 0
    assert "stale entry removed" in result.output
    assert (
        session_store.get_entry("fake-agent", str(target.resolve()), "target-session")
        is None
    )


def test_sessions_close_stale_entry_skips_agent_close(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-dead")
    created: list[_StaleAgent] = []

    def factory(**_kwargs: object) -> _StaleAgent:
        agent = _StaleAgent()
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), "sessions", "close", "target-session"]
    )

    assert result.exit_code == 0
    assert "stale entry removed" in result.output
    assert "closed and removed" not in result.output
    assert "Could not resume" not in result.output
    assert created[0].start_kwargs["create_if_missing"] is False
    assert created[0].close_session_calls == 0
    assert (
        session_store.get_entry("fake-agent", str(target.resolve()), "target-session")
        is None
    )


def test_sessions_close_delete_removes_session_on_agent(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")
    created: list[_FakeAgent] = []

    def factory(**_kwargs: object) -> _FakeAgent:
        agent = _FakeAgent()
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "sessions",
            "close",
            "--delete",
            "target-session",
        ]
    )

    assert result.exit_code == 0
    assert "deleted and removed" in result.output
    assert created[0].deleted_session_ids == ["sid-target"]
    assert (
        session_store.get_entry("fake-agent", str(target.resolve()), "target-session")
        is None
    )


def test_sessions_close_delete_falls_back_when_unsupported(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")
    created: list[_UndeletableAgent] = []

    def factory(**_kwargs: object) -> _UndeletableAgent:
        agent = _UndeletableAgent()
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "sessions",
            "close",
            "--delete",
            "target-session",
        ]
    )

    assert result.exit_code == 0
    assert "closed and removed (server-side delete not supported or failed)" in (
        result.output
    )
    assert created[0].deleted_session_ids == ["sid-target"]
    assert (
        session_store.get_entry("fake-agent", str(target.resolve()), "target-session")
        is None
    )


def test_sessions_close_delete_stale_entry_still_deletes_on_agent(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-dead")
    created: list[_StaleAgent] = []

    def factory(**_kwargs: object) -> _StaleAgent:
        agent = _StaleAgent()
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "sessions",
            "close",
            "--delete",
            "target-session",
        ]
    )

    assert result.exit_code == 0
    assert "deleted and removed" in result.output
    assert created[0].close_session_calls == 0
    assert created[0].deleted_session_ids == ["sid-dead"]
    assert (
        session_store.get_entry("fake-agent", str(target.resolve()), "target-session")
        is None
    )


def test_sessions_close_help_lists_delete(cli_env: Path) -> None:
    result = _invoke(["sessions", "close", "--help"])

    assert result.exit_code == 0
    plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--delete" in plain_output
    assert "delete the session on the agent" in plain_output


def _session_entry(
    agent: str,
    cwd: Path,
    name: str,
    session_id: str,
    *,
    last_used_at: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "agent_name": agent,
        "cwd": str(cwd.resolve()),
        "name": name,
        "session_id": session_id,
    }
    if created_at is not None:
        entry["created_at"] = created_at
    if last_used_at is not None:
        entry["last_used_at"] = last_used_at
    return entry


def _write_sessions(cli_env: Path, entries: list[dict[str, Any]]) -> Path:
    path = cli_env / "sessions.json"
    path.write_text(
        json.dumps({f"{e['agent_name']}:{e['cwd']}:{e['name']}": e for e in entries}),
        encoding="utf-8",
    )
    return path


def _utc_ago(*, days: int) -> str:
    from datetime import datetime, timedelta, UTC

    return (datetime.now(UTC) - timedelta(days=days)).isoformat()


def test_sessions_prune_older_than_filters_and_removes(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    other = tmp_path / "other-repo"
    target.mkdir()
    other.mkdir()
    _write_sessions(
        cli_env,
        [
            _session_entry(
                "fake-agent",
                target,
                "old",
                "sid-old",
                last_used_at=_utc_ago(days=40),
            ),
            _session_entry(
                "fake-agent",
                target,
                "recent",
                "sid-recent",
                last_used_at=_utc_ago(days=1),
            ),
            _session_entry(
                "fake-agent",
                other,
                "other-cwd",
                "sid-other-cwd",
                last_used_at=_utc_ago(days=40),
            ),
            _session_entry(
                "other-agent",
                target,
                "other-agent",
                "sid-other-agent",
                last_used_at=_utc_ago(days=40),
            ),
        ],
    )
    monkeypatch.setattr(
        "acpterm.cli.ACPAgent",
        lambda **_kwargs: pytest.fail("prune must not spawn an agent"),
    )

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "sessions",
            "prune",
            "--older-than",
            "30",
        ]
    )

    assert result.exit_code == 0
    assert "Pruned Sessions — fake-agent" in result.output
    assert "old" in result.output
    assert "Pruned 1 session(s)." in result.output
    remaining = json.loads((cli_env / "sessions.json").read_text(encoding="utf-8"))
    assert f"fake-agent:{target.resolve()}:old" not in remaining
    assert f"fake-agent:{target.resolve()}:recent" in remaining
    assert f"fake-agent:{other.resolve()}:other-cwd" in remaining
    assert f"other-agent:{target.resolve()}:other-agent" in remaining


@pytest.mark.parametrize(
    ("before", "timestamp", "expect_match"),
    [
        ("2026-01-01", "2025-12-31T23:59:59Z", True),
        ("2026-01-01", "2026-01-01T00:00:00+00:00", False),
        ("2026-01-01T12:00:00+02:00", "2026-01-01T09:30:00Z", True),
        ("2026-01-01T12:00:00Z", "2026-01-01T14:00:00+02:00", False),
    ],
    ids=["naive-date", "boundary", "offset-cutoff", "zulu-cutoff"],
)
def test_sessions_prune_before_parses_timestamps(
    cli_env: Path,
    tmp_path: Path,
    before: str,
    timestamp: str,
    expect_match: bool,
) -> None:
    _write_sessions(
        cli_env,
        [
            _session_entry(
                "fake-agent",
                tmp_path,
                "entry",
                "sid-entry",
                last_used_at=timestamp,
            )
        ],
    )

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "sessions",
            "prune",
            "--before",
            before,
            "--dry-run",
        ]
    )

    assert result.exit_code == 0
    if expect_match:
        assert "entry" in result.output
        assert "Would prune 1 session(s) (dry run; no changes made)." in result.output
    else:
        assert "No sessions would be pruned." in result.output


def test_sessions_prune_dry_run_does_not_mutate_store(
    cli_env: Path, tmp_path: Path
) -> None:
    path = _write_sessions(
        cli_env,
        [
            _session_entry(
                "fake-agent",
                tmp_path,
                "old",
                "sid-old",
                last_used_at=_utc_ago(days=40),
            ),
            _session_entry(
                "fake-agent",
                tmp_path,
                "recent",
                "sid-recent",
                last_used_at=_utc_ago(days=1),
            ),
        ],
    )
    original = path.read_text(encoding="utf-8")

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "sessions",
            "prune",
            "--older-than",
            "30",
            "--dry-run",
        ]
    )

    assert result.exit_code == 0
    assert "Sessions to Prune (dry run) — fake-agent" in result.output
    assert "Would prune 1 session(s) (dry run; no changes made)." in result.output
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    ("dry_run", "expected"),
    [
        (False, "No sessions pruned."),
        (True, "No sessions would be pruned."),
    ],
    ids=["prune", "dry-run"],
)
def test_sessions_prune_text_reports_no_matches(
    cli_env: Path,
    tmp_path: Path,
    dry_run: bool,
    expected: str,
) -> None:
    _write_sessions(
        cli_env,
        [
            _session_entry(
                "fake-agent",
                tmp_path,
                "recent",
                "sid-recent",
                last_used_at=_utc_ago(days=1),
            )
        ],
    )
    args = [
        "-a",
        "fake-agent",
        "-C",
        str(tmp_path),
        "sessions",
        "prune",
        "--older-than",
        "30",
    ]
    if dry_run:
        args.append("--dry-run")

    result = _invoke(args)

    assert result.exit_code == 0
    assert expected in result.output


def test_sessions_prune_quiet_prints_matching_name_and_id(
    cli_env: Path, tmp_path: Path
) -> None:
    _write_sessions(
        cli_env,
        [
            _session_entry(
                "fake-agent",
                tmp_path,
                "old",
                "sid-old",
                last_used_at=_utc_ago(days=40),
            )
        ],
    )

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "quiet",
            "sessions",
            "prune",
            "--older-than",
            "30",
            "--dry-run",
        ]
    )

    assert result.exit_code == 0
    assert result.stdout == "old\tsid-old\n"


def test_sessions_prune_quiet_prints_nothing_when_no_matches(
    cli_env: Path, tmp_path: Path
) -> None:
    _write_sessions(
        cli_env,
        [
            _session_entry(
                "fake-agent",
                tmp_path,
                "recent",
                "sid-recent",
                last_used_at=_utc_ago(days=1),
            )
        ],
    )

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "quiet",
            "sessions",
            "prune",
            "--older-than",
            "30",
        ]
    )

    assert result.exit_code == 0
    assert result.stdout == ""


def test_sessions_prune_json_output_shape(cli_env: Path, tmp_path: Path) -> None:
    from datetime import datetime, timedelta, UTC

    _write_sessions(
        cli_env,
        [
            _session_entry(
                "fake-agent",
                tmp_path,
                "old",
                "sid-old",
                created_at="2025-01-01T00:00:00+00:00",
                last_used_at=_utc_ago(days=40),
            )
        ],
    )
    lower = datetime.now(UTC) - timedelta(days=30, seconds=5)
    upper = datetime.now(UTC) - timedelta(days=30) + timedelta(seconds=5)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "json",
            "sessions",
            "prune",
            "--older-than",
            "30",
            "--dry-run",
        ]
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["agent"] == "fake-agent"
    assert payload["cwd"] == str(tmp_path.resolve())
    assert payload["dry_run"] is True
    assert payload["count"] == 1
    cutoff = datetime.fromisoformat(payload["cutoff"])
    assert lower <= cutoff <= upper
    assert payload["pruned"] == [
        {
            "name": "old",
            "session_id": "sid-old",
            "agent_name": "fake-agent",
            "cwd": str(tmp_path.resolve()),
            "created_at": "2025-01-01T00:00:00+00:00",
            "last_used_at": payload["pruned"][0]["last_used_at"],
        }
    ]


@pytest.mark.parametrize(
    ("extra_args", "expected_fragment"),
    [
        ([], "--older-than"),
        (["--before", "not-a-date"], "before"),
        (["--before", "2026-02-30"], "before"),
        (["--older-than", "-1"], "older-than"),
        (["--older-than", "abc"], "Invalid value"),
        (["--older-than", "1", "--before", "2026-01-01"], "Cannot combine"),
    ],
    ids=[
        "missing",
        "invalid-before",
        "impossible-date",
        "negative-days",
        "non-integer",
        "combined",
    ],
)
def test_sessions_prune_invalid_input_exits_2_without_mutation(
    cli_env: Path,
    tmp_path: Path,
    extra_args: list[str],
    expected_fragment: str,
) -> None:
    path = _write_sessions(
        cli_env,
        [
            _session_entry(
                "fake-agent",
                tmp_path,
                "old",
                "sid-old",
                last_used_at="2020-01-01T00:00:00+00:00",
            )
        ],
    )
    original = path.read_text(encoding="utf-8")

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "sessions",
            "prune",
            *extra_args,
        ]
    )

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert expected_fragment in result.output
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("output_format", ["quiet", "json"])
def test_sessions_prune_validation_errors_use_stderr_in_machine_formats(
    cli_env: Path,
    tmp_path: Path,
    output_format: str,
) -> None:
    path = _write_sessions(
        cli_env,
        [
            _session_entry(
                "fake-agent",
                tmp_path,
                "old",
                "sid-old",
                last_used_at="2020-01-01T00:00:00+00:00",
            )
        ],
    )
    original = path.read_text(encoding="utf-8")

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            output_format,
            "sessions",
            "prune",
            "--before",
            "not-a-date",
        ]
    )

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert result.stdout == ""
    assert "error:" in result.stderr
    assert "before" in result.stderr
    assert path.read_text(encoding="utf-8") == original


def test_sessions_prune_validates_before_requiring_agent(cli_env: Path) -> None:
    result = _invoke(["sessions", "prune", "--before", "not-a-date"])

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert "before" in result.output
    assert "no agent specified" not in result.output


def test_sessions_prune_help_lists_flags(cli_env: Path) -> None:
    result = _invoke(["sessions", "prune", "--help"])

    assert result.exit_code == 0
    plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--older-than" in plain_output
    assert "--before" in plain_output
    assert "--dry-run" in plain_output


def test_resume_uses_cwd_for_latest_lookup(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(["-a", "fake-agent", "-C", str(target), "-r", "prompt", "hello"])

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["session_name"] == "target-session"


def test_prompt_forwards_project_root_without_changing_process_cwd(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    caller = tmp_path / "caller"
    target.mkdir()
    caller.mkdir()
    (caller / "prompt.md").write_text("prompt from caller", encoding="utf-8")
    monkeypatch.chdir(caller)
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), "prompt", "--file", "prompt.md"]
    )

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    kwargs = run_prompt.await_args.kwargs
    assert kwargs["project_root"] == target.resolve()
    assert kwargs["prompt_text"] == "prompt from caller"
    assert Path.cwd() == caller


def test_models_set_forwards_cwd(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    set_model = AsyncMock(return_value=True)
    monkeypatch.setattr("acpterm.cli._set_model_on_agent", set_model)

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), "models", "set", "gpt-test"]
    )

    assert result.exit_code == 0
    set_model.assert_awaited_once_with(
        "fake-agent",
        str(target.resolve()),
        "default",
        "gpt-test",
        False,
        additional_directories=None,
        mcp_servers=[],
        sandbox_override=None,
        quiet=False,
    )


def test_modes_set_forwards_cwd(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    set_mode = AsyncMock(return_value=True)
    monkeypatch.setattr("acpterm.cli._set_mode_on_agent", set_mode)

    result = _invoke(["-a", "fake-agent", "-C", str(target), "modes", "set", "code"])

    assert result.exit_code == 0
    set_mode.assert_awaited_once_with(
        "fake-agent",
        str(target.resolve()),
        "default",
        "code",
        False,
        additional_directories=None,
        mcp_servers=[],
        sandbox_override=None,
        quiet=False,
    )


class _FakeSetConfigOptionAgent:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.agent_binary = kwargs.get("agent_binary", "fake-agent")
        self.session_id: str | None = None
        self.start_kwargs: dict[str, Any] = {}
        self.set_calls: list[tuple[str, str | bool]] = []
        self.stopped = False
        self.next_session_id: str | None = None
        self.set_error: Exception | None = None
        self.response_options: list[Any] | None = None

    async def start(self, **kwargs: Any) -> None:
        self.start_kwargs = kwargs
        target = kwargs.get("target")
        self.session_id = self.next_session_id or (
            target if isinstance(target, str) else None
        )

    async def set_config_option(self, config_id: str, value: str | bool) -> None:
        self.set_calls.append((config_id, value))
        if self.set_error is not None:
            raise self.set_error
        if self.response_options is not None:
            agent_cache.store(self.agent_binary, config_options=self.response_options)

    async def stop(self) -> None:
        self.stopped = True


def _config_option_dicts() -> list[dict[str, Any]]:
    return [
        {
            "id": "thought_level",
            "name": "Thought Level",
            "type": "select",
            "current_value": "medium",
            "options": [
                {"id": "low", "name": "Low"},
                {"id": "medium", "name": "Medium"},
                {"id": "high", "name": "High"},
            ],
        },
        {
            "id": "auto_approve",
            "name": "Auto Approve",
            "type": "boolean",
            "current_value": False,
            "options": [],
        },
    ]


def _install_set_config_option_agent(
    monkeypatch: pytest.MonkeyPatch,
    *,
    next_session_id: str | None = None,
    set_error: Exception | None = None,
    response_options: list[Any] | None = None,
    patch_config_options: bool = True,
) -> list[_FakeSetConfigOptionAgent]:
    created: list[_FakeSetConfigOptionAgent] = []

    def factory(**kwargs: Any) -> _FakeSetConfigOptionAgent:
        agent = _FakeSetConfigOptionAgent(**kwargs)
        agent.next_session_id = next_session_id
        agent.set_error = set_error
        agent.response_options = response_options
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)
    if patch_config_options:
        monkeypatch.setattr(
            "acpterm.cli.agent_cache.get_config_options",
            lambda _agent: _config_option_dicts(),
        )
    return created


def test_options_set_select_option_reconnects_and_echoes(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "work", "sid-saved")
    created = _install_set_config_option_agent(monkeypatch)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "-s",
            "work",
            "options",
            "set",
            "thought_level",
            "high",
        ]
    )

    assert result.exit_code == 0
    assert result.stderr == ""
    assert result.stdout == (
        "Config option 'thought_level' set to 'high' for session 'work'.\n"
    )
    agent = created[0]
    assert agent.kwargs["project_root"] == target.resolve()
    assert agent.kwargs["silent"] is True
    assert agent.start_kwargs == {"target": "sid-saved", "load_existing": True}
    assert agent.set_calls == [("thought_level", "high")]
    assert agent.stopped is True


@pytest.mark.parametrize(
    ("raw_value", "expected_value", "display_value"),
    [
        ("true", True, "true"),
        ("TRUE", True, "true"),
        ("false", False, "false"),
        ("False", False, "false"),
    ],
    ids=["true", "upper-true", "false", "mixed-false"],
)
def test_options_set_coerces_boolean_options(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_value: str,
    expected_value: bool,
    display_value: str,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "default", "sid-saved")
    created = _install_set_config_option_agent(monkeypatch)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "options",
            "set",
            "auto_approve",
            raw_value,
        ]
    )

    assert result.exit_code == 0
    assert result.stderr == ""
    assert result.stdout == (
        "Config option 'auto_approve' set to"
        f" '{display_value}' for session 'default'.\n"
    )
    assert created[0].set_calls == [("auto_approve", expected_value)]


def test_options_set_refreshes_sibling_options_in_cache(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("acpterm.agent_cache.CACHE_FILE", tmp_path / "cache.json")
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "default", "sid-saved")
    agent_cache.store(
        "fake-agent",
        config_options=[
            acp_schema.SessionConfigOptionSelect(
                id="thought_level",
                name="Thought Level",
                current_value="medium",
                options=[
                    acp_schema.SessionConfigSelectOption(value="high", name="High")
                ],
            ),
            acp_schema.SessionConfigOptionBoolean(
                id="auto_approve",
                name="Auto Approve",
                current_value=False,
            ),
        ],
    )
    created = _install_set_config_option_agent(
        monkeypatch,
        response_options=[
            acp_schema.SessionConfigOptionSelect(
                id="thought_level",
                name="Thought Level",
                current_value="high",
                options=[
                    acp_schema.SessionConfigSelectOption(value="high", name="High")
                ],
            ),
            acp_schema.SessionConfigOptionBoolean(
                id="auto_approve",
                name="Auto Approve",
                current_value=True,
            ),
        ],
        patch_config_options=False,
    )

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "options",
            "set",
            "thought_level",
            "high",
        ]
    )

    assert result.exit_code == 0
    options = {
        option["id"]: option["current_value"]
        for option in agent_cache.get_config_options("fake-agent") or []
    }
    assert options == {"thought_level": "high", "auto_approve": True}
    assert created[0].set_calls == [("thought_level", "high")]


@pytest.mark.parametrize(
    ("key", "value", "expected_fragment"),
    [
        (
            "thought_levl",
            "high",
            "Config option 'thought_levl' is not recognized for agent"
            " 'fake-agent'. Did you mean 'thought_level'?",
        ),
        (
            "zzz",
            "high",
            "Config option 'zzz' is not recognized for agent 'fake-agent'."
            " Available options: thought_level, auto_approve",
        ),
        (
            "thought_level",
            "hgh",
            "Config option 'thought_level' value 'hgh' is not recognized for"
            " agent 'fake-agent'. Did you mean 'high'?",
        ),
        (
            "thought_level",
            "zzz",
            "Config option 'thought_level' value 'zzz' is not recognized for"
            " agent 'fake-agent'. Available values: low, medium, high",
        ),
        (
            "auto_approve",
            "yes",
            "Boolean option 'auto_approve' expects 'true' or 'false', got 'yes'.",
        ),
    ],
    ids=[
        "unknown-key-fuzzy",
        "unknown-key-available",
        "bad-select-fuzzy",
        "bad-select-available",
        "bad-boolean",
    ],
)
def test_options_set_rejects_invalid_key_and_value_without_protocol_call(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: str,
    expected_fragment: str,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "default", "sid-saved")
    created = _install_set_config_option_agent(monkeypatch)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "options",
            "set",
            key,
            value,
        ]
    )

    assert result.exit_code == 1
    assert result.stderr == f"{expected_fragment}\n"
    assert created[0].set_calls == []
    assert created[0].stopped is True


def test_options_set_missing_session_exits_4_without_spawning(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()

    def factory(**_kwargs: object) -> Any:
        raise AssertionError("agent should not be spawned without a saved session")

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "options",
            "set",
            "thought_level",
            "high",
        ]
    )

    assert result.exit_code == ExitCode.SESSION_NOT_FOUND
    assert result.stderr == (
        f"Session 'default' not found for fake-agent in {target.resolve()}."
        " Start a session with 'acpterm prompt' first (or pass '--config key=value'"
        " to 'prompt').\n"
    )


def test_options_set_without_agent_exits_2(cli_env: Path) -> None:
    result = _invoke(["options", "set", "thought_level", "high"])

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert "no agent specified" in result.stderr


@pytest.mark.parametrize(
    ("error", "expected_fragment"),
    [
        (
            RequestError.method_not_found("session/set_config_option"),
            "Error: Agent 'fake-agent' does not support changing configuration"
            " options via the standard protocol"
            " (method not found: session/set_config_option).",
        ),
        (
            RequestError(-32601, "unknown method"),
            "Error: Agent 'fake-agent' does not support changing configuration"
            " options via the standard protocol"
            " (method not found: session/set_config_option).",
        ),
        (
            RuntimeError("transport exploded"),
            "Error setting config option 'thought_level': transport exploded",
        ),
    ],
    ids=["method-not-found-text", "method-not-found-code", "runtime-error"],
)
def test_options_set_protocol_errors_exit_1_and_stop_agent(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_fragment: str,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "default", "sid-saved")
    created = _install_set_config_option_agent(monkeypatch, set_error=error)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "options",
            "set",
            "thought_level",
            "high",
        ]
    )

    assert result.exit_code == 1
    assert result.stderr == f"{expected_fragment}\n"
    assert created[0].stopped is True


def test_options_set_forwards_cwd_and_add_dir(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    docs = tmp_path / "docs"
    target.mkdir()
    docs.mkdir()
    setter = AsyncMock(return_value=_SetConfigOptionResult(ok=True, value="high"))
    monkeypatch.setattr("acpterm.cli._set_config_option_on_agent", setter)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--add-dir",
            str(docs),
            "options",
            "set",
            "thought_level",
            "high",
        ]
    )

    assert result.exit_code == 0
    setter.assert_awaited_once_with(
        "fake-agent",
        str(target.resolve()),
        "default",
        "thought_level",
        "high",
        False,
        additional_directories=[docs.resolve()],
        mcp_servers=[],
        sandbox_override=None,
        quiet=False,
    )


@pytest.mark.asyncio
async def test_set_config_option_on_agent_persists_stale_id_fallback(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    cwd = str(target.resolve())
    _save_session("fake-agent", target, "work", "sid-stale")
    created = _install_set_config_option_agent(
        monkeypatch, next_session_id="sid-fallback"
    )

    assert await _set_config_option_on_agent(
        "fake-agent", cwd, "work", "thought_level", "high"
    ) == _SetConfigOptionResult(ok=True, value="high")

    assert session_store.get("fake-agent", cwd, "work") == "sid-fallback"
    assert created[0].stopped is True


def test_options_set_success_does_not_revalidate_post_write_response(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("acpterm.agent_cache.CACHE_FILE", tmp_path / "cache.json")
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "default", "sid-saved")
    agent_cache.store(
        "fake-agent",
        config_options=[
            acp_schema.SessionConfigOptionSelect(
                id="thought_level",
                name="Thought Level",
                current_value="medium",
                options=[
                    acp_schema.SessionConfigSelectOption(value="high", name="High")
                ],
            )
        ],
    )
    created = _install_set_config_option_agent(
        monkeypatch,
        response_options=[
            acp_schema.SessionConfigOptionBoolean(
                id="thought_level",
                name="Thought Level",
                current_value=True,
            )
        ],
        patch_config_options=False,
    )

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "options",
            "set",
            "thought_level",
            "high",
        ]
    )

    assert result.exit_code == 0, (result.stdout, result.stderr)
    assert result.stderr == ""
    assert result.stdout == (
        "Config option 'thought_level' set to 'high' for session 'default'.\n"
    )
    assert created[0].set_calls == [("thought_level", "high")]


def test_options_set_sanitizes_agent_sourced_validation_diagnostics(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "default", "sid-saved")
    poisoned_id = "thought_levl\x1b]52;c;AAAA\x07"
    _install_set_config_option_agent(monkeypatch, patch_config_options=False)
    monkeypatch.setattr(
        "acpterm.cli.agent_cache.get_config_options",
        lambda _agent: [{"id": poisoned_id, "type": "select", "options": []}],
    )

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "options",
            "set",
            "thought_levl",
            "high",
        ]
    )

    assert result.exit_code == 1
    assert "\x1b" not in result.stderr
    assert "\x07" not in result.stderr
    assert "\\x1b]52;c;AAAA\\x07" in result.stderr


def test_options_set_sanitizes_protocol_error_diagnostics(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "default", "sid-saved")
    created = _install_set_config_option_agent(
        monkeypatch, set_error=RuntimeError("bad\x1b]52;c;AAAA\x07agent")
    )

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "options",
            "set",
            "thought_level",
            "high",
        ]
    )

    assert result.exit_code == 1
    assert "\x1b" not in result.stderr
    assert "\x07" not in result.stderr
    assert "\\x1b]52;c;AAAA\\x07" in result.stderr
    assert created[0].stopped is True


def test_options_list_displays_select_and_boolean_options(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    options = [
        {
            "id": "model",
            "name": "Model",
            "type": "select",
            "current_value": "pro",
            "options": [{"id": "flash"}, {"id": "pro"}],
        },
        {
            "id": "thought_level",
            "name": "Thought Level",
            "type": "select",
            "current_value": "medium",
            "options": [{"id": "low"}, {"id": "medium"}, {"id": "high"}],
        },
        {
            "id": "auto_approve",
            "name": "Auto Approve",
            "type": "boolean",
            "current_value": False,
        },
    ]
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr(
        "acpterm.cli.agent_cache.get_config_options", lambda _agent: options
    )

    result = _invoke(["-a", "fake-agent", "options", "list"])

    assert result.exit_code == 0
    assert "Config Options — fake-agent" in result.output
    for expected in [
        "ID",
        "Name",
        "Type",
        "Current",
        "Values",
        "model",
        "flash, pro",
        "thought_level",
        "Thought Level",
        "select",
        "medium",
        "low, medium, high",
        "auto_approve",
        "boolean",
        "false",
        "true, false",
    ]:
        assert expected in result.output


@pytest.mark.parametrize(
    ("current", "expected"),
    [(True, "true"), (False, "false")],
    ids=["true", "false"],
)
def test_options_list_renders_boolean_current_value(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    current: bool,
    expected: str,
) -> None:
    options = [
        {
            "id": "auto_approve",
            "name": "Auto Approve",
            "type": "boolean",
            "current_value": current,
        }
    ]
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr(
        "acpterm.cli.agent_cache.get_config_options", lambda _agent: options
    )

    result = _invoke(["-a", "fake-agent", "options", "list"])

    assert result.exit_code == 0
    rows = [line for line in result.output.splitlines() if "auto_approve" in line]
    assert len(rows) == 1
    cells = [cell.strip() for cell in rows[0].split("│")]
    assert cells[4] == expected


@pytest.mark.parametrize(
    ("option", "expected_values"),
    [
        (
            {
                "id": "thought_level",
                "type": "select",
                "current_value": None,
                "options": None,
            },
            "",
        ),
        (
            {
                "id": "thought_level",
                "type": "select",
                "current_value": None,
                "options": [{"id": "low"}, {}, {"id": ""}, "junk"],
            },
            "low",
        ),
        (
            {
                "id": "thought_level",
                "type": "select",
                "current_value": None,
                "options": "low",
            },
            "",
        ),
    ],
    ids=["missing-options", "malformed-options", "non-list-options"],
)
def test_options_list_handles_missing_fields(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    option: dict[str, Any],
    expected_values: str,
) -> None:
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr(
        "acpterm.cli.agent_cache.get_config_options", lambda _agent: [option]
    )

    result = _invoke(["-a", "fake-agent", "options", "list"])

    assert result.exit_code == 0
    rows = [line for line in result.output.splitlines() if "thought_level" in line]
    assert len(rows) == 1
    cells = [cell.strip() for cell in rows[0].split("│")]
    assert cells[1] == "thought_level"
    assert cells[2] == "thought_level"
    assert cells[3] == "select"
    assert cells[4] == ""
    assert cells[5] == expected_values


@pytest.mark.parametrize("cached", [[], None], ids=["empty", "none"])
def test_options_list_with_empty_cache_prints_message(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch, cached: list[Any] | None
) -> None:
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr(
        "acpterm.cli.agent_cache.get_config_options", lambda _agent: cached
    )

    result = _invoke(["-a", "fake-agent", "options", "list"])

    assert result.exit_code == 0
    assert "No config options information available" in result.output


def test_options_list_without_agent_exits_2(cli_env: Path) -> None:
    result = _invoke(["options", "list"])

    assert result.exit_code == 2
    assert "no agent specified" in result.output


@pytest.mark.parametrize(
    ("command", "cache_getter", "cached_value"),
    [
        (["models", "list"], "get_config_options", []),
        (["modes", "list"], "get_modes", None),
        (["commands", "list"], "get_commands", []),
        (["options", "list"], "get_config_options", []),
    ],
)
def test_cache_refresh_forwards_cwd(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
    cache_getter: str,
    cached_value: object,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    fetch = AsyncMock()
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: False)
    monkeypatch.setattr("acpterm.cli._fetch_and_cache_agent_info", fetch)
    monkeypatch.setattr(
        f"acpterm.cli.agent_cache.{cache_getter}", lambda _agent: cached_value
    )

    result = _invoke(["-a", "fake-agent", "-C", str(target), *command])

    assert result.exit_code == 0
    assert fetch.await_args is not None
    assert fetch.await_args.kwargs["cwd"] == target.resolve()


class _FakeCachingConnection:
    def __init__(self) -> None:
        self.initialize = AsyncMock()
        self.new_session = AsyncMock(
            return_value=acp_schema.NewSessionResponse(
                session_id="", config_options=[], modes=None
            )
        )
        self.close_session = AsyncMock()
        self.close = AsyncMock()


class _FakeTransport:
    async def __aenter__(self) -> tuple[object, object, None]:
        return object(), object(), None

    async def __aexit__(self, *_exc: object) -> bool:
        return False


@pytest.mark.asyncio
async def test_fetch_and_cache_forwards_cwd_to_transport_and_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    conn = _FakeCachingConnection()
    spawn = MagicMock(return_value=_FakeTransport())
    monkeypatch.setattr(
        "acp.client.connection.ClientSideConnection", lambda *_a, **_k: conn
    )
    monkeypatch.setattr("acp.transports.spawn_stdio_transport", spawn)
    monkeypatch.setattr(
        "acpterm.config.resolve_agent_spawn",
        lambda _name: (["fake-agent"], {"FAKE": "1"}),
    )
    monkeypatch.setattr("acpterm.cli.agent_cache.store", lambda *_a, **_k: None)
    monkeypatch.setattr("acpterm.cli.asyncio.sleep", AsyncMock())

    await _fetch_and_cache_agent_info("fake-agent", cwd=target)

    assert spawn.call_args.kwargs["cwd"] == str(target.resolve())
    assert conn.new_session.await_args is not None
    assert conn.new_session.await_args.kwargs["cwd"] == str(target.resolve())


@pytest.mark.asyncio
async def test_fetch_and_cache_structured_agent_passes_argv_and_env_to_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeCachingConnection()
    spawn = MagicMock(return_value=_FakeTransport())
    monkeypatch.setattr(
        "acp.client.connection.ClientSideConnection", lambda *_a, **_k: conn
    )
    monkeypatch.setattr("acp.transports.spawn_stdio_transport", spawn)
    monkeypatch.setattr(
        "acpterm.config.resolve_agent_spawn",
        lambda _name: (
            ["opencode", "acp", "arg with space"],
            {"OPENAI_API_KEY": "ok", "PATH": "/bin"},
        ),
    )
    monkeypatch.setattr("acpterm.cli.agent_cache.store", lambda *_a, **_k: None)
    monkeypatch.setattr("acpterm.cli.asyncio.sleep", AsyncMock())

    await _fetch_and_cache_agent_info("fake-agent", cwd=tmp_path)

    assert spawn.call_args.args == ("opencode", "acp", "arg with space")
    assert spawn.call_args.kwargs["env"] == {
        "OPENAI_API_KEY": "ok",
        "PATH": "/bin",
    }
    assert spawn.call_args.kwargs["stderr"] == asyncio.subprocess.DEVNULL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("close", "expect_close"),
    [(acp_schema.SessionCloseCapabilities(), True), (None, False)],
    ids=["supported", "unsupported"],
)
async def test_fetch_and_cache_gates_close_on_session_capability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    close: acp_schema.SessionCloseCapabilities | None,
    expect_close: bool,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    conn = _FakeCachingConnection()
    conn.initialize.return_value = acp_schema.InitializeResponse(
        protocol_version=1,
        agent_capabilities=acp_schema.AgentCapabilities(
            session_capabilities=acp_schema.SessionCapabilities(close=close),
        ),
    )
    conn.new_session.return_value = acp_schema.NewSessionResponse(
        session_id="sid-cache", config_options=[], modes=None
    )
    monkeypatch.setattr(
        "acp.client.connection.ClientSideConnection", lambda *_a, **_k: conn
    )
    monkeypatch.setattr(
        "acp.transports.spawn_stdio_transport", lambda *_a, **_k: _FakeTransport()
    )
    monkeypatch.setattr(
        "acpterm.config.resolve_agent_spawn",
        lambda _name: (["fake-agent"], {"FAKE": "1"}),
    )
    monkeypatch.setattr("acpterm.cli.agent_cache.store", lambda *_a, **_k: None)
    monkeypatch.setattr("acpterm.cli.asyncio.sleep", AsyncMock())

    await _fetch_and_cache_agent_info("fake-agent", cwd=target)

    if expect_close:
        conn.close_session.assert_awaited_once_with(session_id="sid-cache")
    else:
        conn.close_session.assert_not_awaited()


def _context(params: dict[str, Any], parent: Any = None) -> Any:
    return cast("Any", SimpleNamespace(params=params, parent=parent))


def test_complete_session_uses_own_cwd_param(cli_env: Path, tmp_path: Path) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")

    names = complete_session(_context({"cwd": target, "agent": "fake-agent"}), "tar")

    assert names == ["target-session"]


def test_complete_session_uses_parent_cwd_param(cli_env: Path, tmp_path: Path) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")
    parent = _context({"cwd": target, "agent": "fake-agent"})

    names = complete_session(_context({"agent": "fake-agent"}, parent=parent), "tar")

    assert names == ["target-session"]


def test_complete_session_falls_back_to_shell_cwd(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _save_session("fake-agent", tmp_path, "shell-session", "sid-shell")

    names = complete_session(_context({"cwd": None}), "she")

    assert names == ["shell-session"]


def test_complete_session_falls_back_for_invalid_cwd(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _save_session("fake-agent", tmp_path, "shell-session", "sid-shell")

    names = complete_session(_context({"cwd": tmp_path / "missing"}), "she")

    assert names == ["shell-session"]


def test_readme_documents_cwd_option(cli_env: Path) -> None:
    readme = Path(__file__).parent.parent / "README.md"

    assert "`-C, --cwd <path>`" in readme.read_text(encoding="utf-8")


def test_options_help_lists_list(cli_env: Path) -> None:
    result = _invoke(["options", "--help"])

    assert result.exit_code == 0
    assert "list" in result.output
    assert "set" in result.output


def test_readme_documents_options_list(cli_env: Path) -> None:
    readme = Path(__file__).parent.parent / "README.md"

    assert "options list" in readme.read_text(encoding="utf-8")


def test_readme_documents_options_set(cli_env: Path) -> None:
    readme = Path(__file__).parent.parent / "README.md"

    assert "options set <key> <value>" in readme.read_text(encoding="utf-8")


def test_prompt_help_lists_fork_option(cli_env: Path) -> None:
    result = _invoke(["prompt", "--help"])

    assert result.exit_code == 0
    assert "--fork" in result.output


def test_readme_documents_fork_option(cli_env: Path) -> None:
    readme = Path(__file__).parent.parent / "README.md"

    assert "--fork" in readme.read_text(encoding="utf-8")


def test_readme_documents_exit_codes(cli_env: Path) -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")

    assert "## Exit Codes" in readme
    for value, name in [
        (0, "SUCCESS"),
        (1, "RUNTIME_ERROR"),
        (2, "USAGE_ERROR"),
        (3, "TIMEOUT"),
        (4, "SESSION_NOT_FOUND"),
        (5, "PERMISSION_DENIED"),
        (130, "INTERRUPTED"),
    ]:
        assert f"| `{value}` | `{name}` |" in readme


class _FakePromptAgent:
    """Minimal agent double whose prompt turn can fail on demand."""

    prompt_exception: BaseException | None = None
    session_id_after_start: str | None = "sid-new"

    def __init__(self, **_kwargs: object) -> None:
        self.session_id: str | None = None
        self.cancelled = False
        self.stopped = False

    async def start(self, **_kwargs: object) -> None:
        self.session_id = self.session_id_after_start

    async def send_prompt(self, _prompt_text: str, **_kwargs: object) -> None:
        if self.prompt_exception is not None:
            raise self.prompt_exception

    async def cancel(self) -> None:
        self.cancelled = True

    async def delete_session(self, _session_id: str | None = None) -> bool:
        return True

    async def stop(self) -> None:
        self.stopped = True


class _FakeCleanupAgent:
    """Agent double recording delete/stop order for ephemeral cleanup tests."""

    prompt_exception: BaseException | None = None
    delete_result: bool = True

    def __init__(self, **_kwargs: object) -> None:
        self.session_id: str | None = None
        self.calls: list[tuple[str, str | None]] = []

    async def start(self, **_kwargs: object) -> None:
        self.session_id = "sid-cleanup"

    async def send_prompt(self, _prompt_text: str, **_kwargs: object) -> None:
        if self.prompt_exception is not None:
            raise self.prompt_exception

    async def cancel(self) -> None:
        self.calls.append(("cancel", None))

    async def delete_session(self, session_id: str | None = None) -> bool:
        self.calls.append(("delete", session_id))
        return self.delete_result

    async def stop(self) -> None:
        self.calls.append(("stop", None))


def _install_cleanup_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> list[_FakeCleanupAgent]:
    created: list[_FakeCleanupAgent] = []

    def factory(**_kwargs: object) -> _FakeCleanupAgent:
        agent = _FakeCleanupAgent()
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)
    return created


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "delete_result", [True, False], ids=["supported", "unsupported"]
)
async def test_run_prompt_ephemeral_deletes_session_before_stop(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delete_result: bool,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    created = _install_cleanup_agent(monkeypatch)
    monkeypatch.setattr(_FakeCleanupAgent, "delete_result", delete_result)

    await _run_prompt("fake-agent", "hello", persist=False, project_root=target)

    assert created[0].calls == [("delete", None), ("stop", None)]


@pytest.mark.asyncio
async def test_run_prompt_persisted_does_not_delete_session(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    created = _install_cleanup_agent(monkeypatch)

    await _run_prompt("fake-agent", "hello", persist=True, project_root=target)

    assert created[0].calls == [("stop", None)]


@pytest.mark.asyncio
async def test_run_prompt_ephemeral_deletes_session_on_interrupt(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    created = _install_cleanup_agent(monkeypatch)
    monkeypatch.setattr(_FakeCleanupAgent, "prompt_exception", KeyboardInterrupt())
    monkeypatch.setattr("acpterm.cli.asyncio.sleep", AsyncMock())

    with pytest.raises(typer.Exit) as exit_info:
        await _run_prompt("fake-agent", "hello", persist=False, project_root=target)

    assert exit_info.value.exit_code == 130
    assert created[0].calls == [
        ("cancel", None),
        ("delete", None),
        ("stop", None),
    ]


@pytest.mark.asyncio
async def test_run_prompt_sigterm_cancels_cleans_up_and_exits_130(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    calls: list[tuple[str, None]] = []

    class _SigtermAgent:
        def __init__(self, **_kwargs: object) -> None:
            self.session_id: str | None = None

        async def start(self, **_kwargs: object) -> None:
            self.session_id = "sid-sigterm"

        async def send_prompt(self, _prompt_text: str, **_kwargs: object) -> None:
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.Future()

        async def cancel(self) -> None:
            calls.append(("cancel", None))

        async def delete_session(self, _session_id: str | None = None) -> bool:
            calls.append(("delete", None))
            return True

        async def stop(self) -> None:
            calls.append(("stop", None))

    monkeypatch.setattr("acpterm.cli.ACPAgent", _SigtermAgent)
    monkeypatch.setattr("acpterm.cli.asyncio.sleep", AsyncMock())

    loop = asyncio.get_running_loop()
    added: list[int] = []
    removed: list[int] = []
    original_add = loop.add_signal_handler
    original_remove = loop.remove_signal_handler

    def add_handler(sig: int, callback: Any, *args: Any) -> None:
        added.append(sig)
        original_add(sig, callback, *args)

    def remove_handler(sig: int) -> bool:
        removed.append(sig)
        return original_remove(sig)

    monkeypatch.setattr(loop, "add_signal_handler", add_handler)
    monkeypatch.setattr(loop, "remove_signal_handler", remove_handler)

    with pytest.raises(typer.Exit) as exit_info:
        await _run_prompt("fake-agent", "hello", persist=False, project_root=target)

    assert exit_info.value.exit_code == ExitCode.INTERRUPTED
    assert calls == [("cancel", None), ("delete", None), ("stop", None)]
    assert added == [signal.SIGTERM]
    assert removed == [signal.SIGTERM]


@pytest.mark.asyncio
async def test_run_prompt_duplicate_sigterm_ignored_during_cleanup(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    real_sleep = asyncio.sleep
    calls: list[tuple[str, None]] = []

    class _DoubleSigtermAgent:
        def __init__(self, **_kwargs: object) -> None:
            self.session_id: str | None = None

        async def start(self, **_kwargs: object) -> None:
            self.session_id = "sid-sigterm"

        async def send_prompt(self, _prompt_text: str, **_kwargs: object) -> None:
            os.kill(os.getpid(), signal.SIGTERM)
            await real_sleep(10)

        async def cancel(self) -> None:
            calls.append(("cancel", None))

        async def delete_session(self, _session_id: str | None = None) -> bool:
            calls.append(("delete", None))
            os.kill(os.getpid(), signal.SIGTERM)
            await real_sleep(0)
            return True

        async def stop(self) -> None:
            calls.append(("stop", None))

    monkeypatch.setattr("acpterm.cli.ACPAgent", _DoubleSigtermAgent)
    monkeypatch.setattr("acpterm.cli.asyncio.sleep", AsyncMock())

    with pytest.raises(typer.Exit) as exit_info:
        await _run_prompt("fake-agent", "hello", persist=False, project_root=target)

    assert exit_info.value.exit_code == ExitCode.INTERRUPTED
    assert calls == [("cancel", None), ("delete", None), ("stop", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc_type", "expected_exit"),
    [(KeyboardInterrupt, 130), (RuntimeError, 1)],
    ids=["interrupted", "failed_prompt"],
)
async def test_prompt_failure_still_persists_session(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_type: type[BaseException],
    expected_exit: int,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    monkeypatch.setattr("acpterm.cli.ACPAgent", _FakePromptAgent)
    monkeypatch.setattr(_FakePromptAgent, "prompt_exception", exc_type("boom"))
    monkeypatch.setattr("acpterm.cli.asyncio.sleep", AsyncMock())

    with pytest.raises(typer.Exit) as exit_info:
        await _run_prompt(
            "fake-agent",
            "hello",
            persist=True,
            project_root=target,
        )

    assert exit_info.value.exit_code == expected_exit
    assert (
        session_store.get("fake-agent", str(target.absolute()), "default") == "sid-new"
    )


class _FakeForkAgent:
    """Agent double that records the arguments forwarded to start()."""

    start_error: BaseException | None = None
    forked_session_id: str | None = "forked-sid"

    def __init__(self, **_kwargs: object) -> None:
        self.start_kwargs: dict[str, object] | None = None
        self.session_id: str | None = None
        self.stopped = False

    async def start(self, **kwargs: object) -> None:
        self.start_kwargs = kwargs
        if self.start_error is not None:
            raise self.start_error
        self.session_id = self.forked_session_id

    async def send_prompt(self, _prompt_text: str, **_kwargs: object) -> None:
        pass

    async def cancel(self) -> None:
        pass

    async def delete_session(self, _session_id: str | None = None) -> bool:
        return True

    async def stop(self) -> None:
        self.stopped = True


def _install_fork_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> list[_FakeForkAgent]:
    created: list[_FakeForkAgent] = []

    def factory(**kwargs: object) -> _FakeForkAgent:
        agent = _FakeForkAgent(**kwargs)
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)
    return created


def test_prompt_fork_resolves_saved_name_and_persists_under_new_name(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "base", "base-sid")
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "prompt",
            "--fork",
            "base",
            "-s",
            "review-pass",
            "hello",
        ]
    )

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    kwargs = run_prompt.await_args.kwargs
    assert kwargs["fork_from"] == "base-sid"
    assert kwargs["session_name"] == "review-pass"
    assert kwargs["persist"] is True


def test_prompt_fork_raw_id_with_ephemeral(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "prompt",
            "--fork",
            "raw-session-id",
            "-E",
            "hello",
        ]
    )

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    kwargs = run_prompt.await_args.kwargs
    assert kwargs["fork_from"] == "raw-session-id"
    assert kwargs["persist"] is False


def test_prompt_blank_fork_exits_2_without_spawning(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), "prompt", "--fork", "   ", "hello"]
    )

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert "[error]" in result.output
    run_prompt.assert_not_awaited()


def test_prompt_fork_with_resume_exits_2_without_spawning(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "base", "base-sid")
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "-r",
            "prompt",
            "--fork",
            "base",
            "-s",
            "branch",
            "hello",
        ]
    )

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert "--resume" in result.output
    run_prompt.assert_not_awaited()


def test_prompt_fork_same_session_name_without_ephemeral_exits_2(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "default", "default-sid")
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), "prompt", "--fork", "default", "hello"]
    )

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert "same session name" in result.output
    run_prompt.assert_not_awaited()

    ephemeral_result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "prompt",
            "--fork",
            "default",
            "-E",
            "hello",
        ]
    )

    assert ephemeral_result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["fork_from"] == "default-sid"
    assert run_prompt.await_args.kwargs["persist"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("persist", [True, False], ids=["persisted", "ephemeral"])
async def test_run_prompt_forwards_fork_and_persists_result(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    persist: bool,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    created = _install_fork_agent(monkeypatch)

    await _run_prompt(
        "fake-agent",
        "hello",
        session_name="branch",
        persist=persist,
        fork_from="src-sid",
        project_root=target,
    )

    assert created[0].start_kwargs is not None
    assert created[0].start_kwargs["fork_from"] == "src-sid"
    assert created[0].start_kwargs["load_existing"] is persist
    stored = session_store.get("fake-agent", str(target.absolute()), "branch")
    assert stored == ("forked-sid" if persist else None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_error", "expected_fragment"),
    [
        (
            RuntimeError("Agent 'fake-agent' does not support session/fork."),
            "session/fork",
        ),
        (RequestError(-32000, "Authentication required"), "Authentication required"),
        (OSError("Unable to spawn agent process"), "Unable to spawn agent process"),
    ],
    ids=["runtime-error", "request-error", "os-error"],
)
async def test_run_prompt_fork_start_error_exits_1_and_stops(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    start_error: Exception,
    expected_fragment: str,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    created = _install_fork_agent(monkeypatch)
    monkeypatch.setattr(_FakeForkAgent, "start_error", start_error)

    with pytest.raises(typer.Exit) as exit_info:
        await _run_prompt(
            "fake-agent",
            "hello",
            persist=False,
            fork_from="base-sid",
            project_root=target,
        )

    assert exit_info.value.exit_code == 1
    captured = capsys.readouterr().out
    assert "[error]" in captured
    assert captured.count("[error]") == 1
    assert expected_fragment in captured
    assert "Traceback" not in captured
    assert created[0].stopped is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_error", "expected_fragment"),
    [
        (
            ValueError(
                "Model 'bad' is not recognized for agent 'fake-agent'. Available models: good"
            ),
            "Model 'bad' is not recognized for agent 'fake-agent'",
        ),
        (
            RuntimeError("Failed to set model 'bad': rejected"),
            "Failed to set model 'bad': rejected",
        ),
    ],
    ids=["value-error", "runtime-error"],
)
async def test_run_prompt_override_start_error_exits_1_without_saving_or_sending(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    start_error: Exception,
    expected_fragment: str,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    created = _install_fork_agent(monkeypatch)
    monkeypatch.setattr(_FakeForkAgent, "start_error", start_error)
    send_prompt = AsyncMock()
    monkeypatch.setattr(_FakeForkAgent, "send_prompt", send_prompt)
    save = MagicMock()
    monkeypatch.setattr(session_store, "save", save)

    with pytest.raises(typer.Exit) as exit_info:
        await _run_prompt(
            "fake-agent",
            "hello",
            persist=True,
            model_override="bad",
            project_root=target,
        )

    assert exit_info.value.exit_code == 1
    captured = capsys.readouterr().out
    assert "[error]" in captured
    assert captured.count("[error]") == 1
    assert expected_fragment in captured
    assert "Traceback" not in captured
    send_prompt.assert_not_awaited()
    save.assert_not_called()
    assert created[0].stopped is True


class _FakeSetModelAgent:
    def __init__(self, **_kwargs: object) -> None:
        self.session_id: str | None = None

    async def start(self, **_kwargs: object) -> None:
        self.session_id = "sid-fallback"

    async def set_model(self, _model_id: str) -> None:
        pass

    async def stop(self) -> None:
        pass


class _FakeSetModeAgent(_FakeSetModelAgent):
    async def set_mode(self, _mode_id: str) -> str | None:
        return _mode_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setter", "agent_double"),
    [
        (_set_model_on_agent, _FakeSetModelAgent),
        (_set_mode_on_agent, _FakeSetModeAgent),
    ],
    ids=["set_model", "set_mode"],
)
async def test_set_on_agent_persists_stale_id_fallback(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setter: Any,
    agent_double: type[Any],
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    cwd = str(target.resolve())
    _save_session("fake-agent", target, "work", "sid-stale")
    monkeypatch.setattr("acpterm.cli.ACPAgent", agent_double)

    assert await setter("fake-agent", cwd, "work", "value") is True

    assert session_store.get("fake-agent", cwd, "work") == "sid-fallback"


@pytest.mark.parametrize(
    ("command", "setter_name"),
    [
        (["models", "set", "gpt-test"], "_set_model_on_agent"),
        (["modes", "set", "code"], "_set_mode_on_agent"),
    ],
    ids=["set_model", "set_mode"],
)
def test_rejected_default_not_persisted(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
    setter_name: str,
) -> None:
    config_file = cli_env / "config.json"
    config_file.write_text(
        json.dumps({"agents": {"fake-agent": "fake-agent acp"}}), encoding="utf-8"
    )
    before = config_file.read_text(encoding="utf-8")
    monkeypatch.setattr(f"acpterm.cli.{setter_name}", AsyncMock(return_value=False))

    result = _invoke(["-a", "fake-agent", "-C", str(cli_env), *command])

    assert result.exit_code == 1
    assert config_file.read_text(encoding="utf-8") == before


@pytest.mark.asyncio
async def test_fetch_and_cache_preserves_commands_without_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("acpterm.agent_cache.CACHE_FILE", tmp_path / "agent_cache.json")
    target = tmp_path / "target-repo"
    target.mkdir()
    agent_cache.store(
        "fake-agent",
        commands=[acp_schema.AvailableCommand(name="compact", description="Summarize")],
    )
    conn = _FakeCachingConnection()
    monkeypatch.setattr(
        "acp.client.connection.ClientSideConnection", lambda *_a, **_k: conn
    )
    monkeypatch.setattr(
        "acp.transports.spawn_stdio_transport", MagicMock(return_value=_FakeTransport())
    )
    monkeypatch.setattr(
        "acpterm.config.resolve_agent_spawn",
        lambda _name: (["fake-agent"], {"FAKE": "1"}),
    )
    monkeypatch.setattr("acpterm.cli.asyncio.sleep", AsyncMock())

    await _fetch_and_cache_agent_info("fake-agent", cwd=target)

    assert agent_cache.get_commands("fake-agent") == [
        {"name": "compact", "description": "Summarize"}
    ]


@pytest.mark.parametrize(
    ("command", "error"),
    [
        (["models", "list"], ValueError("no command configured")),
        (["modes", "list"], ValueError("no command configured")),
        (["commands", "list"], ValueError("no command configured")),
        (["options", "list"], ValueError("no command configured")),
        (["models", "list"], FileNotFoundError("agent binary missing")),
        (["modes", "list"], FileNotFoundError("agent binary missing")),
        (["commands", "list"], FileNotFoundError("agent binary missing")),
        (["options", "list"], FileNotFoundError("agent binary missing")),
    ],
    ids=[
        "models_value",
        "modes_value",
        "commands_value",
        "options_value",
        "models_missing",
        "modes_missing",
        "commands_missing",
        "options_missing",
    ],
)
def test_resolution_error_exits_1(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
    error: Exception,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: False)
    monkeypatch.setattr(
        "acpterm.cli._fetch_and_cache_agent_info", AsyncMock(side_effect=error)
    )

    result = _invoke(["-a", "fake-agent", "-C", str(target), *command])

    assert result.exit_code == 1
    assert str(error) in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("stdin_text", ["piped line\n", ""], ids=["piped", "empty"])
def test_stdin_combined_with_positional_prompt(
    monkeypatch: pytest.MonkeyPatch, stdin_text: str
) -> None:
    monkeypatch.setattr(
        "sys.stdin", SimpleNamespace(read=lambda: stdin_text, isatty=lambda: False)
    )

    resolved = _resolve_prompt_text(["Review this function"], None)

    expected = (
        "piped line\nReview this function" if stdin_text else "Review this function"
    )
    assert resolved == expected


def test_prompt_file_directory_exits_2(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), "prompt", "--file", str(tmp_path)]
    )

    assert result.exit_code == 2
    assert "directory" in result.output.lower()
    run_prompt.assert_not_awaited()


def test_close_missing_session_exits_4(cli_env: Path, tmp_path: Path) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "sessions",
            "close",
            "nonexistent",
        ]
    )

    assert result.exit_code == ExitCode.SESSION_NOT_FOUND
    assert "not found" in result.output


@pytest.mark.asyncio
async def test_run_prompt_passes_actual_stop_reason_to_hooks_without_export(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acpterm.hooks import HookDefinition, HookEvent

    captured: list[HookEvent] = []

    class _FakeAgent:
        def __init__(self, **_kwargs: Any) -> None:
            self.session_id = "sid-1"

        async def start(self, **_kwargs: Any) -> None:
            pass

        async def send_prompt(self, _prompt: str, **_kwargs: Any) -> str:
            return "max_tokens"

        async def delete_session(self, _session_id: str | None = None) -> bool:
            return True

        async def stop(self) -> None:
            pass

    async def _fake_run_hooks(
        event: HookEvent, _hooks: list[HookDefinition], verbose: bool = False
    ) -> list[str]:
        captured.append(event)
        return []

    monkeypatch.setattr("acpterm.cli.ACPAgent", _FakeAgent)
    monkeypatch.setattr("acpterm.hooks.run_hooks", _fake_run_hooks)

    await _run_prompt(
        agent_binary="fake-agent",
        prompt_text="hello",
        session_name="default",
        persist=False,
        project_root=tmp_path,
        on_turn_end="echo ok",
    )

    assert len(captured) == 1
    assert captured[0].stop_reason == "max_tokens"


@pytest.mark.asyncio
async def test_run_prompt_forwards_tool_call_hooks_to_agent(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Configured tool_call hooks reach ACPAgent alongside permission hooks."""
    (cli_env / "config.json").write_text(
        json.dumps(
            {
                "hooks": [
                    {
                        "name": "log-tool-call",
                        "on": "tool_call",
                        "condition": "tool_kind == 'execute'",
                        "run": "true",
                    },
                    {"name": "other", "on": "turn_end", "run": "true"},
                ]
            }
        )
    )
    captured: dict[str, Any] = {}

    class _FakeAgent:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            self.session_id = "sid-1"

        async def start(self, **_kwargs: Any) -> None:
            pass

        async def send_prompt(self, _prompt: str, **_kwargs: Any) -> str:
            return "end_turn"

        async def delete_session(self, _session_id: str | None = None) -> bool:
            return True

        async def stop(self) -> None:
            pass

    monkeypatch.setattr("acpterm.cli.ACPAgent", _FakeAgent)

    await _run_prompt(
        agent_binary="fake-agent",
        prompt_text="hello",
        session_name="default",
        persist=False,
        project_root=tmp_path,
    )

    tool_call_hooks = captured["tool_call_hooks"]
    assert [hook.name for hook in tool_call_hooks] == ["log-tool-call"]
    assert [hook.on for hook in tool_call_hooks] == ["tool_call"]
    assert captured["permission_hooks"] == []


@pytest.mark.asyncio
async def test_run_prompt_export_includes_chained_prompt_turns(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acpterm.hooks import HookDefinition, HookEvent

    export_path = tmp_path / "transcript.md"
    seen_in_hook: list[str] = []

    class _FakeAgent:
        def __init__(self, **kwargs: Any) -> None:
            self.session_id = "sid-1"
            self._recorder = kwargs.get("transcript_recorder")

        async def start(self, **_kwargs: Any) -> None:
            pass

        async def send_prompt(self, prompt: str, **_kwargs: Any) -> str:
            if self._recorder is not None:
                self._recorder.add_message(f"Reply to: {prompt}\n")
                self._recorder.set_stop_reason("end_turn")
            return "end_turn"

        async def delete_session(self, _session_id: str | None = None) -> bool:
            return True

        async def stop(self) -> None:
            pass

    async def _fake_run_hooks(
        event: HookEvent, _hooks: list[HookDefinition], verbose: bool = False
    ) -> list[str]:
        assert event.transcript_path == export_path
        seen_in_hook.append(export_path.read_text(encoding="utf-8"))
        return ["follow up"]

    monkeypatch.setattr("acpterm.cli.ACPAgent", _FakeAgent)
    monkeypatch.setattr("acpterm.hooks.run_hooks", _fake_run_hooks)

    await _run_prompt(
        agent_binary="fake-agent",
        prompt_text="first prompt",
        session_name="default",
        persist=False,
        project_root=tmp_path,
        export=export_path,
        chain_prompt="follow up",
    )

    assert len(seen_in_hook) == 1
    assert "Reply to: first prompt" in seen_in_hook[0]

    final_markdown = export_path.read_text(encoding="utf-8")
    assert "Reply to: first prompt" in final_markdown
    assert "Reply to: follow up" in final_markdown


def test_help_lists_add_dir_option(cli_env: Path) -> None:
    result = _invoke(["--help"])

    assert result.exit_code == 0
    plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--add-dir" in plain_output
    assert "Additional" in plain_output


@pytest.mark.parametrize("bad_target", ["missing", "file"])
def test_invalid_add_dir_exits_2(
    cli_env: Path, tmp_path: Path, bad_target: str
) -> None:
    target = tmp_path / "not-a-directory"
    if bad_target == "file":
        target.write_text("data")
    else:
        target = tmp_path / "missing-dir"

    result = _invoke(["-a", "fake-agent", "--add-dir", str(target), "prompt", "hi"])

    assert result.exit_code == 2
    assert "Invalid value" in result.output


def test_add_dir_is_repeatable_resolved_and_deduplicated(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    docs = tmp_path / "docs"
    shared = tmp_path / "shared"
    for directory in (target, docs, shared):
        directory.mkdir()
    monkeypatch.chdir(tmp_path)
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--add-dir",
            "docs",
            "--add-dir",
            "./docs",
            "--add-dir",
            "shared",
            "prompt",
            "hello",
        ]
    )

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["additional_directories"] == [
        docs.resolve(),
        shared.resolve(),
    ]


@pytest.mark.parametrize(
    ("command", "forwarder", "expected_args"),
    [
        (
            ["models", "set", "gpt-test"],
            "_set_model_on_agent",
            ("fake-agent", "", "default", "gpt-test", False),
        ),
        (
            ["modes", "set", "code"],
            "_set_mode_on_agent",
            ("fake-agent", "", "default", "code", False),
        ),
    ],
)
def test_add_dir_forwarded_to_model_and_mode_commands(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
    forwarder: str,
    expected_args: tuple[str, ...],
) -> None:
    target = tmp_path / "target-repo"
    docs = tmp_path / "docs"
    target.mkdir()
    docs.mkdir()
    forwarded = AsyncMock(return_value=True)
    monkeypatch.setattr(f"acpterm.cli.{forwarder}", forwarded)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--add-dir",
            str(docs),
            *command,
        ]
    )

    assert result.exit_code == 0
    resolved_args = (
        expected_args[0],
        str(target.resolve()),
        *expected_args[2:],
    )
    forwarded.assert_awaited_once_with(
        *resolved_args,
        additional_directories=[docs.resolve()],
        mcp_servers=[],
        sandbox_override=None,
        quiet=False,
    )


def test_add_dir_forwarded_to_sessions_close(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    docs = tmp_path / "docs"
    target.mkdir()
    docs.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")
    created: list[dict[str, object]] = []

    def factory(**kwargs: object) -> _FakeAgent:
        created.append(kwargs)
        return _FakeAgent()

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--add-dir",
            str(docs),
            "sessions",
            "close",
            "target-session",
        ]
    )

    assert result.exit_code == 0
    assert created[0]["additional_directories"] == [docs.resolve()]


@pytest.mark.asyncio
async def test_run_prompt_forwards_additional_directories_to_agent(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    docs = tmp_path / "docs"
    target.mkdir()
    docs.mkdir()
    created: list[dict[str, object]] = []

    def factory(**kwargs: object) -> _FakePromptAgent:
        created.append(kwargs)
        return _FakePromptAgent()

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    await _run_prompt(
        "fake-agent",
        "hello",
        project_root=target,
        additional_directories=[docs],
    )

    assert created[0]["additional_directories"] == [docs]


def test_readme_documents_add_dir_option(cli_env: Path) -> None:
    readme = Path(__file__).parent.parent / "README.md"
    assert "--add-dir <path>" in readme.read_text(encoding="utf-8")


def test_mcp_config_help_lists_option(cli_env: Path) -> None:
    result = _invoke(["--help"])

    assert result.exit_code == 0
    plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    collapsed = " ".join(plain_output.replace("│", " ").split())
    assert "--mcp-config" in plain_output
    assert "MCP server" in collapsed


def _assert_output_contains_path(output: str, path: Path) -> None:
    normalized = re.sub(r"[\s│]+", "", output)
    assert re.sub(r"\s+", "", str(path)) in normalized


def test_mcp_config_relative_path_resolves_against_effective_cwd(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    caller = tmp_path / "caller"
    target.mkdir()
    caller.mkdir()
    (target / "mcp.json").write_text(
        json.dumps(
            [
                {
                    "type": "http",
                    "name": "remote-tools",
                    "url": "https://example.com/mcp",
                    "headers": [],
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(caller)
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--mcp-config",
            "./mcp.json",
            "prompt",
            "hi",
        ]
    )

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["mcp_servers"] == [
        acp_schema.HttpMcpServer(
            name="remote-tools",
            url="https://example.com/mcp",
            headers=[],
        )
    ]


def test_mcp_config_does_not_resolve_relative_path_against_process_cwd(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    caller = tmp_path / "caller"
    target.mkdir()
    caller.mkdir()
    (caller / "mcp.json").write_text("[]", encoding="utf-8")
    monkeypatch.chdir(caller)
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--mcp-config",
            "./mcp.json",
            "prompt",
            "hi",
        ]
    )

    assert result.exit_code != 0
    _assert_output_contains_path(result.output, target / "mcp.json")
    run_prompt.assert_not_awaited()


@pytest.mark.parametrize("missing_kind", ["absolute", "relative"])
def test_mcp_config_missing_file_exits_2(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_kind: str,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    missing = (
        tmp_path / "missing.json"
        if missing_kind == "absolute"
        else Path("./missing.json")
    )
    expected = missing if missing.is_absolute() else target / missing
    monkeypatch.chdir(target)
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--mcp-config",
            str(missing),
            "prompt",
            "hi",
        ]
    )

    assert result.exit_code == 2
    _assert_output_contains_path(result.output, expected)
    assert "does not exist" in result.output
    run_prompt.assert_not_awaited()


def test_mcp_config_invalid_json_exits_2(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    config_path = target / "bad.json"
    config_path.write_text("not json", encoding="utf-8")
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--mcp-config",
            str(config_path),
            "prompt",
            "hi",
        ]
    )

    assert result.exit_code == 2
    _assert_output_contains_path(result.output, config_path)
    assert "Invalid JSON" in result.output
    run_prompt.assert_not_awaited()


@pytest.mark.parametrize(
    ("content", "label"),
    [
        ("{}", "object"),
        ("[]", "empty"),
        ('[{"type": "unknown", "name": "skip"}]', "unknown-only"),
        ('[{"type": "http", "name": "missing-fields"}]', "malformed-entry"),
        ("[NaN]", "nan"),
    ],
    ids=["object", "empty", "unknown-only", "malformed-entry", "nan"],
)
def test_mcp_config_invalid_contents_exit_2(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: str,
    label: str,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    config_path = target / f"{label}.json"
    config_path.write_text(content, encoding="utf-8")
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--mcp-config",
            str(config_path),
            "prompt",
            "hi",
        ]
    )

    assert result.exit_code == 2
    _assert_output_contains_path(result.output, config_path)
    run_prompt.assert_not_awaited()


def test_mcp_config_invalid_utf8_exits_2(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    config_path = target / "bad-encoding.json"
    config_path.write_bytes(b"\xff\xfe\x00")
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--mcp-config",
            str(config_path),
            "prompt",
            "hi",
        ]
    )

    assert result.exit_code == 2
    _assert_output_contains_path(result.output, config_path)
    run_prompt.assert_not_awaited()


def test_mcp_config_path_is_directory_exits_2(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    directory = target / "mcp-dir"
    directory.mkdir()
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--mcp-config",
            str(directory),
            "prompt",
            "hi",
        ]
    )

    assert result.exit_code == 2
    _assert_output_contains_path(result.output, directory)
    collapsed = " ".join(result.output.replace("│", " ").split())
    assert "is a directory" in collapsed
    run_prompt.assert_not_awaited()


def test_mcp_config_overrides_config_mcp_servers(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    (cli_env / "config.json").write_text(
        json.dumps(
            {
                "mcp_servers": [
                    {
                        "type": "stdio",
                        "name": "config-tools",
                        "command": "/bin/config-tools",
                        "args": [],
                        "env": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    flag_path = target / "mcp.json"
    flag_path.write_text(
        json.dumps(
            [
                {
                    "type": "http",
                    "name": "flag-tools",
                    "url": "https://example.com/mcp",
                    "headers": [],
                }
            ]
        ),
        encoding="utf-8",
    )
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--mcp-config",
            str(flag_path),
            "prompt",
            "hi",
        ]
    )

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["mcp_servers"] == [
        acp_schema.HttpMcpServer(
            name="flag-tools",
            url="https://example.com/mcp",
            headers=[],
        )
    ]


def test_mcp_config_uses_config_servers_without_flag(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    (cli_env / "config.json").write_text(
        json.dumps(
            {
                "mcp_servers": [
                    {
                        "type": "stdio",
                        "name": "config-tools",
                        "command": "/bin/config-tools",
                        "args": ["--port", "0"],
                        "env": [{"name": "DEBUG", "value": "1"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(["-a", "fake-agent", "-C", str(target), "prompt", "hi"])

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["mcp_servers"] == [
        acp_schema.McpServerStdio(
            name="config-tools",
            command="/bin/config-tools",
            args=["--port", "0"],
            env=[acp_schema.EnvVariable(name="DEBUG", value="1")],
        )
    ]


@pytest.mark.asyncio
async def test_run_prompt_forwards_mcp_servers_to_agent(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    created: list[dict[str, object]] = []

    def factory(**kwargs: object) -> _FakePromptAgent:
        created.append(kwargs)
        return _FakePromptAgent()

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)
    server = acp_schema.HttpMcpServer(
        name="remote-tools",
        url="https://example.com/mcp",
        headers=[],
    )

    await _run_prompt(
        "fake-agent",
        "hello",
        project_root=target,
        mcp_servers=[server],
    )

    assert created[0]["mcp_servers"] == [server]


def test_mcp_config_forwarded_to_sessions_close(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")
    config_path = target / "mcp.json"
    config_path.write_text(
        json.dumps(
            [
                {
                    "type": "sse",
                    "name": "sse-tools",
                    "url": "https://example.com/sse",
                    "headers": [],
                }
            ]
        ),
        encoding="utf-8",
    )
    created: list[dict[str, object]] = []

    def factory(**kwargs: object) -> _FakeAgent:
        created.append(kwargs)
        return _FakeAgent()

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--mcp-config",
            str(config_path),
            "sessions",
            "close",
            "target-session",
        ]
    )

    assert result.exit_code == 0
    assert created[0]["mcp_servers"] == [
        acp_schema.SseMcpServer(
            name="sse-tools",
            url="https://example.com/sse",
            headers=[],
        )
    ]


@pytest.mark.parametrize(
    "raw",
    ["bad_arg", "=value", "   =value", ""],
    ids=["no-equals", "empty-key", "blank-key", "empty"],
)
def test_prompt_rejects_malformed_config_without_spawning_agent(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw: str,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), "prompt", "--config", raw, "hello"]
    )

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert "Invalid --config value" in result.output
    assert "Expected key=value" in result.output
    run_prompt.assert_not_awaited()


def test_prompt_forwards_repeatable_config_overrides(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "prompt",
            "--config",
            "thought_level=medium",
            "--config",
            "auto_approve=true",
            "--config",
            "thought_level=high",
            "hello",
        ]
    )

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    overrides = run_prompt.await_args.kwargs["config_overrides"]
    assert overrides == {"thought_level": "high", "auto_approve": "true"}
    assert list(overrides) == ["thought_level", "auto_approve"]


@pytest.mark.asyncio
async def test_run_prompt_forwards_config_overrides_to_agent_start(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    created = _install_fork_agent(monkeypatch)

    await _run_prompt(
        "fake-agent",
        "hello",
        persist=False,
        config_overrides={"thought_level": "medium", "auto_approve": "true"},
        project_root=target,
    )

    assert created[0].start_kwargs is not None
    assert created[0].start_kwargs["config_overrides"] == {
        "thought_level": "medium",
        "auto_approve": "true",
    }


def test_prompt_help_documents_config_option(cli_env: Path) -> None:
    result = _invoke(["prompt", "--help"])

    assert result.exit_code == 0
    assert "--config" in result.output
    assert "KEY=VALUE" in result.output
    assert "thought_level" in result.output


def test_readme_documents_config_option(cli_env: Path) -> None:
    readme = Path(__file__).parent.parent / "README.md"

    assert "--config thought_level=" in readme.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("flags", "conflicting"),
    [
        (["-y", "--read-only"], ("--approve-all", "--read-only")),
        (["--yes", "--read-only"], ("--approve-all", "--read-only")),
        (["--approve-all", "--deny-all"], ("--approve-all", "--deny-all")),
        (["--approve-reads", "--read-only"], ("--approve-reads", "--read-only")),
        (["--approve-reads", "--deny-all"], ("--approve-reads", "--deny-all")),
        (
            ["--approve-all", "--approve-reads", "--deny-all"],
            ("--approve-all", "--approve-reads", "--deny-all"),
        ),
    ],
    ids=[
        "short-y-read-only",
        "long-yes-read-only",
        "approve-all-deny-all",
        "approve-reads-read-only",
        "approve-reads-deny-all",
        "all-three-modes",
    ],
)
def test_permission_mode_conflict_exits_2_without_spawning_agent(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    conflicting: tuple[str, ...],
) -> None:
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(["-a", "fake-agent", *flags, "prompt", "hello"])

    assert result.exit_code == 2
    for flag in conflicting:
        assert flag in result.output
    run_prompt.assert_not_awaited()


@pytest.mark.parametrize(
    ("cli_mode", "read_only", "config_default", "expected"),
    [
        (None, False, None, None),
        (None, False, "approve-reads", "approve-reads"),
        ("deny-all", False, "approve-all", "deny-all"),
        ("approve-all", False, "deny-all", "approve-all"),
        ("approve-reads", False, "approve-all", "approve-reads"),
        (None, True, "approve-all", None),
        ("approve-all", True, "approve-reads", None),
    ],
    ids=[
        "no-default",
        "config-default",
        "cli-deny-over-all",
        "cli-all-over-deny",
        "cli-reads-over-all",
        "read-only-overrides-config",
        "read-only-overrides-cli",
    ],
)
def test_resolve_permission_mode_precedence(
    cli_mode: Any,
    read_only: bool,
    config_default: Any,
    expected: Any,
) -> None:
    assert (
        _resolve_permission_mode(
            cli_mode, read_only=read_only, config_default=config_default
        )
        == expected
    )


@pytest.mark.parametrize(
    ("flags", "expected_mode"),
    [
        ([], None),
        (["-y"], "approve-all"),
        (["--yes"], "approve-all"),
        (["--approve-all"], "approve-all"),
        (["--approve-reads"], "approve-reads"),
        (["--deny-all"], "deny-all"),
    ],
    ids=["none", "short-yes", "long-yes", "approve-all", "approve-reads", "deny-all"],
)
def test_prompt_permission_flags_forward_to_run_prompt(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    expected_mode: Any,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            *flags,
            "prompt",
            "-E",
            "hello",
        ]
    )

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["permission_mode"] == expected_mode


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "config_default",
        "cli_kwargs",
        "expected_mode",
        "expected_auto",
        "expected_read_only",
    ),
    [
        (None, {}, None, False, False),
        ("approve-reads", {}, "approve-reads", False, False),
        ("approve-all", {}, "approve-all", True, False),
        ("deny-all", {}, "deny-all", False, False),
        ("approve-all", {"permission_mode": "deny-all"}, "deny-all", False, False),
        (
            "approve-reads",
            {"permission_mode": "approve-all"},
            "approve-all",
            True,
            False,
        ),
        (
            "deny-all",
            {"permission_mode": "approve-reads"},
            "approve-reads",
            False,
            False,
        ),
        ("approve-reads", {"auto_yes": True}, "approve-all", True, False),
        ("approve-all", {"read_only": True}, None, False, True),
        ("approve-reads", {"read_only": True}, None, False, True),
    ],
    ids=[
        "no-config-no-cli",
        "config-approve-reads",
        "config-approve-all",
        "config-deny-all",
        "cli-deny-overrides-config-all",
        "cli-all-overrides-config-reads",
        "cli-reads-overrides-config-deny",
        "legacy-auto-yes-overrides-config",
        "read-only-overrides-config-all",
        "read-only-overrides-config-reads",
    ],
)
async def test_run_prompt_permission_precedence_passes_effective_mode_to_agent(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_default: str | None,
    cli_kwargs: dict[str, Any],
    expected_mode: str | None,
    expected_auto: bool,
    expected_read_only: bool,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    config_payload = (
        {} if config_default is None else {"default_permissions": config_default}
    )
    (cli_env / "config.json").write_text(json.dumps(config_payload))
    captured: list[dict[str, Any]] = []

    class _CapturingAgent(_FakeForkAgent):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            captured.append(kwargs)

    monkeypatch.setattr("acpterm.cli.ACPAgent", _CapturingAgent)

    await _run_prompt(
        "fake-agent",
        "hello",
        persist=False,
        project_root=target,
        **cli_kwargs,
    )

    assert captured[0]["permission_mode"] == expected_mode
    assert captured[0]["auto_approve"] is expected_auto
    assert captured[0]["read_only"] is expected_read_only


def test_help_lists_no_fs_option(cli_env: Path) -> None:
    result = _invoke(["--help"])

    assert result.exit_code == 0
    plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--no-fs" in plain_output
    flattened = re.sub(r"\s+", " ", re.sub(r"[│╭╮╰╯─]", " ", plain_output))
    assert "Disable client filesystem capabilities" in flattened


@pytest.mark.parametrize(
    ("extra_args", "expected_read_only"),
    [([], False), (["--read-only"], True)],
    ids=["no-fs", "no-fs-read-only"],
)
def test_prompt_no_fs_forwards_enable_fs_false(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    expected_read_only: bool,
) -> None:
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(["-a", "fake-agent", "--no-fs", *extra_args, "prompt", "hello"])

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    kwargs = run_prompt.await_args.kwargs
    assert kwargs["enable_fs"] is False
    assert kwargs["read_only"] is expected_read_only


def test_prompt_defaults_enable_fs_true(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(["-a", "fake-agent", "prompt", "hello"])

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["enable_fs"] is True


@pytest.mark.parametrize(
    ("extra_args", "expected_enable_fs"),
    [(["--no-fs"], False), ([], True)],
    ids=["no-fs", "default"],
)
def test_cache_refresh_no_fs_forwards_enable_fs(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    expected_enable_fs: bool,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    fetch = AsyncMock()
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: False)
    monkeypatch.setattr("acpterm.cli._fetch_and_cache_agent_info", fetch)
    monkeypatch.setattr("acpterm.cli.agent_cache.get_config_options", lambda _agent: [])

    result = _invoke(
        ["-a", "fake-agent", "-C", str(target), *extra_args, "options", "list"]
    )

    assert result.exit_code == 0
    assert fetch.await_args is not None
    assert fetch.await_args.kwargs["enable_fs"] is expected_enable_fs


@pytest.mark.asyncio
async def test_run_prompt_no_fs_forwards_enable_fs_to_agent(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    captured: list[dict[str, Any]] = []

    class _CapturingAgent(_FakeForkAgent):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            captured.append(kwargs)

    monkeypatch.setattr("acpterm.cli.ACPAgent", _CapturingAgent)

    await _run_prompt(
        "fake-agent", "hello", persist=False, project_root=target, enable_fs=False
    )

    assert captured[0]["enable_fs"] is False


@pytest.mark.parametrize("bad_format", ["xml", "yaml", "", "QUIET"])
def test_prompt_rejects_invalid_format_before_spawning_agent(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_format: str,
) -> None:
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(["-a", "fake-agent", "--format", bad_format, "prompt", "hello"])

    assert result.exit_code == 2
    assert "Invalid value" in result.output
    run_prompt.assert_not_awaited()


def test_top_level_help_documents_format_option(cli_env: Path) -> None:
    result = _invoke(["--help"])

    assert result.exit_code == 0
    plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--format" in plain_output
    assert "--json-strict" in plain_output
    flattened = re.sub(r"\s+", " ", re.sub(r"[│╭╮╰╯─]", " ", plain_output))
    assert "Output format for" in flattened
    assert "prompt and list/show" in flattened
    assert "text, quiet, or json" in flattened


@pytest.mark.parametrize(
    ("cli_format", "config_default", "expected"),
    [
        (None, "text", "text"),
        (None, "quiet", "quiet"),
        (None, "json", "json"),
        ("quiet", "text", "quiet"),
        ("text", "quiet", "text"),
        ("json", "text", "json"),
        ("text", "json", "text"),
        ("quiet", "json", "quiet"),
    ],
    ids=[
        "default-text",
        "config-quiet",
        "config-json",
        "cli-quiet",
        "cli-text-overrides-quiet",
        "cli-json",
        "cli-text-overrides-json",
        "cli-quiet-overrides-json",
    ],
)
def test_resolve_output_format_precedence(
    cli_format: Any,
    config_default: Any,
    expected: str,
) -> None:
    assert _resolve_output_format(cli_format, config_default=config_default) == expected


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], None),
        (["--format", "quiet"], "quiet"),
        (["--format", "text"], "text"),
        (["--format", "json"], "json"),
    ],
    ids=["omitted", "quiet", "text", "json"],
)
def test_prompt_forwards_format_to_run_prompt(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    expected: str | None,
) -> None:
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(["-a", "fake-agent", *flags, "prompt", "hello"])

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["output_format"] == expected
    assert run_prompt.await_args.kwargs["json_strict"] is False


@pytest.mark.parametrize(
    ("config_format", "flags", "expected_format"),
    [
        (None, ["--format", "json", "--json-strict"], "json"),
        ("json", ["--json-strict"], None),
        ("json", ["--format", "json", "--json-strict"], "json"),
    ],
    ids=["cli-json", "config-json", "cli-json-over-config-json"],
)
def test_prompt_accepts_json_strict_with_json_effective_format(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_format: str | None,
    flags: list[str],
    expected_format: str | None,
) -> None:
    if config_format is not None:
        (cli_env / "config.json").write_text(
            json.dumps({"format": config_format}), encoding="utf-8"
        )
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(["-a", "fake-agent", *flags, "prompt", "hello"])

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["output_format"] == expected_format
    assert run_prompt.await_args.kwargs["json_strict"] is True


@pytest.mark.parametrize(
    ("config_format", "flags"),
    [
        (None, ["--json-strict"]),
        (None, ["--format", "text", "--json-strict"]),
        (None, ["--format", "quiet", "--json-strict"]),
        ("quiet", ["--json-strict"]),
        ("json", ["--format", "text", "--json-strict"]),
        ("json", ["--format", "quiet", "--json-strict"]),
    ],
    ids=[
        "default-text",
        "cli-text",
        "cli-quiet",
        "config-quiet",
        "cli-text-overrides-config-json",
        "cli-quiet-overrides-config-json",
    ],
)
def test_json_strict_rejects_non_json_effective_format_before_spawning_agent(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_format: str | None,
    flags: list[str],
) -> None:
    if config_format is not None:
        (cli_env / "config.json").write_text(
            json.dumps({"format": config_format}), encoding="utf-8"
        )
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(["-a", "fake-agent", *flags, "prompt", "hello"])

    assert result.exit_code == 2
    assert "--json-strict" in result.output
    run_prompt.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config_format", "cli_format", "expected"),
    [
        (None, None, "text"),
        ("quiet", None, "quiet"),
        (None, "quiet", "quiet"),
        ("quiet", "text", "text"),
        ("text", "quiet", "quiet"),
        ("json", None, "json"),
        (None, "json", "json"),
        ("json", "text", "text"),
        ("text", "json", "json"),
    ],
    ids=[
        "default-text",
        "config-quiet",
        "cli-quiet",
        "cli-text-overrides-config-quiet",
        "cli-quiet-overrides-config-text",
        "config-json",
        "cli-json",
        "cli-text-overrides-config-json",
        "cli-json-overrides-config-text",
    ],
)
async def test_run_prompt_format_precedence_passes_effective_format_to_agent(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_format: str | None,
    cli_format: Any,
    expected: str,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    payload = {} if config_format is None else {"format": config_format}
    (cli_env / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    captured: list[dict[str, Any]] = []

    class _CapturingAgent:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)
            self.session_id = "sid-format"

        async def start(self, **_kwargs: Any) -> None:
            pass

        async def send_prompt(self, *_args: Any, **_kwargs: Any) -> str:
            return "end_turn"

        async def delete_session(self, *_args: Any, **_kwargs: Any) -> bool:
            return True

        async def stop(self) -> None:
            pass

    monkeypatch.setattr("acpterm.cli.ACPAgent", _CapturingAgent)

    await _run_prompt(
        "fake-agent",
        "hello",
        persist=False,
        project_root=target,
        output_format=cli_format,
    )

    assert captured[0]["output_format"] == expected
    assert captured[0]["json_strict"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("json_strict", [False, True], ids=["json", "json-strict"])
async def test_run_prompt_forwards_json_strict_to_agent(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    json_strict: bool,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    captured: list[dict[str, Any]] = []

    class _CapturingAgent:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)
            self.session_id = "sid-json-strict"

        async def start(self, **_kwargs: Any) -> None:
            pass

        async def send_prompt(self, *_args: Any, **_kwargs: Any) -> str:
            return "end_turn"

        async def delete_session(self, *_args: Any, **_kwargs: Any) -> bool:
            return True

        async def stop(self) -> None:
            pass

    monkeypatch.setattr("acpterm.cli.ACPAgent", _CapturingAgent)

    await _run_prompt(
        "fake-agent",
        "hello",
        persist=False,
        project_root=target,
        output_format="json",
        json_strict=json_strict,
    )

    assert captured[0]["output_format"] == "json"
    assert captured[0]["json_strict"] is json_strict


def test_top_level_help_documents_suppress_reads_option(cli_env: Path) -> None:
    result = _invoke(["--help"])

    assert result.exit_code == 0
    plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--suppress-reads" in plain_output


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], None),
        (["--suppress-reads"], True),
        (["--no-suppress-reads"], False),
    ],
    ids=["omitted", "enabled", "disabled"],
)
def test_prompt_forwards_suppress_reads_to_run_prompt(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    expected: bool | None,
) -> None:
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(["-a", "fake-agent", *flags, "prompt", "hello"])

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["suppress_reads"] is expected


@pytest.mark.parametrize("fmt", ["text", "quiet", "json"])
def test_suppress_reads_is_accepted_with_any_format(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    fmt: str,
) -> None:
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        ["-a", "fake-agent", "--format", fmt, "--suppress-reads", "prompt", "hello"]
    )

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["suppress_reads"] is True


@pytest.mark.parametrize(
    ("cli_value", "config_default", "expected"),
    [
        (None, False, False),
        (None, True, True),
        (True, False, True),
        (True, True, True),
        (False, True, False),
        (False, False, False),
    ],
    ids=[
        "default-false",
        "config-true",
        "cli-true",
        "cli-true-over-config-true",
        "cli-false-overrides-config-true",
        "cli-false",
    ],
)
def test_resolve_suppress_reads_precedence(
    cli_value: bool | None, config_default: bool, expected: bool
) -> None:
    assert _resolve_suppress_reads(cli_value, config_default=config_default) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config_suppress", "cli_suppress", "expected"),
    [
        (None, None, False),
        (True, None, True),
        (False, None, False),
        (True, False, False),
        (False, True, True),
    ],
    ids=[
        "default-false",
        "config-true",
        "config-false",
        "cli-false-overrides-config-true",
        "cli-true-overrides-config-false",
    ],
)
async def test_run_prompt_suppress_reads_precedence_passes_effective_to_agent(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_suppress: bool | None,
    cli_suppress: bool | None,
    expected: bool,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    payload = {} if config_suppress is None else {"suppress_reads": config_suppress}
    (cli_env / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    captured: list[dict[str, Any]] = []

    class _CapturingAgent:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)
            self.session_id = "sid-suppress-reads"

        async def start(self, **_kwargs: Any) -> None:
            pass

        async def send_prompt(self, *_args: Any, **_kwargs: Any) -> str:
            return "end_turn"

        async def delete_session(self, *_args: Any, **_kwargs: Any) -> bool:
            return True

        async def stop(self) -> None:
            pass

    monkeypatch.setattr("acpterm.cli.ACPAgent", _CapturingAgent)

    await _run_prompt(
        "fake-agent",
        "hello",
        persist=False,
        project_root=target,
        suppress_reads=cli_suppress,
    )

    assert captured[0]["suppress_reads"] is expected


@pytest.mark.asyncio
async def test_run_prompt_json_suppresses_stdout_and_reports_usage_on_stderr(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from acpterm.session_events import MessageChunkEvent, ThoughtChunkEvent

    target = tmp_path / "target-repo"
    target.mkdir()

    class _JsonOutputAgent:
        def __init__(self, **kwargs: Any) -> None:
            self.output_format = kwargs["output_format"]
            self.session_id = "sid-json"

        async def start(self, **_kwargs: Any) -> None:
            output.reset_state(output_format=self.output_format)
            output.render_session_event(
                ThoughtChunkEvent(message_id="t", text="thinking")
            )
            output.display_initial_session_info(
                acp_schema.NewSessionResponse(
                    session_id="s",
                    modes=acp_schema.SessionModeState(
                        current_mode_id="build", available_modes=[]
                    ),
                )
            )

        async def send_prompt(self, *_args: Any, **_kwargs: Any) -> str:
            output.render_session_event(
                MessageChunkEvent(message_id="m", text="final answer")
            )
            output.format_stop_reason("end_turn", usage={"total_tokens": 7})
            return "end_turn"

        async def delete_session(self, *_args: Any, **_kwargs: Any) -> bool:
            return True

        async def stop(self) -> None:
            pass

    monkeypatch.setattr("acpterm.cli.ACPAgent", _JsonOutputAgent)

    await _run_prompt(
        "fake-agent",
        "hello",
        persist=False,
        project_root=target,
        output_format="json",
    )

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "[tokens] 7 tokens" in captured.err
    assert "[done]" not in captured.err


@pytest.mark.asyncio
async def test_run_prompt_json_suppresses_chain_and_export_notices(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from acpterm.hooks import HookDefinition, HookEvent

    export_path = tmp_path / "transcript.md"

    class _FakeAgent:
        def __init__(self, **kwargs: Any) -> None:
            self.session_id = "sid-json-notices"

        async def start(self, **_kwargs: Any) -> None:
            pass

        async def send_prompt(self, _prompt: str, **_kwargs: Any) -> str:
            return "end_turn"

        async def delete_session(self, *_args: Any, **_kwargs: Any) -> bool:
            return True

        async def stop(self) -> None:
            pass

    async def _fake_run_hooks(
        event: HookEvent, _hooks: list[HookDefinition], verbose: bool = False
    ) -> list[str]:
        return ["follow up"]

    monkeypatch.setattr("acpterm.cli.ACPAgent", _FakeAgent)
    monkeypatch.setattr("acpterm.hooks.run_hooks", _fake_run_hooks)

    await _run_prompt(
        agent_binary="fake-agent",
        prompt_text="first prompt",
        session_name="default",
        persist=False,
        project_root=tmp_path,
        export=export_path,
        chain_prompt="follow up",
        output_format="json",
    )

    captured = capsys.readouterr()
    assert captured.out == ""


def test_resume_verbose_notice_is_suppressed_in_json_mode(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    _save_session("fake-agent", target, "target-session", "sid-target")
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "-r",
            "-v",
            "--format",
            "json",
            "prompt",
            "hello",
        ]
    )

    assert result.exit_code == 0
    assert "Resuming last session" not in result.output


@pytest.mark.asyncio
async def test_run_prompt_quiet_emits_raw_text_on_stdout_and_usage_on_stderr(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from acpterm.session_events import MessageChunkEvent, ThoughtChunkEvent

    target = tmp_path / "target-repo"
    target.mkdir()

    class _QuietOutputAgent:
        def __init__(self, **kwargs: Any) -> None:
            self.output_format = kwargs["output_format"]
            self.session_id = "sid-quiet"

        async def start(self, **_kwargs: Any) -> None:
            output.reset_state(output_format=self.output_format)
            output.render_session_event(
                ThoughtChunkEvent(message_id="t", text="thinking")
            )
            output.display_initial_session_info(
                acp_schema.NewSessionResponse(
                    session_id="s",
                    modes=acp_schema.SessionModeState(
                        current_mode_id="build", available_modes=[]
                    ),
                )
            )

        async def send_prompt(self, *_args: Any, **_kwargs: Any) -> str:
            output.render_session_event(
                MessageChunkEvent(message_id="m", text="final answer")
            )
            output.format_stop_reason("end_turn", usage={"total_tokens": 7})
            return "end_turn"

        async def delete_session(self, *_args: Any, **_kwargs: Any) -> bool:
            return True

        async def stop(self) -> None:
            pass

    monkeypatch.setattr("acpterm.cli.ACPAgent", _QuietOutputAgent)

    await _run_prompt(
        "fake-agent",
        "hello",
        persist=False,
        project_root=target,
        output_format="quiet",
    )

    captured = capsys.readouterr()
    assert captured.out == "final answer\n"
    assert "[tokens] 7 tokens" in captured.err
    assert "[done]" not in captured.out
    assert "[done]" not in captured.err


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["start", "prompt"])
@pytest.mark.parametrize(
    ("output_format", "json_strict"),
    [("quiet", False), ("json", False), ("json", True)],
    ids=["quiet", "json", "json-strict"],
)
async def test_run_prompt_non_text_error_is_single_line_on_stderr(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    phase: str,
    output_format: Any,
    json_strict: bool,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()

    class _FailingAgent:
        def __init__(self, **_kwargs: Any) -> None:
            self.session_id = None

        async def start(self, **_kwargs: Any) -> None:
            if phase == "start":
                raise RuntimeError("boom\nsecond line")
            self.session_id = "sid-fail"

        async def send_prompt(self, *_args: Any, **_kwargs: Any) -> str:
            raise RuntimeError("boom\nsecond line")

        async def delete_session(self, *_args: Any, **_kwargs: Any) -> bool:
            return True

        async def stop(self) -> None:
            pass

    monkeypatch.setattr("acpterm.cli.ACPAgent", _FailingAgent)

    with pytest.raises(typer.Exit) as exit_info:
        await _run_prompt(
            "fake-agent",
            "hello",
            persist=False,
            project_root=target,
            output_format=output_format,
            json_strict=json_strict,
        )

    assert exit_info.value.exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "error: boom second line\n"


@pytest.mark.parametrize(
    "format_flags",
    [
        ["--format", "quiet"],
        ["--format", "json"],
        ["--format", "json", "--json-strict"],
    ],
    ids=["quiet", "json", "json-strict"],
)
def test_prompt_non_text_validation_error_is_single_line_on_stderr(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    format_flags: list[str],
) -> None:
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            *format_flags,
            "prompt",
            "--config",
            "bad",
            "hello",
        ]
    )

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert result.stdout == ""
    assert result.stderr == "error: Invalid --config value 'bad'. Expected key=value.\n"
    run_prompt.assert_not_awaited()


def test_readme_documents_output_format(cli_env: Path) -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")

    assert "--format" in readme
    assert '"format"' in readme
    assert '"format": "json"' in readme
    assert "quiet" in readme
    assert "--json-strict" in readme
    assert "jq" in readme
    for command in (
        "sessions list",
        "sessions show",
        "models list",
        "modes list",
        "options list",
        "commands list",
    ):
        assert command in readme


@pytest.mark.asyncio
async def test_fetch_and_cache_no_fs_disables_capabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    conn = _FakeCachingConnection()
    created_clients = []

    def make_connection(client: Any, *_args: Any, **_kwargs: Any) -> Any:
        created_clients.append(client)
        return conn

    monkeypatch.setattr("acp.client.connection.ClientSideConnection", make_connection)
    monkeypatch.setattr(
        "acp.transports.spawn_stdio_transport", lambda *_a, **_k: _FakeTransport()
    )
    monkeypatch.setattr(
        "acpterm.config.resolve_agent_spawn", lambda _name: (["fake-agent"], {})
    )
    monkeypatch.setattr("acpterm.cli.agent_cache.store", lambda *_a, **_k: None)
    monkeypatch.setattr("acpterm.cli.asyncio.sleep", AsyncMock())

    await _fetch_and_cache_agent_info("fake-agent", cwd=target, enable_fs=False)

    assert conn.initialize.await_args is not None
    capabilities = conn.initialize.await_args.kwargs["client_capabilities"]
    assert capabilities.fs.read_text_file is False
    assert capabilities.fs.write_text_file is False
    assert created_clients[0]._enable_fs is False


def _write_session_file(
    cli_env: Path,
    cwd: str,
    name: str,
    *,
    session_id: str | None = "sid-fixed",
) -> None:
    entry: dict[str, Any] = {
        "agent_name": "fake-agent",
        "cwd": cwd,
        "name": name,
        "created_at": "2026-01-02T03:04:05+00:00",
    }
    if session_id is not None:
        entry["session_id"] = session_id
    (cli_env / "sessions.json").write_text(
        json.dumps({f"fake-agent:{cwd}:{name}": entry}), encoding="utf-8"
    )


def test_sessions_list_local_json_and_quiet(cli_env: Path, tmp_path: Path) -> None:
    cwd = str(tmp_path.resolve())
    _write_session_file(cli_env, cwd, "legacy")

    json_result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "json",
            "sessions",
            "list",
            "--local",
        ]
    )

    assert json_result.exit_code == 0
    assert json_result.stderr == ""
    assert json.loads(json_result.stdout) == {
        "agent": "fake-agent",
        "source": "local",
        "cwd": cwd,
        "sessions": [
            {
                "name": "legacy",
                "session_id": "sid-fixed",
                "agent_name": "fake-agent",
                "cwd": cwd,
                "created_at": "2026-01-02T03:04:05+00:00",
                "last_used_at": None,
            }
        ],
    }

    quiet_result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "quiet",
            "sessions",
            "list",
            "--local",
        ]
    )

    assert quiet_result.exit_code == 0
    assert quiet_result.stdout == "legacy\tsid-fixed\n"
    assert quiet_result.stderr == ""

    empty_dir = tmp_path / "empty-repo"
    empty_dir.mkdir()
    empty_quiet = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(empty_dir),
            "--format",
            "quiet",
            "sessions",
            "list",
            "--local",
        ]
    )
    assert empty_quiet.exit_code == 0
    assert empty_quiet.stdout == ""


def test_sessions_list_agent_json_and_quiet(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_list_agent(monkeypatch, response=_agent_sessions_response())

    json_result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "json",
            "sessions",
            "list",
        ]
    )

    assert json_result.exit_code == 0
    assert json_result.stderr == ""
    assert json.loads(json_result.stdout) == {
        "agent": "fake-agent",
        "source": "agent",
        "sessions": [
            {
                "session_id": "sess-agent-1",
                "title": "Fix bug",
                "cwd": "/repo/app",
                "updated_at": "2026-01-02T03:04:05Z",
            },
            {
                "session_id": "sess-agent-2",
                "title": None,
                "cwd": "/repo/other",
                "updated_at": None,
            },
        ],
        "next_cursor": "cursor-token-2",
    }

    quiet_result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "quiet",
            "sessions",
            "list",
        ]
    )

    assert quiet_result.exit_code == 0
    assert quiet_result.stdout == "sess-agent-1\nsess-agent-2\n"
    assert "cursor-token-2" not in quiet_result.stdout

    _install_list_agent(
        monkeypatch, response=_agent_sessions_response([], next_cursor=None)
    )
    empty_json = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "json",
            "sessions",
            "list",
        ]
    )
    assert empty_json.exit_code == 0
    assert json.loads(empty_json.stdout) == {
        "agent": "fake-agent",
        "source": "agent",
        "sessions": [],
        "next_cursor": None,
    }

    empty_quiet = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "quiet",
            "sessions",
            "list",
        ]
    )
    assert empty_quiet.exit_code == 0
    assert empty_quiet.stdout == ""


@pytest.mark.parametrize(
    ("format_flags", "expect_notice"),
    [
        (["--format", "json"], True),
        (["--format", "json", "--json-strict"], False),
    ],
    ids=["json", "json-strict"],
)
def test_sessions_list_fallback_json_and_json_strict_keep_stdout_clean(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    format_flags: list[str],
    expect_notice: bool,
) -> None:
    _save_session("fake-agent", tmp_path, "local-fallback", "sid-local")
    _install_list_agent(monkeypatch, supports=False)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            *format_flags,
            "sessions",
            "list",
        ]
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["source"] == "local"
    assert [s["name"] for s in payload["sessions"]] == ["local-fallback"]
    notice = "does not support session/list; showing local sessions."
    if expect_notice:
        assert notice in result.stderr
    else:
        assert result.stderr == ""
        assert notice not in result.stdout


def test_sessions_list_fallback_quiet_suppresses_notice(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save_session("fake-agent", tmp_path, "local-fallback", "sid-local")
    _install_list_agent(monkeypatch, supports=False)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "quiet",
            "sessions",
            "list",
        ]
    )

    assert result.exit_code == 0
    assert result.stdout == "local-fallback\tsid-local\n"
    assert "does not support session/list" not in result.stderr


@pytest.mark.parametrize("output_format", ["json", "quiet"])
def test_sessions_list_non_text_error_json_quiet_writes_stderr(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    output_format: str,
) -> None:
    _install_list_agent(monkeypatch, start_error=RuntimeError("spawn boom"))

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            output_format,
            "sessions",
            "list",
        ]
    )

    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == "error: spawn boom\n"


def test_sessions_show_json_and_quiet(cli_env: Path, tmp_path: Path) -> None:
    cwd = str(tmp_path.resolve())
    _write_session_file(cli_env, cwd, "shown")

    json_result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "json",
            "sessions",
            "show",
            "shown",
        ]
    )

    assert json_result.exit_code == 0
    assert json_result.stderr == ""
    assert json.loads(json_result.stdout) == {
        "name": "shown",
        "agent_name": "fake-agent",
        "cwd": cwd,
        "session_id": "sid-fixed",
        "created_at": "2026-01-02T03:04:05+00:00",
        "last_used_at": None,
    }

    quiet_result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "quiet",
            "sessions",
            "show",
            "shown",
        ]
    )
    assert quiet_result.exit_code == 0
    assert quiet_result.stdout == "sid-fixed\n"


def test_sessions_show_quiet_unset_session_id_emits_blank_line(
    cli_env: Path, tmp_path: Path
) -> None:
    cwd = str(tmp_path.resolve())
    _write_session_file(cli_env, cwd, "unset", session_id=None)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            "quiet",
            "sessions",
            "show",
            "unset",
        ]
    )

    assert result.exit_code == 0
    assert result.stdout == "\n"


@pytest.mark.parametrize("output_format", ["json", "quiet"])
def test_sessions_show_missing_json_quiet_writes_stderr(
    cli_env: Path, tmp_path: Path, output_format: str
) -> None:
    cwd = str(tmp_path.resolve())

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "--format",
            output_format,
            "sessions",
            "show",
            "missing",
        ]
    )

    assert result.exit_code == ExitCode.SESSION_NOT_FOUND
    assert result.stdout == ""
    assert result.stderr == (
        f"error: Session 'missing' not found for fake-agent in {cwd}\n"
    )


def test_sessions_show_missing_text_exits_4(cli_env: Path, tmp_path: Path) -> None:
    cwd = str(tmp_path.resolve())

    result = _invoke(
        ["-a", "fake-agent", "-C", str(tmp_path), "sessions", "show", "missing"]
    )

    assert result.exit_code == ExitCode.SESSION_NOT_FOUND
    assert result.stdout == (f"Session 'missing' not found for fake-agent in {cwd}\n")
    assert result.stderr == ""


def test_models_list_json_and_quiet_current_model(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    options = [
        {
            "id": "model",
            "name": "Model",
            "type": "select",
            "current_value": "pro",
            "options": [{"id": "flash", "name": "Flash"}, {"id": "pro", "name": "Pro"}],
        }
    ]
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr(
        "acpterm.cli.agent_cache.get_config_options", lambda _agent: options
    )

    json_result = _invoke(["-a", "fake-agent", "--format", "json", "models", "list"])
    assert json_result.exit_code == 0
    assert json_result.stderr == ""
    assert json.loads(json_result.stdout) == {
        "agent": "fake-agent",
        "current_model_id": "pro",
        "models": [
            {"id": "flash", "name": "Flash", "current": False},
            {"id": "pro", "name": "Pro", "current": True},
        ],
    }

    quiet_result = _invoke(["-a", "fake-agent", "--format", "quiet", "models", "list"])
    assert quiet_result.exit_code == 0
    assert quiet_result.stdout == "flash\npro\n"


def test_models_list_json_and_quiet_config_fallback_and_empty(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (cli_env / "config.json").write_text(
        json.dumps(
            {
                "agent_models": {
                    "fake-agent": [{"id": "m1", "name": "Model One"}],
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr("acpterm.cli.agent_cache.get_config_options", lambda _agent: [])

    fallback_json = _invoke(["-a", "fake-agent", "--format", "json", "models", "list"])
    assert fallback_json.exit_code == 0
    assert json.loads(fallback_json.stdout) == {
        "agent": "fake-agent",
        "current_model_id": None,
        "models": [{"id": "m1", "name": "Model One", "current": False}],
    }

    fallback_quiet = _invoke(
        ["-a", "fake-agent", "--format", "quiet", "models", "list"]
    )
    assert fallback_quiet.exit_code == 0
    assert fallback_quiet.stdout == "m1\n"

    empty_json = _invoke(["-a", "other-agent", "--format", "json", "models", "list"])
    assert empty_json.exit_code == 0
    assert json.loads(empty_json.stdout) == {
        "agent": "other-agent",
        "current_model_id": None,
        "models": [],
    }

    empty_quiet = _invoke(["-a", "other-agent", "--format", "quiet", "models", "list"])
    assert empty_quiet.exit_code == 0
    assert empty_quiet.stdout == ""


def test_models_list_empty_current_value_normalizes_to_null(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    options = [
        {
            "id": "model",
            "name": "Model",
            "type": "select",
            "current_value": "",
            "options": [{"id": "flash", "name": "Flash"}],
        }
    ]
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr(
        "acpterm.cli.agent_cache.get_config_options", lambda _agent: options
    )

    result = _invoke(["-a", "fake-agent", "--format", "json", "models", "list"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["current_model_id"] is None
    assert payload["models"] == [{"id": "flash", "name": "Flash", "current": False}]


def test_modes_list_json_and_quiet(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    modes = {
        "current_mode_id": "code",
        "available_modes": [
            {"id": "ask", "name": "Ask", "description": "Ask questions"},
            {"id": "code", "name": "Code", "description": None},
        ],
    }
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr("acpterm.cli.agent_cache.get_modes", lambda _agent: modes)

    json_result = _invoke(["-a", "fake-agent", "--format", "json", "modes", "list"])
    assert json_result.exit_code == 0
    assert json_result.stderr == ""
    assert json.loads(json_result.stdout) == {
        "agent": "fake-agent",
        "current_mode_id": "code",
        "modes": [
            {
                "id": "ask",
                "name": "Ask",
                "description": "Ask questions",
                "current": False,
            },
            {
                "id": "code",
                "name": "Code",
                "description": None,
                "current": True,
            },
        ],
    }

    quiet_result = _invoke(["-a", "fake-agent", "--format", "quiet", "modes", "list"])
    assert quiet_result.exit_code == 0
    assert quiet_result.stdout == "ask\ncode\n"


def test_modes_list_json_and_quiet_empty_states(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr("acpterm.cli.agent_cache.get_modes", lambda _agent: None)

    json_result = _invoke(["-a", "fake-agent", "--format", "json", "modes", "list"])
    assert json_result.exit_code == 0
    assert json.loads(json_result.stdout) == {
        "agent": "fake-agent",
        "current_mode_id": None,
        "modes": [],
    }

    quiet_result = _invoke(["-a", "fake-agent", "--format", "quiet", "modes", "list"])
    assert quiet_result.exit_code == 0
    assert quiet_result.stdout == ""

    monkeypatch.setattr(
        "acpterm.cli.agent_cache.get_modes",
        lambda _agent: {"current_mode_id": "", "available_modes": []},
    )
    empty_current = _invoke(["-a", "fake-agent", "--format", "json", "modes", "list"])
    assert empty_current.exit_code == 0
    assert json.loads(empty_current.stdout)["current_mode_id"] is None


def test_options_list_json_and_quiet_preserves_value_types(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    options = [
        {
            "id": "model",
            "name": "Model",
            "type": "select",
            "current_value": "pro",
            "options": [{"id": "flash", "name": "Flash"}, {"id": "pro", "name": "Pro"}],
            "category": "session",
            "description": "Pick a model",
        },
        {
            "id": "auto_approve",
            "name": "Auto Approve",
            "type": "boolean",
            "current_value": False,
            "options": [{"id": "ignored"}],
            "category": None,
            "description": None,
        },
        {
            "id": "thought_level",
            "name": "Thought Level",
            "type": "select",
            "current_value": None,
            "options": None,
        },
    ]
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr(
        "acpterm.cli.agent_cache.get_config_options", lambda _agent: options
    )

    json_result = _invoke(["-a", "fake-agent", "--format", "json", "options", "list"])
    assert json_result.exit_code == 0
    assert json_result.stderr == ""
    payload = json.loads(json_result.stdout)
    assert payload == {
        "agent": "fake-agent",
        "options": [
            {
                "id": "model",
                "name": "Model",
                "type": "select",
                "current_value": "pro",
                "options": [
                    {"id": "flash", "name": "Flash"},
                    {"id": "pro", "name": "Pro"},
                ],
                "category": "session",
                "description": "Pick a model",
            },
            {
                "id": "auto_approve",
                "name": "Auto Approve",
                "type": "boolean",
                "current_value": False,
                "options": [],
                "category": None,
                "description": None,
            },
            {
                "id": "thought_level",
                "name": "Thought Level",
                "type": "select",
                "current_value": None,
                "options": [],
                "category": None,
                "description": None,
            },
        ],
    }
    assert payload["options"][1]["current_value"] is False
    assert payload["options"][2]["current_value"] is None

    quiet_result = _invoke(["-a", "fake-agent", "--format", "quiet", "options", "list"])
    assert quiet_result.exit_code == 0
    assert quiet_result.stdout == "model=pro\nauto_approve=false\nthought_level=\n"


def test_options_list_json_and_quiet_empty_cache(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr("acpterm.cli.agent_cache.get_config_options", lambda _agent: [])

    json_result = _invoke(["-a", "fake-agent", "--format", "json", "options", "list"])
    assert json_result.exit_code == 0
    assert json.loads(json_result.stdout) == {"agent": "fake-agent", "options": []}

    quiet_result = _invoke(["-a", "fake-agent", "--format", "quiet", "options", "list"])
    assert quiet_result.exit_code == 0
    assert quiet_result.stdout == ""


def test_commands_list_json_and_quiet(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands = [
        {"name": "compact", "description": "Summarize the session"},
        {"name": "/review", "description": "Review changes"},
    ]
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr("acpterm.cli.agent_cache.get_commands", lambda _agent: commands)

    json_result = _invoke(["-a", "fake-agent", "--format", "json", "commands", "list"])
    assert json_result.exit_code == 0
    assert json_result.stderr == ""
    assert json.loads(json_result.stdout) == {
        "agent": "fake-agent",
        "commands": [
            {
                "name": "compact",
                "command": "/compact",
                "description": "Summarize the session",
            },
            {
                "name": "/review",
                "command": "/review",
                "description": "Review changes",
            },
        ],
    }

    quiet_result = _invoke(
        ["-a", "fake-agent", "--format", "quiet", "commands", "list"]
    )
    assert quiet_result.exit_code == 0
    assert quiet_result.stdout == "/compact\n/review\n"


def test_commands_list_json_and_quiet_empty_cache(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    monkeypatch.setattr("acpterm.cli.agent_cache.get_commands", lambda _agent: [])

    json_result = _invoke(["-a", "fake-agent", "--format", "json", "commands", "list"])
    assert json_result.exit_code == 0
    assert json.loads(json_result.stdout) == {
        "agent": "fake-agent",
        "commands": [],
    }

    quiet_result = _invoke(
        ["-a", "fake-agent", "--format", "quiet", "commands", "list"]
    )
    assert quiet_result.exit_code == 0
    assert quiet_result.stdout == ""


def _management_command_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    flags: list[str],
) -> list[str]:
    _save_session("fake-agent", tmp_path, "fmt-session", "sid-fmt")
    base = ["-a", "fake-agent", "-C", str(tmp_path), *flags]
    if command == "sessions list":
        return [*base, "sessions", "list", "--local"]
    if command == "sessions show":
        return [*base, "sessions", "show", "fmt-session"]
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: True)
    if command == "models list":
        monkeypatch.setattr(
            "acpterm.cli.agent_cache.get_config_options",
            lambda _agent: [
                {
                    "id": "model",
                    "name": "Model",
                    "type": "select",
                    "current_value": "m1",
                    "options": [{"id": "m1", "name": "M1"}],
                }
            ],
        )
    elif command == "modes list":
        monkeypatch.setattr(
            "acpterm.cli.agent_cache.get_modes",
            lambda _agent: {
                "current_mode_id": "ask",
                "available_modes": [{"id": "ask", "name": "Ask"}],
            },
        )
    elif command == "options list":
        monkeypatch.setattr(
            "acpterm.cli.agent_cache.get_config_options",
            lambda _agent: [
                {
                    "id": "model",
                    "name": "Model",
                    "type": "select",
                    "current_value": "m1",
                    "options": [{"id": "m1", "name": "M1"}],
                }
            ],
        )
    elif command == "commands list":
        monkeypatch.setattr(
            "acpterm.cli.agent_cache.get_commands",
            lambda _agent: [{"name": "compact", "description": "Summarize"}],
        )
    return [*base, *command.split()]


@pytest.mark.parametrize(
    ("command", "payload_key", "quiet_line", "text_marker"),
    [
        ("sessions list", "source", "fmt-session\tsid-fmt", "Sessions —"),
        ("sessions show", "session_id", "sid-fmt", "Session:"),
        ("models list", "current_model_id", "m1", "Models —"),
        ("modes list", "current_mode_id", "ask", "Modes —"),
        ("options list", "options", "model=m1", "Config Options —"),
        ("commands list", "commands", "/compact", "Slash Commands —"),
    ],
)
@pytest.mark.parametrize(
    ("config_format", "flags", "expected_mode"),
    [
        ("json", [], "json"),
        ("quiet", [], "quiet"),
        ("quiet", ["--format", "json"], "json"),
        ("json", ["--format", "quiet"], "quiet"),
        ("json", ["--format", "text"], "text"),
        ("quiet", ["--format", "text"], "text"),
        (None, ["--format", "json"], "json"),
    ],
    ids=[
        "config-json",
        "config-quiet",
        "cli-json-over-quiet",
        "cli-quiet-over-json",
        "cli-text-over-json",
        "cli-text-over-quiet",
        "cli-json",
    ],
)
def test_management_commands_format_precedence(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    payload_key: str,
    quiet_line: str,
    text_marker: str,
    config_format: str | None,
    flags: list[str],
    expected_mode: str,
) -> None:
    if config_format is not None:
        (cli_env / "config.json").write_text(
            json.dumps({"format": config_format}), encoding="utf-8"
        )
    args = _management_command_args(tmp_path, monkeypatch, command, flags)

    result = _invoke(args)

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    if expected_mode == "json":
        payload = json.loads(result.stdout)
        assert isinstance(payload, dict)
        assert payload_key in payload
    elif expected_mode == "quiet":
        assert result.stdout == f"{quiet_line}\n"
    else:
        assert text_marker in result.stdout
        with pytest.raises(json.JSONDecodeError):
            json.loads(result.stdout)


@pytest.mark.parametrize(
    "format_flags",
    [["--format", "json"], ["--format", "quiet"]],
    ids=["json", "quiet"],
)
def test_resume_verbose_notice_suppressed_for_sessions_list_json_quiet(
    cli_env: Path,
    tmp_path: Path,
    format_flags: list[str],
) -> None:
    _save_session("fake-agent", tmp_path, "resume-session", "sid-resume")

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(tmp_path),
            "-r",
            "-v",
            *format_flags,
            "sessions",
            "list",
            "--local",
        ]
    )

    assert result.exit_code == 0
    assert "Resuming last session" not in result.stdout
    assert "Resuming last session" not in result.stderr
    if format_flags == ["--format", "json"]:
        payload = json.loads(result.stdout)
        assert [s["name"] for s in payload["sessions"]] == ["resume-session"]
    else:
        assert result.stdout == "resume-session\tsid-resume\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output_format", "json_strict", "dump_to_stdout", "dump_to_stderr"),
    [
        ("text", False, True, False),
        ("json", False, False, True),
        ("json", True, False, False),
        ("quiet", False, False, False),
    ],
    ids=["text", "json", "json-strict", "quiet"],
)
async def test_fetch_and_cache_verbose_output_hygiene(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    output_format: Any,
    json_strict: bool,
    dump_to_stdout: bool,
    dump_to_stderr: bool,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    conn = _FakeCachingConnection()
    monkeypatch.setattr(
        "acp.client.connection.ClientSideConnection", lambda *_a, **_k: conn
    )
    monkeypatch.setattr(
        "acp.transports.spawn_stdio_transport",
        lambda *_a, **_k: _FakeTransport(),
    )
    monkeypatch.setattr(
        "acpterm.config.resolve_agent_spawn",
        lambda _name: (["fake-agent"], {"FAKE": "1"}),
    )
    monkeypatch.setattr("acpterm.cli.agent_cache.store", lambda *_a, **_k: None)
    monkeypatch.setattr("acpterm.cli.asyncio.sleep", AsyncMock())

    await _fetch_and_cache_agent_info(
        "fake-agent",
        verbose=True,
        cwd=target,
        output_format=output_format,
        json_strict=json_strict,
    )

    captured = capsys.readouterr()
    marker = "--- new_session response ---"
    assert (marker in captured.out) is dump_to_stdout
    assert (marker in captured.err) is dump_to_stderr


@pytest.mark.parametrize(
    ("flags", "expected_format", "expected_strict"),
    [
        (["--format", "json"], "json", False),
        (["--format", "json", "--json-strict"], "json", True),
        (["--format", "quiet"], "quiet", False),
        ([], "text", False),
    ],
    ids=["json", "json-strict", "quiet", "text"],
)
def test_models_list_cache_refresh_forwards_format_and_json_strict(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    expected_format: str,
    expected_strict: bool,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    fetch = AsyncMock()
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: False)
    monkeypatch.setattr("acpterm.cli._fetch_and_cache_agent_info", fetch)
    monkeypatch.setattr("acpterm.cli.agent_cache.get_config_options", lambda _agent: [])

    result = _invoke(["-a", "fake-agent", "-C", str(target), *flags, "models", "list"])

    assert result.exit_code == 0
    assert fetch.await_args is not None
    assert fetch.await_args.kwargs["output_format"] == expected_format
    assert fetch.await_args.kwargs["json_strict"] is expected_strict


@pytest.mark.parametrize("output_format", ["json", "quiet"])
@pytest.mark.parametrize(
    "command",
    [
        ["models", "list"],
        ["modes", "list"],
        ["options", "list"],
        ["commands", "list"],
    ],
    ids=["models", "modes", "options", "commands"],
)
def test_cache_refresh_error_json_quiet_writes_stderr(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    output_format: str,
    command: list[str],
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    monkeypatch.setattr("acpterm.cli.agent_cache.is_fresh", lambda _agent: False)
    monkeypatch.setattr(
        "acpterm.cli._fetch_and_cache_agent_info",
        AsyncMock(side_effect=ValueError("no command configured")),
    )

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--format",
            output_format,
            *command,
        ]
    )

    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == "error: no command configured\n"


class _FakeDoctorAgent:
    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.initialize_response: acp_schema.InitializeResponse | None = (
            _doctor_full_response()
        )
        self.start_error: BaseException | None = None
        self.start_kwargs: dict[str, Any] = {}
        self.stopped = False

    async def start(self, **kwargs: Any) -> None:
        self.start_kwargs = kwargs
        if self.start_error is not None:
            raise self.start_error

    async def stop(self) -> None:
        self.stopped = True


_DEFAULT_DOCTOR_RESPONSE = object()


def _doctor_full_response() -> acp_schema.InitializeResponse:
    return acp_schema.InitializeResponse(
        protocol_version=1,
        agent_info=acp_schema.Implementation(
            name="opencode", title="OpenCode", version="1.0.0"
        ),
        agent_capabilities=acp_schema.AgentCapabilities(
            load_session=True,
            prompt_capabilities=acp_schema.PromptCapabilities(
                image=True, audio=False, embedded_context=True
            ),
            mcp_capabilities=acp_schema.McpCapabilities(http=True, sse=True, acp=False),
            session_capabilities=acp_schema.SessionCapabilities(
                list=acp_schema.SessionListCapabilities(),
                resume=acp_schema.SessionResumeCapabilities(),
                fork=acp_schema.SessionForkCapabilities(),
                delete=acp_schema.SessionDeleteCapabilities(),
                close=acp_schema.SessionCloseCapabilities(),
                title=acp_schema.SessionTitleCapabilities(),
            ),
        ),
        auth_methods=[
            acp_schema.AuthMethodAgent(
                id="api-key", name="API Key", description="Use an API key"
            ),
            acp_schema.TerminalAuthMethod(
                id="terminal", name="Terminal Login", description=None
            ),
        ],
    )


def _doctor_minimal_response() -> acp_schema.InitializeResponse:
    return acp_schema.InitializeResponse(
        protocol_version=1,
        agent_info=None,
        agent_capabilities=None,
        auth_methods=None,
    )


def _install_doctor_agent(
    monkeypatch: pytest.MonkeyPatch,
    *,
    response: Any = _DEFAULT_DOCTOR_RESPONSE,
    start_error: BaseException | None = None,
) -> list[_FakeDoctorAgent]:
    created: list[_FakeDoctorAgent] = []

    def factory(**kwargs: Any) -> _FakeDoctorAgent:
        agent = _FakeDoctorAgent(**kwargs)
        if response is not _DEFAULT_DOCTOR_RESPONSE:
            agent.initialize_response = response
        if start_error is not None:
            agent.start_error = start_error
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)
    return created


@pytest.mark.parametrize(
    "start_error", [None, RuntimeError("boom")], ids=["success", "failure"]
)
def test_doctor_probe_uses_strict_read_only_flags_and_stops(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start_error: BaseException | None,
) -> None:
    cache_store = MagicMock()
    session_save = MagicMock()
    monkeypatch.setattr("acpterm.agent_cache.store", cache_store)
    monkeypatch.setattr("acpterm.session_store.save", session_save)
    created = _install_doctor_agent(monkeypatch, start_error=start_error)

    result = _invoke(["-a", "fake-agent", "-C", str(tmp_path), "doctor"])

    assert len(created) == 1
    assert created[0].init_kwargs == {
        "project_root": tmp_path.resolve(),
        "agent_binary": "fake-agent",
        "enable_fs": False,
        "read_only": True,
        "permission_mode": "deny-all",
        "enable_elicitation": False,
        "silent": True,
        "verbose": False,
        "output_format": "text",
        "json_strict": False,
        "sandbox": None,
    }
    assert created[0].start_kwargs == {
        "load_existing": False,
        "create_if_missing": False,
    }
    assert created[0].stopped is True
    cache_store.assert_not_called()
    session_save.assert_not_called()
    assert result.exit_code == (0 if start_error is None else 1)


@pytest.mark.parametrize("strict", [False, True], ids=["json", "json-strict"])
@pytest.mark.parametrize(
    ("response_factory", "expected_caps", "expected_info", "expected_auth"),
    [
        (
            _doctor_full_response,
            {
                "session": {
                    "list": True,
                    "resume": True,
                    "load": True,
                    "fork": True,
                    "delete": True,
                    "close": True,
                    "title": True,
                },
                "prompt": {"image": True, "audio": False, "embeddedContext": True},
                "mcp": {"http": True, "sse": True, "acp": False},
            },
            {"name": "opencode", "title": "OpenCode", "version": "1.0.0"},
            [
                {
                    "id": "api-key",
                    "name": "API Key",
                    "description": "Use an API key",
                },
                {"id": "terminal", "name": "Terminal Login", "description": None},
            ],
        ),
        (
            _doctor_minimal_response,
            {
                "session": {
                    "list": False,
                    "resume": False,
                    "load": False,
                    "fork": False,
                    "delete": False,
                    "close": False,
                    "title": False,
                },
                "prompt": {"image": False, "audio": False, "embeddedContext": False},
                "mcp": {"http": False, "sse": False, "acp": False},
            },
            None,
            [],
        ),
    ],
    ids=["full", "null-empty"],
)
def test_doctor_json_outputs_snapshot_without_stderr(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    strict: bool,
    response_factory: Any,
    expected_caps: dict[str, Any],
    expected_info: dict[str, Any] | None,
    expected_auth: list[dict[str, Any]],
) -> None:
    created = _install_doctor_agent(monkeypatch, response=response_factory())
    flags = ["--format", "json"]
    if strict:
        flags.append("--json-strict")

    result = _invoke(
        [*flags, "--verbose", "-a", "fake-agent", "-C", str(tmp_path), "doctor"]
    )

    assert result.exit_code == 0
    assert result.stderr == ""
    assert "\x1b" not in result.stdout
    assert json.loads(result.stdout) == {
        "agent": "fake-agent",
        "protocolVersion": 1,
        "agentInfo": expected_info,
        "agentCapabilities": expected_caps,
        "authMethods": expected_auth,
    }
    assert created[0].init_kwargs["output_format"] == "json"
    assert created[0].init_kwargs["json_strict"] is strict
    assert created[0].init_kwargs["verbose"] is True


@pytest.mark.parametrize("variant", ["full", "null-empty"])
def test_doctor_text_renders_handshake_fields(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    response = (
        _doctor_full_response() if variant == "full" else _doctor_minimal_response()
    )
    _install_doctor_agent(monkeypatch, response=response)

    result = _invoke(["-a", "fake-agent", "-C", str(tmp_path), "doctor"])

    assert result.exit_code == 0
    assert "fake-agent" in result.stdout
    assert "protocolVersion" in result.stdout
    if variant == "full":
        assert "OpenCode" in result.stdout
        assert "1.0.0" in result.stdout
        assert "agentCapabilities.session.list" in result.stdout
        assert "agentCapabilities.prompt.embeddedContext" in result.stdout
        assert "agentCapabilities.mcp.http" in result.stdout
        assert "api-key" in result.stdout
        assert "API Key" in result.stdout
        assert "Terminal Login" in result.stdout
    else:
        assert "—" in result.stdout
        assert "none" in result.stdout
        assert "authMethods" in result.stdout


@pytest.mark.parametrize(
    ("response_factory", "expected_lines"),
    [
        (
            _doctor_full_response,
            [
                "agent=fake-agent",
                "protocol_version=1",
                "agent_name=opencode",
                "agent_title=OpenCode",
                "agent_version=1.0.0",
                "session_capabilities=list,resume,load,fork,delete,close,title",
                "prompt_capabilities=image,embeddedContext",
                "mcp_capabilities=http,sse",
                "auth_methods=api-key,terminal",
            ],
        ),
        (
            _doctor_minimal_response,
            [
                "agent=fake-agent",
                "protocol_version=1",
                "agent_name=",
                "agent_title=",
                "agent_version=",
                "session_capabilities=none",
                "prompt_capabilities=none",
                "mcp_capabilities=none",
                "auth_methods=none",
            ],
        ),
    ],
    ids=["full", "null-empty"],
)
def test_doctor_quiet_renders_plain_key_value_lines(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    response_factory: Any,
    expected_lines: list[str],
) -> None:
    _install_doctor_agent(monkeypatch, response=response_factory())

    result = _invoke(
        ["--format", "quiet", "-a", "fake-agent", "-C", str(tmp_path), "doctor"]
    )

    assert result.exit_code == 0
    assert result.stderr == ""
    assert "\x1b" not in result.stdout
    assert result.stdout == "\n".join(expected_lines) + "\n"


def test_doctor_error_missing_agent_exits_2_before_spawn(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_factory(**_kwargs: Any) -> Any:
        raise AssertionError("ACPAgent must not be instantiated without an agent")

    monkeypatch.setattr("acpterm.cli.ACPAgent", fail_factory)

    result = _invoke(["doctor"])

    assert result.exit_code == 2
    assert "no agent specified" in result.stderr


@pytest.mark.parametrize(
    ("error", "expected_fragment"),
    [
        (OSError("spawn failed"), "spawn failed"),
        (RequestError(-32000, "initialize failed"), "initialize failed"),
        (RuntimeError("protocol broke"), "protocol broke"),
    ],
    ids=["oserror", "request-error", "runtime-error"],
)
@pytest.mark.parametrize(
    ("format_args", "output_format"),
    [
        ([], "text"),
        (["--format", "quiet"], "quiet"),
        (["--format", "json", "--json-strict"], "json"),
    ],
    ids=["text", "quiet", "json"],
)
def test_doctor_error_exits_1_and_reports_diagnostic(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
    expected_fragment: str,
    format_args: list[str],
    output_format: str,
) -> None:
    created = _install_doctor_agent(monkeypatch, start_error=error)

    result = _invoke([*format_args, "-a", "fake-agent", "-C", str(tmp_path), "doctor"])

    assert result.exit_code == 1
    assert created[0].stopped is True
    prefix = "Failed to initialize agent 'fake-agent':"
    if output_format == "text":
        assert prefix in result.stdout
        assert expected_fragment in result.stdout
        assert result.stderr == ""
    else:
        assert result.stdout == ""
        assert result.stderr.startswith(f"error: {prefix} ")
        assert expected_fragment in result.stderr
        assert "\x1b" not in result.stderr


def test_doctor_error_missing_initialize_response_exits_1(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = _install_doctor_agent(monkeypatch, response=None)

    result = _invoke(
        ["--format", "json", "-a", "fake-agent", "-C", str(tmp_path), "doctor"]
    )

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "did not return an initialize response" in result.stderr
    assert created[0].stopped is True


def test_doctor_help_documents_read_only_initialize_probe(cli_env: Path) -> None:
    result = _invoke(["doctor", "--help"])

    assert result.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "doctor" in plain
    assert "initialize" in plain
    assert "read-only" in plain


@pytest.mark.parametrize(
    ("cli_policy", "config_default", "expected"),
    [
        (None, "deny", "deny"),
        (None, "fail", "fail"),
        ("deny", "fail", "deny"),
        ("fail", "deny", "fail"),
    ],
    ids=["config-deny", "config-fail", "cli-deny-over-fail", "cli-fail-over-deny"],
)
def test_resolve_non_interactive_permissions_precedence(
    cli_policy: Any, config_default: Any, expected: Any
) -> None:
    assert (
        _resolve_non_interactive_permissions(cli_policy, config_default=config_default)
        == expected
    )


@pytest.mark.parametrize("bad_value", ["allow", "prompt", "", "DENY"])
def test_non_interactive_permissions_invalid_cli_value_exits_2(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_value: str,
) -> None:
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "--non-interactive-permissions",
            bad_value,
            "prompt",
            "hello",
        ]
    )

    assert result.exit_code == 2
    run_prompt.assert_not_awaited()


@pytest.mark.parametrize(
    ("config_value", "cli_args", "expected"),
    [
        (None, [], "deny"),
        ("fail", [], "fail"),
        ("fail", ["--non-interactive-permissions", "deny"], "deny"),
        ("deny", ["--non-interactive-permissions", "fail"], "fail"),
    ],
    ids=["default-deny", "config-fail", "cli-overrides-config", "cli-fail"],
)
def test_non_interactive_permissions_cli_precedence_forwarded(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_value: str | None,
    cli_args: list[str],
    expected: str,
) -> None:
    if config_value is not None:
        (cli_env / "config.json").write_text(
            json.dumps({"non_interactive_permissions": config_value}),
            encoding="utf-8",
        )
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(["-a", "fake-agent", *cli_args, "prompt", "hello"])

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["non_interactive_permissions"] == expected


@pytest.mark.parametrize(
    "permission_flag",
    ["--approve-all", "--approve-reads", "--deny-all", "--read-only"],
)
def test_non_interactive_permissions_orthogonal_to_permission_flags(
    cli_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    permission_flag: str,
) -> None:
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            permission_flag,
            "--non-interactive-permissions",
            "fail",
            "prompt",
            "hello",
        ]
    )

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["non_interactive_permissions"] == "fail"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config_value", "arg_value", "expected"),
    [
        (None, None, "deny"),
        ("fail", None, "fail"),
        ("deny", "fail", "fail"),
        ("fail", "deny", "deny"),
    ],
    ids=["default", "config-fail", "arg-fail", "arg-deny"],
)
async def test_run_prompt_non_interactive_permissions_passes_to_agent(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_value: str | None,
    arg_value: Any,
    expected: str,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    if config_value is not None:
        (cli_env / "config.json").write_text(
            json.dumps({"non_interactive_permissions": config_value}),
            encoding="utf-8",
        )
    captured: list[dict[str, Any]] = []

    class _CapturingAgent(_FakeForkAgent):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            captured.append(kwargs)

    monkeypatch.setattr("acpterm.cli.ACPAgent", _CapturingAgent)

    await _run_prompt(
        "fake-agent",
        "hello",
        persist=False,
        project_root=target,
        non_interactive_permissions=arg_value,
    )

    assert captured[0]["non_interactive_permissions"] == expected


class _PermissionErrorAgent:
    def __init__(self, **_kwargs: object) -> None:
        self.session_id: str | None = "sid-perm"
        self.calls = 0

    async def start(self, **_kwargs: object) -> None:
        pass

    async def send_prompt(self, _prompt_text: str, **_kwargs: object) -> None:
        self.calls += 1
        if self.calls > 1:
            raise PermissionPromptUnavailableError(
                "PERMISSION_PROMPT_UNAVAILABLE: chained prompt requires TTY"
            )
        raise PermissionPromptUnavailableError(
            "PERMISSION_PROMPT_UNAVAILABLE: permission prompt requires a TTY"
        )

    async def cancel(self) -> None:
        pass

    async def delete_session(self, _session_id: str | None = None) -> bool:
        return True

    async def stop(self) -> None:
        pass


@pytest.mark.asyncio
async def test_run_prompt_non_interactive_fail_exits_5_with_error(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    monkeypatch.setattr("acpterm.cli.ACPAgent", _PermissionErrorAgent)

    with pytest.raises(typer.Exit) as exit_info:
        await _run_prompt(
            "fake-agent",
            "hello",
            persist=False,
            project_root=target,
            non_interactive_permissions="fail",
        )

    assert exit_info.value.exit_code == ExitCode.PERMISSION_DENIED
    assert "PERMISSION_PROMPT_UNAVAILABLE" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_run_prompt_non_interactive_fail_chained_exits_5(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()

    class _ChainedPermissionErrorAgent(_PermissionErrorAgent):
        async def send_prompt(self, _prompt_text: str, **_kwargs: object) -> None:
            self.calls += 1
            if self.calls == 1:
                return
            raise PermissionPromptUnavailableError(
                "PERMISSION_PROMPT_UNAVAILABLE: chained prompt requires a TTY"
            )

    monkeypatch.setattr("acpterm.cli.ACPAgent", _ChainedPermissionErrorAgent)

    with pytest.raises(typer.Exit) as exit_info:
        await _run_prompt(
            "fake-agent",
            "hello",
            persist=False,
            project_root=target,
            chain_prompt="follow up",
            non_interactive_permissions="fail",
        )

    assert exit_info.value.exit_code == ExitCode.PERMISSION_DENIED


class _StatsAgent:
    stats = PermissionStats()
    stats_sequence: list[PermissionStats] = []

    def __init__(self, **_kwargs: object) -> None:
        self.session_id: str | None = "sid-stats"
        self.permission_stats = PermissionStats()
        self._index = 0

    async def start(self, **_kwargs: object) -> None:
        pass

    async def send_prompt(self, _prompt_text: str, **_kwargs: object) -> None:
        if self.stats_sequence:
            self.permission_stats = self.stats_sequence[
                min(self._index, len(self.stats_sequence) - 1)
            ]
            self._index += 1
        else:
            self.permission_stats = self.stats

    async def cancel(self) -> None:
        pass

    async def delete_session(self, _session_id: str | None = None) -> bool:
        return True

    async def stop(self) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stats", "expected_exit"),
    [
        (PermissionStats(), None),
        (PermissionStats(approved=1, denied=1), None),
        (PermissionStats(approved=0, denied=2), 5),
    ],
    ids=["no-permissions", "mixed-approved-denied", "all-denied"],
)
async def test_run_prompt_permission_stats_exit_codes(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stats: PermissionStats,
    expected_exit: int | None,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    monkeypatch.setattr(_StatsAgent, "stats", stats)
    monkeypatch.setattr(_StatsAgent, "stats_sequence", [])
    monkeypatch.setattr("acpterm.cli.ACPAgent", _StatsAgent)

    if expected_exit is None:
        await _run_prompt("fake-agent", "hello", persist=False, project_root=target)
    else:
        with pytest.raises(typer.Exit) as exit_info:
            await _run_prompt("fake-agent", "hello", persist=False, project_root=target)
        assert exit_info.value.exit_code == expected_exit


@pytest.mark.asyncio
async def test_run_prompt_permission_stats_accumulates_across_chained_turns(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    monkeypatch.setattr(
        _StatsAgent,
        "stats_sequence",
        [PermissionStats(denied=1), PermissionStats(approved=1)],
    )
    monkeypatch.setattr("acpterm.cli.ACPAgent", _StatsAgent)

    await _run_prompt(
        "fake-agent",
        "hello",
        persist=False,
        project_root=target,
        chain_prompt="follow up",
    )


@pytest.mark.asyncio
async def test_run_prompt_permission_stats_aggregate_all_denied_across_chained_turns(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    monkeypatch.setattr(
        _StatsAgent,
        "stats_sequence",
        [PermissionStats(denied=1), PermissionStats(denied=1)],
    )
    monkeypatch.setattr("acpterm.cli.ACPAgent", _StatsAgent)

    with pytest.raises(typer.Exit) as exit_info:
        await _run_prompt(
            "fake-agent",
            "hello",
            persist=False,
            project_root=target,
            chain_prompt="follow up",
        )

    assert exit_info.value.exit_code == ExitCode.PERMISSION_DENIED


def test_help_lists_non_interactive_permissions_option(cli_env: Path) -> None:
    result = _invoke(["--help"])

    assert result.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--non-interactive-permissions" in plain


def test_readme_documents_non_interactive_permissions(cli_env: Path) -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")

    assert "--non-interactive-permissions" in readme
    assert "non_interactive_permissions" in readme
    assert "reserved for upcoming permission tracking" not in readme


def test_emit_error_escapes_rich_markup_in_text_mode_and_preserves_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from acpterm.cli import _emit_error

    out_stream = StringIO()
    err_stream = StringIO()
    monkeypatch.setattr(
        "acpterm.cli._console",
        Console(
            file=out_stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    monkeypatch.setattr(
        "acpterm.cli._err_console",
        Console(
            file=err_stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )

    _emit_error("bad [bold]markup[/bold]", quiet=False)
    _emit_error("bad [bold]markup[/bold]\nline2", quiet=True)

    assert "[error] bad [bold]markup[/bold]" in out_stream.getvalue()
    assert "error: bad [bold]markup[/bold] line2" in err_stream.getvalue()


def test_emit_lines_sanitizes_control_and_bidi_chars(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from acpterm.cli import _emit_lines

    _emit_lines(["ok", "evil\x1b[31m\ninjected=1\u202e"])

    captured = capsys.readouterr().out
    assert "\x1b" not in captured
    assert "\u202e" not in captured
    assert captured.splitlines() == ["ok", r"evil\x1b[31m\x0ainjected=1\u202e"]


def test_render_doctor_snapshot_sanitizes_agent_strings_in_text_and_quiet(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from acpterm.cli import _render_doctor_snapshot

    snapshot = {
        "agent": "demo\x1b[31m",
        "protocolVersion": "1",
        "agentInfo": {
            "name": "evil\nagent_title=spoof",
            "title": "[red]Title[/red]\u202e",
            "version": "1.0\x07",
        },
        "agentCapabilities": {
            "session": {
                "list": False,
                "resume": False,
                "load": False,
                "fork": False,
                "delete": False,
                "close": False,
                "title": False,
            },
            "prompt": {"image": False, "audio": False, "embeddedContext": False},
            "mcp": {"http": False, "sse": False, "acp": False},
        },
        "authMethods": [
            {
                "id": "oauth\x1b[31m",
                "name": "[bold]OAuth[/bold]\u202e",
                "description": "line1\nline2",
            }
        ],
    }

    _render_doctor_snapshot(snapshot, "quiet")
    quiet_out = capsys.readouterr().out
    assert "\x1b" not in quiet_out
    assert "\u202e" not in quiet_out
    assert r"agent_name=evil\x0aagent_title=spoof" in quiet_out

    text_stream = StringIO()
    monkeypatch.setattr(
        "acpterm.cli._console",
        Console(
            file=text_stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    _render_doctor_snapshot(snapshot, "text")
    text_out = text_stream.getvalue()
    assert "\x1b" not in text_out
    assert "\u202e" not in text_out
    assert "[red]Title[/red]" in text_out
    assert "[bold]OAuth[/bold]" in text_out


def _make_git_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / ".git").mkdir()
    return path


def test_sessions_show_from_nested_git_subdir_displays_ancestor_cwd(
    cli_env: Path, tmp_path: Path
) -> None:
    repo = _make_git_dir(tmp_path / "repo")
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)
    _save_session("fake-agent", repo, "work", "sid-root")

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(nested),
            "--format",
            "json",
            "sessions",
            "show",
            "work",
        ]
    )

    assert result.exit_code == 0
    assert json.loads(result.stdout)["cwd"] == str(repo.resolve())
    assert json.loads(result.stdout)["session_id"] == "sid-root"


def test_sessions_close_from_nested_git_subdir_removes_ancestor_entry(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_git_dir(tmp_path / "repo")
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)
    _save_session("fake-agent", repo, "work", "sid-root")
    created: list[_FakeAgent] = []

    def factory(**_kwargs: object) -> _FakeAgent:
        agent = _FakeAgent()
        created.append(agent)
        return agent

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    result = _invoke(
        ["-a", "fake-agent", "-C", str(nested), "sessions", "close", "work"]
    )

    assert result.exit_code == 0
    assert created[0].close_session_calls == 1
    assert session_store.get_entry("fake-agent", str(repo.resolve()), "work") is None
    assert session_store.list_sessions(agent_name="fake-agent", cwd=str(nested)) == []


def test_sessions_list_local_from_nested_git_subdir_includes_ancestor(
    cli_env: Path, tmp_path: Path
) -> None:
    repo = _make_git_dir(tmp_path / "repo")
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)
    _save_session("fake-agent", repo, "root-session", "sid-root")

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(nested),
            "--format",
            "json",
            "sessions",
            "list",
            "--local",
        ]
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    sessions = payload["sessions"] if isinstance(payload, dict) else payload
    assert [s["name"] for s in sessions] == ["root-session"]
    assert sessions[0]["cwd"] == str(repo.resolve())


def test_resume_and_completion_from_nested_git_subdir_resolve_ancestor(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_git_dir(tmp_path / "repo")
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)
    _save_session("fake-agent", repo, "work", "sid-root")
    run_prompt = AsyncMock()
    monkeypatch.setattr("acpterm.cli._run_prompt", run_prompt)

    result = _invoke(["-a", "fake-agent", "-C", str(nested), "-r", "prompt", "hi"])
    names = complete_session(_context({"cwd": nested, "agent": "fake-agent"}), "wo")

    assert result.exit_code == 0
    assert run_prompt.await_args is not None
    assert run_prompt.await_args.kwargs["session_name"] == "work"
    assert names == ["work"]


@pytest.mark.asyncio
async def test_prompt_from_nested_git_subdir_updates_ancestor_without_duplicate(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_git_dir(tmp_path / "repo")
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)
    _save_session("fake-agent", repo, "work", "sid-old")
    monkeypatch.setattr("acpterm.cli.ACPAgent", _FakePromptAgent)
    monkeypatch.setattr(_FakePromptAgent, "session_id_after_start", "sid-updated")

    await _run_prompt(
        "fake-agent",
        "hello",
        persist=True,
        project_root=nested,
        session_name="work",
    )

    data = json.loads((cli_env / "sessions.json").read_text(encoding="utf-8"))
    repo_key = f"fake-agent:{repo.resolve()}:work"
    assert list(data) == [repo_key]
    assert data[repo_key]["session_id"] == "sid-updated"
    assert data[repo_key]["cwd"] == str(repo.resolve())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setter", "agent_double"),
    [
        (_set_model_on_agent, _FakeSetModelAgent),
        (_set_mode_on_agent, _FakeSetModeAgent),
    ],
    ids=["set_model", "set_mode"],
)
async def test_set_on_agent_from_nested_git_subdir_updates_ancestor_scope(
    cli_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setter: Any,
    agent_double: type[Any],
) -> None:
    repo = _make_git_dir(tmp_path / "repo")
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)
    _save_session("fake-agent", repo, "work", "sid-old")
    monkeypatch.setattr("acpterm.cli.ACPAgent", agent_double)

    assert await setter("fake-agent", str(nested.resolve()), "work", "value") is True

    data = json.loads((cli_env / "sessions.json").read_text(encoding="utf-8"))
    repo_key = f"fake-agent:{repo.resolve()}:work"
    assert list(data) == [repo_key]
    assert data[repo_key]["session_id"] == "sid-fallback"


def test_options_set_from_nested_git_subdir_updates_ancestor_scope(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_git_dir(tmp_path / "repo")
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)
    _save_session("fake-agent", repo, "work", "sid-old")
    _install_set_config_option_agent(monkeypatch, next_session_id="sid-fallback")

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(nested),
            "-s",
            "work",
            "options",
            "set",
            "thought_level",
            "high",
        ]
    )

    assert result.exit_code == 0
    data = json.loads((cli_env / "sessions.json").read_text(encoding="utf-8"))
    repo_key = f"fake-agent:{repo.resolve()}:work"
    assert list(data) == [repo_key]
    assert data[repo_key]["session_id"] == "sid-fallback"


def test_models_and_modes_set_from_nested_git_subdir_resolve_ancestor(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_git_dir(tmp_path / "repo")
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)
    _save_session("fake-agent", repo, "work", "sid-old")
    monkeypatch.setattr("acpterm.cli.ACPAgent", _FakeSetModeAgent)

    models_result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(nested),
            "-s",
            "work",
            "models",
            "set",
            "gpt-test",
        ]
    )
    modes_result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(nested),
            "-s",
            "work",
            "modes",
            "set",
            "code",
        ]
    )

    assert models_result.exit_code == 0
    assert modes_result.exit_code == 0
    data = json.loads((cli_env / "sessions.json").read_text(encoding="utf-8"))
    repo_key = f"fake-agent:{repo.resolve()}:work"
    assert list(data) == [repo_key]
    assert data[repo_key]["session_id"] == "sid-fallback"


def test_worktree_git_file_cli_isolated_from_parent_repo(
    cli_env: Path, tmp_path: Path
) -> None:
    parent = _make_git_dir(tmp_path / "parent")
    worktree = parent / "worktrees" / "feature"
    worktree.mkdir(parents=True)
    (worktree / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    nested = worktree / "src"
    nested.mkdir()
    _save_session("fake-agent", parent, "parent-session", "sid-parent")

    missing = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(nested),
            "sessions",
            "show",
            "parent-session",
        ]
    )
    _save_session("fake-agent", worktree, "worktree-session", "sid-worktree")
    found = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(nested),
            "--format",
            "json",
            "sessions",
            "show",
            "worktree-session",
        ]
    )

    assert missing.exit_code == ExitCode.SESSION_NOT_FOUND
    assert found.exit_code == 0
    assert json.loads(found.stdout)["cwd"] == str(worktree.resolve())


def test_non_git_subdir_cli_does_not_match_parent_session(
    cli_env: Path, tmp_path: Path
) -> None:
    parent = tmp_path / "plain"
    child = parent / "child"
    child.mkdir(parents=True)
    _save_session("fake-agent", parent, "parent-session", "sid-parent")

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(child),
            "sessions",
            "show",
            "parent-session",
        ]
    )

    assert result.exit_code == ExitCode.SESSION_NOT_FOUND


def test_sandbox_help_lists_flags(cli_env: Path) -> None:
    result = _invoke(["--help"])

    assert result.exit_code == 0
    plain_output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    for flag in (
        "--sandbox",
        "--sandbox-image",
        "--sandbox-ro",
        "--sandbox-rw",
    ):
        assert flag in plain_output


def test_sandbox_invalid_backend_exits_2(cli_env: Path) -> None:
    result = _invoke(["--sandbox", "docker", "config", "show"])

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert "Invalid value" in result.output


def test_sandbox_repeatable_mounts_append_to_config_in_order(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    (cli_env / "config.json").write_text(
        json.dumps(
            {
                "sandbox": {
                    "backend": "none",
                    "extra_ro_paths": ["/opt/config-ro", "/opt/shared"],
                    "extra_rw_paths": ["/var/config-rw", "/var/shared"],
                }
            }
        ),
        encoding="utf-8",
    )
    created: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> _FakePromptAgent:
        created.append(kwargs)
        return _FakePromptAgent()

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--sandbox-ro",
            "/opt/cli-ro-1",
            "--sandbox-ro",
            "/opt/shared",
            "--sandbox-ro",
            "/opt/cli-ro-2",
            "--sandbox-rw",
            "/var/cli-rw-1",
            "--sandbox-rw",
            "/var/shared",
            "prompt",
            "-E",
            "hello",
        ]
    )

    assert result.exit_code == 0
    override = created[0]["sandbox"]
    assert isinstance(override, SandboxOverride)
    assert override.model_fields_set == {"extra_ro_paths", "extra_rw_paths"}
    resolved = resolve_agent_sandbox("fake-agent", override=override)
    assert resolved.backend == "none"
    assert resolved.extra_ro_paths == [
        "/opt/config-ro",
        "/opt/shared",
        "/opt/cli-ro-1",
        "/opt/cli-ro-2",
    ]
    assert resolved.extra_rw_paths == [
        "/var/config-rw",
        "/var/shared",
        "/var/cli-rw-1",
    ]


def test_sandbox_precedence_overrides_per_agent_and_top_level(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    config_file = cli_env / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "agents": {
                    "fake-agent": {
                        "argv": ["fake-agent"],
                        "sandbox": {"backend": "none"},
                    }
                },
                "sandbox": {
                    "backend": "bwrap",
                    "image": "localhost/old:latest",
                },
            }
        ),
        encoding="utf-8",
    )
    created: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> _FakePromptAgent:
        created.append(kwargs)
        return _FakePromptAgent()

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)
    probe = MagicMock(
        side_effect=lambda cfg: SandboxProbeResult(
            backend=cfg.backend, ok=True, detail="ok"
        )
    )
    monkeypatch.setattr("acpterm.cli.probe_sandbox", probe)

    override_agent = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--sandbox",
            "bwrap",
            "prompt",
            "-E",
            "hello",
        ]
    )
    assert override_agent.exit_code == 0
    resolved_agent = resolve_agent_sandbox("fake-agent", override=created[0]["sandbox"])
    assert resolved_agent.backend == "bwrap"
    assert resolved_agent.image == "localhost/old:latest"

    override_podman = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--sandbox",
            "podman",
            "--sandbox-image",
            "localhost/new:latest",
            "prompt",
            "-E",
            "hello",
        ]
    )
    assert override_podman.exit_code == 0
    resolved_podman = resolve_agent_sandbox(
        "fake-agent", override=created[1]["sandbox"]
    )
    assert resolved_podman.backend == "podman"
    assert resolved_podman.image == "localhost/new:latest"

    config_file.write_text(
        json.dumps(
            {
                "agents": {"fake-agent": {"argv": ["fake-agent"]}},
                "sandbox": {"backend": "bwrap"},
            }
        ),
        encoding="utf-8",
    )
    probe.reset_mock()
    override_none = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--sandbox",
            "none",
            "prompt",
            "-E",
            "hello",
        ]
    )
    assert override_none.exit_code == 0
    resolved_none = resolve_agent_sandbox("fake-agent", override=created[2]["sandbox"])
    assert resolved_none.backend == "none"
    probe.assert_not_called()


def test_sandbox_missing_image_exits_usage_error_without_spawning(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    (cli_env / "config.json").write_text("{}", encoding="utf-8")

    def fail_factory(**_kwargs: Any) -> Any:
        raise AssertionError("ACPAgent must not be instantiated")

    monkeypatch.setattr("acpterm.cli.ACPAgent", fail_factory)

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--sandbox",
            "podman",
            "prompt",
            "-E",
            "hello",
        ]
    )

    assert result.exit_code == ExitCode.USAGE_ERROR
    assert "sandbox.image" in result.output


def test_sandbox_probe_failure_reports_detail_and_remediation_without_spawning(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    (cli_env / "config.json").write_text("{}", encoding="utf-8")

    def fail_factory(**_kwargs: Any) -> Any:
        raise AssertionError("ACPAgent must not be instantiated")

    monkeypatch.setattr("acpterm.cli.ACPAgent", fail_factory)
    monkeypatch.setattr(
        "acpterm.cli.probe_sandbox",
        MagicMock(
            return_value=SandboxProbeResult(
                backend="bwrap",
                ok=False,
                detail="bwrap smoke probe failed",
                remediation="Install bubblewrap or disable sandboxing",
            )
        ),
    )

    result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--sandbox",
            "bwrap",
            "prompt",
            "-E",
            "hello",
        ]
    )

    assert result.exit_code == ExitCode.RUNTIME_ERROR
    assert "bwrap smoke probe failed" in result.output
    assert "Install bubblewrap or disable sandboxing" in result.output


def test_sandbox_default_unchanged_passes_none_and_skips_probe(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    (cli_env / "config.json").write_text("{}", encoding="utf-8")
    created: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> _FakePromptAgent:
        created.append(kwargs)
        return _FakePromptAgent()

    monkeypatch.setattr("acpterm.cli.ACPAgent", factory)
    probe = MagicMock()
    monkeypatch.setattr("acpterm.cli.probe_sandbox", probe)

    result = _invoke(["-a", "fake-agent", "-C", str(target), "prompt", "-E", "hello"])

    assert result.exit_code == 0
    assert created[0]["sandbox"] is None
    probe.assert_not_called()


def test_sandbox_validation_applies_to_doctor_and_agent_sessions_list(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    (cli_env / "config.json").write_text("{}", encoding="utf-8")

    def fail_factory(**_kwargs: Any) -> Any:
        raise AssertionError("ACPAgent must not be instantiated")

    monkeypatch.setattr("acpterm.cli.ACPAgent", fail_factory)

    doctor_result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--sandbox",
            "podman",
            "doctor",
        ]
    )
    list_result = _invoke(
        [
            "-a",
            "fake-agent",
            "-C",
            str(target),
            "--sandbox",
            "podman",
            "sessions",
            "list",
        ]
    )

    assert doctor_result.exit_code == ExitCode.USAGE_ERROR
    assert "sandbox.image" in doctor_result.output
    assert list_result.exit_code == ExitCode.USAGE_ERROR
    assert "sandbox.image" in list_result.output


def test_sandbox_corrupt_config_fails_closed_without_spawning(
    cli_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target-repo"
    target.mkdir()
    (cli_env / "config.json").write_text("{broken", encoding="utf-8")

    def fail_factory(**_kwargs: Any) -> Any:
        raise AssertionError("ACPAgent must not be instantiated")

    monkeypatch.setattr("acpterm.cli.ACPAgent", fail_factory)

    result = _invoke(["-a", "fake-agent", "-C", str(target), "prompt", "-E", "hello"])

    assert result.exit_code == ExitCode.RUNTIME_ERROR
    assert "Refusing to resolve sandbox" in result.output
