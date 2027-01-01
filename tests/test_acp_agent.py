from __future__ import annotations

import asyncio
import copy
from io import StringIO
import json
import logging
import os
from pathlib import Path
import stat
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, cast, Literal
from unittest.mock import AsyncMock, MagicMock
import warnings

from acp import schema as acp_schema
from acp.client.connection import ClientSideConnection as _RealClientSideConnection
from acp.connection import StreamDirection, StreamEvent
from acp.exceptions import RequestError
import pytest
from rich.console import Console

from acpterm import (
    cli as cli_module,
    output,
)
from acpterm.acp_agent import (
    _has_model_config_option,
    _is_method_not_found,
    _is_read_only_safe_request,
    _json_stream_observer,
    _MAX_CACHED_TOOL_CALLS,
    _permission_path,
    _READ_ONLY_SAFE_KINDS,
    _resolve_mode_id,
    _sanitize_terminal_text,
    _supports_additional_directories,
    _supports_close_session,
    _supports_delete_session,
    _supports_fork,
    _supports_list_sessions,
    _supports_load_session,
    _supports_resume,
    _supports_session_title,
    _SuppressingJsonStreamObserver,
    _verbose_stream_observer,
    ACPAgent,
    AgentClient,
    PermissionPromptUnavailableError,
    PermissionStats,
    validate_config_option_value,
)
from acpterm.cli import _fetch_and_cache_agent_info
from acpterm.config import Config
from acpterm.hooks import HookDefinition, PermissionHookResult
from acpterm.sandbox import SandboxConfig, SandboxOverride
from acpterm.session_events import (
    AvailableCommandsEvent,
    CompactionUpdateEvent,
    CurrentModeEvent,
    MessageChunkEvent,
    normalize_session_update,
    ThoughtChunkEvent,
    ToolCallStartEvent,
)
from acpterm.transcript import TranscriptRecorder


class _SpawnShortCircuit(RuntimeError):
    """Raised to short-circuit start() after spawn_stdio_transport is invoked."""


def _make_tool_call(
    kind: str | None,
    title: str | None = "Test tool",
    name: str | None = None,
    raw_input: Any = None,
    content: Any = None,
) -> acp_schema.ToolCallUpdate:
    # Build a real ToolCallUpdate without validation so tests can model agents
    # that send out-of-schema kinds or unparsed content verbatim.
    return acp_schema.ToolCallUpdate.model_construct(
        tool_call_id="test-call",
        kind=kind,
        title=title,
        name=name,
        raw_input=raw_input,
        content=content,
        locations=None,
    )


def _make_option(
    option_id: str = "allow_always", kind: str = "allow_once"
) -> acp_schema.PermissionOption:
    return acp_schema.PermissionOption(
        option_id=option_id,
        name=option_id,
        kind=cast(Any, kind),
    )


_APPROVAL_PATHS = ("read_only", "hook", "auto_approve", "interactive")


def _force_interactive_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("acpterm.acp_agent._can_prompt_interactively", lambda: True)


def _install_tty_streams(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stdin_tty: bool = True,
    stderr_tty: bool = True,
) -> None:
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: stdin_tty))
    monkeypatch.setattr("sys.stderr", SimpleNamespace(isatty=lambda: stderr_tty))


def _error_data(exc: BaseException) -> dict[str, Any]:
    """Return the structured data payload of a RequestError."""
    assert isinstance(exc, RequestError)
    assert isinstance(exc.data, dict)
    return exc.data


def _approval_client(
    path: str,
    recorder: TranscriptRecorder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[AgentClient, acp_schema.ToolCallUpdate]:
    """Build a client whose request_permission reaches the given approval path."""
    if path == "read_only":
        client = AgentClient(
            read_only=True, silent=True, recorder=recorder, project_root=tmp_path
        )
        return client, _make_tool_call("read")
    if path == "hook":

        async def approve(*_args: object, **_kwargs: object) -> PermissionHookResult:
            return PermissionHookResult(code=0, hook_label="approve")

        monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", approve)
        client = AgentClient(
            silent=True,
            recorder=recorder,
            permission_hooks=[HookDefinition(name="approve", on="permission")],
            project_root=tmp_path,
        )
        return client, _make_tool_call("edit")
    if path == "auto_approve":
        client = AgentClient(
            silent=True,
            auto_approve=True,
            recorder=recorder,
            project_root=tmp_path,
        )
        return client, _make_tool_call("edit")
    if path == "interactive":
        _force_interactive_tty(monkeypatch)
        monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", lambda *_a, **_kw: True)
        client = AgentClient(silent=False, recorder=recorder, project_root=tmp_path)
        return client, _make_tool_call("edit")
    raise AssertionError(f"unknown approval path: {path}")


@pytest.mark.asyncio
async def test_write_text_file_creates_parent_directories(tmp_path: Path) -> None:
    client = AgentClient(project_root=tmp_path)
    path = "sub/dir/file.txt"
    content = "hello\nworld"

    await client.write_text_file(session_id="session", path=path, content=content)

    written = tmp_path / path
    assert written.read_text() == content


@pytest.mark.asyncio
async def test_write_text_file_silent(tmp_path: Path) -> None:
    client = AgentClient(silent=True, project_root=tmp_path)
    path = "nested/dir/file.txt"

    await client.write_text_file(session_id="session", path=path, content="kept")

    assert (tmp_path / path).read_text() == "kept"


@pytest.mark.asyncio
async def test_read_text_file_silent(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("alpha\nbeta")
    client = AgentClient(silent=True, project_root=tmp_path)

    resp = await client.read_text_file(session_id="session", path="notes.txt")

    assert resp.content == "alpha\nbeta"


@pytest.mark.asyncio
async def test_read_text_file_limit_without_line(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("\n".join(str(i) for i in range(1, 11)))
    client = AgentClient(project_root=tmp_path)

    resp = await client.read_text_file(session_id="session", path="notes.txt", limit=3)

    assert resp.content == "1\n2\n3"


@pytest.mark.asyncio
async def test_read_text_file_windowed_truncation(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("\n".join(["a", "b", "c", "d", "e"]))
    client = AgentClient(project_root=tmp_path, max_read_lines=3)

    resp = await client.read_text_file(session_id="session", path="notes.txt")

    assert resp.content == (
        "a\nb\nc"
        "\n\n[File truncated: showing 3 of 5 lines. "
        "Use line and limit parameters to paginate.]"
    )


@pytest.mark.asyncio
async def test_read_text_file_under_max_lines(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("a\nb\nc")
    client = AgentClient(project_root=tmp_path, max_read_lines=5)

    resp = await client.read_text_file(session_id="session", path="notes.txt")

    assert resp.content == "a\nb\nc"


@pytest.mark.asyncio
async def test_read_text_file_unbounded_when_max_lines_none(tmp_path: Path) -> None:
    content = "\n".join(f"line-{i}" for i in range(5000))
    (tmp_path / "big.txt").write_text(content)
    client = AgentClient(project_root=tmp_path, max_read_lines=None)

    resp = await client.read_text_file(session_id="session", path="big.txt")

    assert resp.content == content


@pytest.mark.parametrize("max_read_lines", [-1, -2000])
def test_negative_max_read_lines_rejected(tmp_path: Path, max_read_lines: int) -> None:
    with pytest.raises(ValueError, match="max_read_lines"):
        AgentClient(project_root=tmp_path, max_read_lines=max_read_lines)


@pytest.mark.parametrize("max_read_lines", [-1, -2000])
def test_acp_agent_negative_max_read_lines_rejected(
    tmp_path: Path, max_read_lines: int
) -> None:
    with pytest.raises(ValueError, match="max_read_lines"):
        ACPAgent(project_root=tmp_path, max_read_lines=max_read_lines)


@pytest.mark.asyncio
async def test_read_text_file_empty_and_zero_limit(tmp_path: Path) -> None:
    (tmp_path / "empty.txt").write_text("")
    (tmp_path / "trailing.txt").write_text("a\nb\n")
    client = AgentClient(project_root=tmp_path)

    empty_resp = await client.read_text_file(session_id="session", path="empty.txt")
    assert empty_resp.content == ""

    zero_resp = await client.read_text_file(
        session_id="session", path="trailing.txt", limit=0
    )
    assert zero_resp.content == ""

    trailing_resp = await client.read_text_file(
        session_id="session", path="trailing.txt"
    )
    assert trailing_resp.content == "a\nb"


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [-1, -10])
async def test_read_text_file_rejects_negative_limit(
    tmp_path: Path, limit: int
) -> None:
    (tmp_path / "notes.txt").write_text("a\nb\nc")
    client = AgentClient(project_root=tmp_path)

    with pytest.raises(ValueError, match="limit"):
        await client.read_text_file(session_id="session", path="notes.txt", limit=limit)


@pytest.mark.asyncio
async def test_read_text_file_zero_limit_returns_empty(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("a\nb\nc")
    client = AgentClient(project_root=tmp_path)

    resp = await client.read_text_file(session_id="session", path="notes.txt", limit=0)

    assert resp.content == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute"])
@pytest.mark.parametrize("operation", ["read", "write"])
async def test_file_rpc_allows_in_root_paths(
    tmp_path: Path, absolute: bool, operation: str
) -> None:
    client = AgentClient(project_root=tmp_path)
    target = tmp_path / "sub" / "file.txt"
    target.parent.mkdir(parents=True)
    path = str(target) if absolute else "sub/file.txt"

    if operation == "write":
        await client.write_text_file(session_id="session", path=path, content="written")
        assert target.read_text() == "written"
    else:
        target.write_text("existing")
        resp = await client.read_text_file(session_id="session", path=path)
        assert resp.content == "existing"


def _escaped_targets(root: Path) -> list[str]:
    outside = root.parent / f"{root.name}-escape.txt"
    return ["../escape.txt", "sub/../../escape.txt", str(outside)]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["read", "write"])
async def test_file_rpc_rejects_traversal_and_escaping_paths(
    tmp_path: Path, operation: str
) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-escape.txt"
    outside.write_text("secret")
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(project_root=tmp_path, recorder=recorder)

    for path in _escaped_targets(tmp_path):
        with pytest.raises(RequestError) as info:
            if operation == "write":
                await client.write_text_file(
                    session_id="session", path=path, content="pwned"
                )
            else:
                await client.read_text_file(session_id="session", path=path)

        assert info.value.code == -32602
        data = _error_data(info.value)
        assert data["path"] == path
        assert "escapes workspace root" in data["reason"].lower()

    assert outside.read_text() == "secret"
    # Both `..` traversal cases resolve to <tmp_path.parent>/escape.txt.
    assert not (tmp_path.parent / "escape.txt").exists()
    assert recorder.file_operations == []


@pytest.mark.asyncio
async def test_file_rpc_rejects_symlink_that_escapes_workspace(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("secret")
    (tmp_path / "link.txt").symlink_to(outside)
    client = AgentClient(project_root=tmp_path)

    for operation in ("read", "write"):
        with pytest.raises(RequestError) as info:
            if operation == "write":
                await client.write_text_file(
                    session_id="session", path="link.txt", content="pwned"
                )
            else:
                await client.read_text_file(session_id="session", path="link.txt")

        assert info.value.code == -32602
        assert _error_data(info.value)["path"] == "link.txt"

    assert outside.read_text() == "secret"


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["read", "write"])
async def test_masked_paths_reject_direct_symlink_and_traversal(
    tmp_path: Path, operation: str
) -> None:
    (tmp_path / ".env").write_text("SECRET=1")
    (tmp_path / "sub").mkdir()
    (tmp_path / "alias.txt").symlink_to(tmp_path / ".env")
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        project_root=tmp_path,
        recorder=recorder,
        masked_paths=[Path(".env"), tmp_path / ".env"],
    )
    paths = [
        ".env",
        "./.env",
        "sub/../.env",
        str(tmp_path / ".env"),
        "alias.txt",
    ]

    for path in paths:
        with pytest.raises(RequestError) as info:
            if operation == "write":
                await client.write_text_file(
                    session_id="session", path=path, content="pwned"
                )
            else:
                await client.read_text_file(session_id="session", path=path)

        assert info.value.code == -32602
        assert info.value.data == {"path": path, "reason": "Path is masked"}

    assert (tmp_path / ".env").read_text() == "SECRET=1"
    assert recorder.file_operations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["read", "write"])
async def test_masked_paths_reject_nested_and_nonexistent_targets(
    tmp_path: Path, operation: str
) -> None:
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    target = secrets / "inner.txt"
    target.write_text("secret")
    client = AgentClient(
        project_root=tmp_path,
        masked_paths=[Path("secrets"), Path(".env.local")],
    )

    for path in ("secrets", "secrets/inner.txt", ".env.local"):
        with pytest.raises(RequestError) as info:
            if operation == "write":
                await client.write_text_file(
                    session_id="session", path=path, content="pwned"
                )
            else:
                await client.read_text_file(session_id="session", path=path)

        assert info.value.code == -32602
        assert info.value.data == {"path": path, "reason": "Path is masked"}

    assert target.read_text() == "secret"
    assert not (tmp_path / ".env.local").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("masked_paths", [None, []], ids=["default", "empty"])
async def test_masked_paths_unset_preserves_behavior(
    tmp_path: Path, masked_paths: list[Path] | None
) -> None:
    (tmp_path / ".env").write_text("SECRET=1")
    (tmp_path / ".env.example").write_text("EXAMPLE=1")
    client = AgentClient(project_root=tmp_path, masked_paths=masked_paths)

    resp = await client.read_text_file(session_id="session", path=".env")
    assert resp.content == "SECRET=1"
    await client.write_text_file(session_id="session", path=".env", content="NEW=1")
    assert (tmp_path / ".env").read_text() == "NEW=1"


@pytest.mark.asyncio
async def test_masked_paths_allow_prefix_sibling(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=1")
    (tmp_path / ".env.example").write_text("EXAMPLE=1")
    client = AgentClient(project_root=tmp_path, masked_paths=[Path(".env")])

    resp = await client.read_text_file(session_id="session", path=".env.example")
    assert resp.content == "EXAMPLE=1"
    await client.write_text_file(
        session_id="session", path=".env.example", content="UPDATED=1"
    )
    assert (tmp_path / ".env.example").read_text() == "UPDATED=1"
    assert (tmp_path / ".env").read_text() == "SECRET=1"


@pytest.mark.asyncio
async def test_read_text_file_missing_path_maps_to_resource_not_found(
    tmp_path: Path,
) -> None:
    client = AgentClient(project_root=tmp_path)

    with pytest.raises(RequestError) as info:
        await client.read_text_file(session_id="session", path="missing.txt")

    assert info.value.code == -32002
    assert info.value.data == {"uri": str((tmp_path / "missing.txt").resolve())}


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["read", "write", "mkdir"])
async def test_file_rpc_maps_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    (tmp_path / "file.txt").write_text("existing")
    client = AgentClient(project_root=tmp_path)

    def deny(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("permission denied by test")

    if operation == "read":
        monkeypatch.setattr(Path, "open", deny)
        coro = client.read_text_file(session_id="session", path="file.txt")
    else:
        monkeypatch.setattr(
            Path, "write_text" if operation == "write" else "mkdir", deny
        )
        coro = client.write_text_file(
            session_id="session", path="file.txt", content="new"
        )

    with pytest.raises(RequestError) as info:
        await coro

    assert info.value.code == -32602
    data = _error_data(info.value)
    assert data["path"] == "file.txt"
    assert data["reason"]


@pytest.mark.asyncio
async def test_start_advertises_terminal_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)

    agent = ACPAgent(project_root=tmp_path, silent=True)
    await agent.start(load_existing=False)

    call = conn.initialize.await_args
    assert call is not None
    capabilities = call.kwargs["client_capabilities"]
    assert capabilities.terminal is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [RequestError(-32000, "initialize failed"), asyncio.CancelledError()],
    ids=["request_error", "cancelled"],
)
async def test_start_cleanup_on_initialize_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    conn = _FakeConnection()
    conn.initialize.side_effect = error
    _install_start_harness(monkeypatch, conn)
    transport = _FakeTransport()
    monkeypatch.setattr(
        "acpterm.acp_agent.spawn_stdio_transport", lambda *_a, **_k: transport
    )

    agent = ACPAgent(project_root=tmp_path, silent=True)

    with pytest.raises(type(error)):
        await agent.start(load_existing=False)

    conn.new_session.assert_not_awaited()
    conn.close.assert_awaited_once_with()
    assert transport.exit_count == 1
    assert agent._process is None
    assert agent._conn is None
    assert agent._transport_ctx is None
    assert agent._session_id is None


@pytest.mark.asyncio
async def test_start_cleanup_on_new_session_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.side_effect = RuntimeError("new session failed")
    _install_start_harness(monkeypatch, conn)
    transport = _FakeTransport()
    monkeypatch.setattr(
        "acpterm.acp_agent.spawn_stdio_transport", lambda *_a, **_k: transport
    )

    agent = ACPAgent(project_root=tmp_path, silent=True)

    with pytest.raises(RuntimeError, match="new session failed"):
        await agent.start(load_existing=False)

    conn.new_session.assert_awaited_once()
    conn.close.assert_awaited_once_with()
    assert transport.exit_count == 1
    assert agent._process is None
    assert agent._conn is None
    assert agent._transport_ctx is None
    assert agent._session_id is None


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


class _FakeInfoTransport:
    async def __aenter__(self) -> tuple[object, object, None]:
        return object(), object(), None

    async def __aexit__(self, *_exc: object) -> bool:
        return False


@pytest.mark.asyncio
async def test_caching_client_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = _FakeCachingConnection()
    monkeypatch.setattr(
        "acp.client.connection.ClientSideConnection", lambda *_a, **_k: conn
    )
    monkeypatch.setattr(
        "acp.transports.spawn_stdio_transport", lambda *_a, **_k: _FakeInfoTransport()
    )
    monkeypatch.setattr(
        "acpterm.config.resolve_agent_spawn",
        lambda _name: (["fake-agent"], {"FAKE": "1"}),
    )
    monkeypatch.setattr("acpterm.cli.agent_cache.store", lambda *_a, **_k: None)
    monkeypatch.setattr("acpterm.cli.asyncio.sleep", AsyncMock())

    await _fetch_and_cache_agent_info("fake-agent")

    call = conn.initialize.await_args
    assert call is not None
    capabilities = call.kwargs["client_capabilities"]
    assert capabilities.terminal is False
    assert capabilities.elicitation is None


def _permission_options() -> list[acp_schema.PermissionOption]:
    return [
        acp_schema.PermissionOption(option_id="allow", name="Allow", kind="allow_once"),
        acp_schema.PermissionOption(
            option_id="reject", name="Reject", kind="reject_once"
        ),
    ]


@pytest.mark.asyncio
async def test_permission_tool_call_update_populates_path_command_and_raw_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real ACP ToolCallUpdate locations and raw_input reach the hook environment."""
    captured: dict[str, Any] = {}

    async def capture(
        event: Any, *_args: object, **_kwargs: object
    ) -> PermissionHookResult:
        captured["event"] = event
        return PermissionHookResult(code=1, hook_label="capture")

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", capture)
    client = AgentClient(
        silent=True,
        permission_hooks=[HookDefinition(name="capture", on="permission")],
        project_root=tmp_path,
    )
    tool_call = acp_schema.ToolCallUpdate(
        tool_call_id="call-1",
        kind="read",
        title="Access paths outside trusted directories",
        locations=[acp_schema.ToolCallLocation(path="/etc/hosts")],
        raw_input={"path": "/etc/hosts", "command": "cat /etc/hosts"},
    )

    await client.request_permission(
        session_id="s1", tool_call=tool_call, options=_permission_options()
    )

    extra = captured["event"].extra
    assert extra["path"] == "/etc/hosts"
    assert extra["command"] == "cat /etc/hosts"
    assert json.loads(extra["raw_input"]) == {
        "path": "/etc/hosts",
        "command": "cat /etc/hosts",
    }


def _capture_permission_hook(
    monkeypatch: pytest.MonkeyPatch, code: int = 1
) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    async def capture(
        event: Any, *_args: object, **_kwargs: object
    ) -> PermissionHookResult:
        captured["event"] = event
        return PermissionHookResult(code=code, hook_label="capture")

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", capture)
    return captured


def _correlation_client(tmp_path: Path, *, read_only: bool = False) -> AgentClient:
    return AgentClient(
        read_only=read_only,
        silent=True,
        permission_hooks=[HookDefinition(name="capture", on="permission")],
        project_root=tmp_path,
    )


def _text_content(text: str) -> list[acp_schema.ContentToolCallContent]:
    return [
        acp_schema.ContentToolCallContent(
            content=acp_schema.TextContentBlock(text=text)
        )
    ]


async def _request_permission(
    client: AgentClient, session_id: str, tool_call_id: str, title: str = "Probe"
) -> None:
    await client.request_permission(
        session_id=session_id,
        tool_call=acp_schema.ToolCallUpdate(tool_call_id=tool_call_id, title=title),
        options=_permission_options(),
    )


@pytest.mark.asyncio
async def test_correlates_tool_call_kind_for_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only sparse permission delta reuses the kind from its tool_call."""
    captured = _capture_permission_hook(monkeypatch, code=0)
    client = _correlation_client(tmp_path, read_only=True)
    await client.session_update(
        "s1",
        acp_schema.ToolCallStart(
            tool_call_id="c1",
            title="Read README.md",
            kind="read",
            locations=[acp_schema.ToolCallLocation(path="README.md")],
            raw_input={"path": "README.md"},
        ),
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=acp_schema.ToolCallUpdate(tool_call_id="c1", title="Read README.md"),
        options=_permission_options(),
    )

    assert resp.outcome.option_id == "allow"
    assert captured["event"].extra["kind"] == "read"
    assert captured["event"].extra["path"] == "README.md"


@pytest.mark.asyncio
async def test_correlates_cached_fields_for_permission_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sparse permission deltas inherit cached path, command, raw input, and content."""
    captured = _capture_permission_hook(monkeypatch)
    client = _correlation_client(tmp_path)
    await client.session_update(
        "s1",
        acp_schema.ToolCallStart(
            tool_call_id="c1",
            title="Read hosts",
            kind="read",
            name="read_file",
            locations=[acp_schema.ToolCallLocation(path="/etc/hosts")],
            raw_input={"path": "/etc/hosts", "command": "cat /etc/hosts"},
            content=_text_content("cached output"),
        ),
    )

    await _request_permission(client, "s1", "c1", title="Read hosts")

    extra = captured["event"].extra
    assert extra["title"] == "Read hosts"
    assert extra["kind"] == "read"
    assert extra["name"] == "read_file"
    assert extra["path"] == "/etc/hosts"
    assert extra["command"] == "cat /etc/hosts"
    assert json.loads(extra["raw_input"]) == {
        "path": "/etc/hosts",
        "command": "cat /etc/hosts",
    }
    assert "cached output" in extra["content"]


@pytest.mark.asyncio
async def test_correlates_explicit_fields_override_cached_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-None fields on the permission delta win over cached tool-call metadata."""
    captured = _capture_permission_hook(monkeypatch)
    client = _correlation_client(tmp_path)
    await client.session_update(
        "s1",
        acp_schema.ToolCallStart(
            tool_call_id="c1",
            title="Cached title",
            kind="read",
            name="cached_name",
            locations=[acp_schema.ToolCallLocation(path="/cached/path")],
            raw_input={"path": "/cached/path"},
            content=_text_content("cached output"),
        ),
    )

    await client.request_permission(
        session_id="s1",
        tool_call=acp_schema.ToolCallUpdate(
            tool_call_id="c1",
            title="Explicit title",
            kind="execute",
            name="explicit_name",
            locations=[acp_schema.ToolCallLocation(path="/explicit/path")],
            raw_input={"path": "/explicit/path", "command": "echo explicit"},
            content=_text_content("explicit output"),
        ),
        options=_permission_options(),
    )

    extra = captured["event"].extra
    assert extra["title"] == "Explicit title"
    assert extra["kind"] == "execute"
    assert extra["name"] == "explicit_name"
    assert extra["path"] == "/explicit/path"
    assert extra["command"] == "echo explicit"
    assert "explicit output" in extra["content"]
    assert "cached output" not in extra["content"]


@pytest.mark.asyncio
async def test_correlates_progress_update_fields_for_permission_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tool_call_update merges into prior tool_call metadata instead of replacing it."""
    captured = _capture_permission_hook(monkeypatch)
    client = _correlation_client(tmp_path)
    await client.session_update(
        "s1",
        acp_schema.ToolCallStart(
            tool_call_id="c1",
            title="Read hosts",
            kind="read",
            name="read_file",
        ),
    )
    await client.session_update(
        "s1",
        acp_schema.ToolCallProgress(
            tool_call_id="c1",
            locations=[acp_schema.ToolCallLocation(path="/etc/hosts")],
            raw_input={"command": "cat /etc/hosts"},
            content=_text_content("progress output"),
        ),
    )

    await _request_permission(client, "s1", "c1", title="Read hosts")

    extra = captured["event"].extra
    assert extra["kind"] == "read"
    assert extra["name"] == "read_file"
    assert extra["path"] == "/etc/hosts"
    assert extra["command"] == "cat /etc/hosts"
    assert "progress output" in extra["content"]


@pytest.mark.asyncio
async def test_tool_call_cache_is_isolated_by_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cached metadata never bleeds from one session into another."""
    captured = _capture_permission_hook(monkeypatch)
    client = _correlation_client(tmp_path)
    await client.session_update(
        "s1",
        acp_schema.ToolCallStart(
            tool_call_id="c1",
            title="Read hosts",
            kind="read",
            locations=[acp_schema.ToolCallLocation(path="/etc/hosts")],
        ),
    )

    await _request_permission(client, "s2", "c1", title="Read hosts")

    assert captured["event"].extra["kind"] == "unknown"
    assert captured["event"].extra["path"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("update_type", ["start", "progress"])
@pytest.mark.parametrize("status", ["completed", "failed"])
async def test_tool_call_cache_evicts_terminal_status(
    update_type: str,
    status: Literal["completed", "failed"],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Terminal tool-call statuses evict cached entries to bound memory."""
    captured = _capture_permission_hook(monkeypatch)
    client = _correlation_client(tmp_path)
    await client.session_update(
        "s1",
        acp_schema.ToolCallStart(
            tool_call_id="c1",
            title="Read hosts",
            kind="read",
            locations=[acp_schema.ToolCallLocation(path="/etc/hosts")],
        ),
    )
    terminal = (
        acp_schema.ToolCallStart(tool_call_id="c1", title="Read hosts", status=status)
        if update_type == "start"
        else acp_schema.ToolCallProgress(tool_call_id="c1", status=status)
    )
    await client.session_update("s1", terminal)

    await _request_permission(client, "s1", "c1", title="Read hosts")

    assert captured["event"].extra["kind"] == "unknown"
    assert captured["event"].extra["path"] == ""


@pytest.mark.asyncio
async def test_tool_call_cache_bounds_per_session_and_refreshes_recent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cache evicts the oldest entry while refreshes preserve recently used ones."""
    captured = _capture_permission_hook(monkeypatch)
    client = _correlation_client(tmp_path)
    for index in range(_MAX_CACHED_TOOL_CALLS):
        await client.session_update(
            "s1",
            acp_schema.ToolCallStart(
                tool_call_id=f"c{index}",
                title=f"Read {index}",
                kind="read",
            ),
        )
    await client.session_update(
        "s1",
        acp_schema.ToolCallProgress(tool_call_id="c0", kind="read"),
    )
    await client.session_update(
        "s1",
        acp_schema.ToolCallStart(
            tool_call_id="newest", title="Read newest", kind="read"
        ),
    )

    await _request_permission(client, "s1", "c0")
    assert captured["event"].extra["kind"] == "read"
    await _request_permission(client, "s1", "c1")
    assert captured["event"].extra["kind"] == "unknown"
    await _request_permission(client, "s1", "newest")
    assert captured["event"].extra["kind"] == "read"


@pytest.mark.asyncio
async def test_tool_call_cache_clear_targets_single_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """clear_tool_call_cache removes one session's entries or all of them."""
    captured = _capture_permission_hook(monkeypatch)
    client = _correlation_client(tmp_path)
    for session_id, tool_call_id in (("s1", "c1"), ("s2", "c2")):
        await client.session_update(
            session_id,
            acp_schema.ToolCallStart(
                tool_call_id=tool_call_id, title="Read", kind="read"
            ),
        )

    client.clear_tool_call_cache("s1")

    await _request_permission(client, "s1", "c1")
    assert captured["event"].extra["kind"] == "unknown"
    await _request_permission(client, "s2", "c2")
    assert captured["event"].extra["kind"] == "read"

    client.clear_tool_call_cache()

    await _request_permission(client, "s2", "c2")
    assert captured["event"].extra["kind"] == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_call_id", ["", "   "], ids=["empty", "whitespace"])
async def test_tool_call_cache_ignores_blank_tool_call_ids(
    tool_call_id: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blank tool-call ids are never cached or correlated."""
    captured = _capture_permission_hook(monkeypatch)
    client = _correlation_client(tmp_path)
    await client.session_update(
        "s1",
        acp_schema.ToolCallStart(
            tool_call_id=tool_call_id,
            title="Read",
            kind="read",
            locations=[acp_schema.ToolCallLocation(path="/etc/hosts")],
        ),
    )

    await _request_permission(client, "s1", tool_call_id)

    assert captured["event"].extra["kind"] == "unknown"
    assert captured["event"].extra["path"] == ""


@pytest.mark.asyncio
async def test_tool_call_cache_client_retained_on_start_and_reset_on_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ACPAgent retains its AgentClient for cleanup and drops it on stop."""
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    agent = ACPAgent(project_root=tmp_path, silent=True)

    await agent.start(load_existing=False)

    assert isinstance(agent._client, AgentClient)

    await agent.stop()

    assert agent._client is None


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["close", "delete", "stop"])
async def test_tool_call_cache_cleared_on_agent_cleanup(
    action: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session close, delete, and stop all clear cached tool calls."""
    client = _correlation_client(tmp_path)
    await client.session_update(
        "session-1",
        acp_schema.ToolCallStart(
            tool_call_id="c1",
            title="Read hosts",
            kind="read",
            locations=[acp_schema.ToolCallLocation(path="/etc/hosts")],
        ),
    )
    agent, _conn = _agent_with_conn()
    agent._client = client
    agent._supports_close = True
    agent._supports_delete = True

    if action == "close":
        assert await agent.close_session() is True
    elif action == "delete":
        assert await agent.delete_session() is True
    else:
        await agent.stop()

    captured = _capture_permission_hook(monkeypatch)
    await _request_permission(client, "session-1", "c1", title="Read hosts")

    assert captured["event"].extra["kind"] == "unknown"
    assert captured["event"].extra["path"] == ""
    if action == "stop":
        assert agent._client is None


@pytest.mark.parametrize(
    ("tool_call", "raw_input", "expected"),
    [
        pytest.param(
            acp_schema.ToolCallUpdate(
                tool_call_id="tc-1",
                locations=[acp_schema.ToolCallLocation(path="/loc/object")],
            ),
            {"path": "/raw"},
            "/loc/object",
            id="locations-object",
        ),
        pytest.param(
            acp_schema.ToolCallUpdate(
                tool_call_id="tc-2",
                locations=[
                    acp_schema.ToolCallLocation(path="   "),
                    acp_schema.ToolCallLocation(path="/loc/second"),
                ],
            ),
            None,
            "/loc/second",
            id="locations-skip-blank",
        ),
        pytest.param(
            acp_schema.ToolCallUpdate(tool_call_id="tc-3"),
            {"path": "/raw/path", "file_path": "/raw/file"},
            "/raw/path",
            id="raw-input-path",
        ),
        pytest.param(
            acp_schema.ToolCallUpdate(tool_call_id="tc-4"),
            {"file_path": "/raw/file", "filePath": "/raw/f2"},
            "/raw/file",
            id="raw-input-file-path",
        ),
        pytest.param(
            acp_schema.ToolCallUpdate(tool_call_id="tc-5"),
            {"filePath": "/raw/f2", "uri": "/raw/uri"},
            "/raw/f2",
            id="raw-input-file-path-camel",
        ),
        pytest.param(
            acp_schema.ToolCallUpdate(tool_call_id="tc-6"),
            {"uri": "/raw/uri", "target_path": "/raw/target"},
            "/raw/uri",
            id="raw-input-uri",
        ),
        pytest.param(
            acp_schema.ToolCallUpdate(tool_call_id="tc-7"),
            {"target_path": "/raw/target"},
            "/raw/target",
            id="raw-input-target-path",
        ),
        pytest.param(
            acp_schema.ToolCallUpdate(tool_call_id="tc-8"),
            {"path": Path("/path/object")},
            "/path/object",
            id="raw-input-path-object",
        ),
        pytest.param(
            acp_schema.ToolCallUpdate(tool_call_id="tc-9", locations=[]),
            {
                "path": 7,
                "file_path": None,
                "filePath": [],
                "uri": {},
                "target_path": "",
            },
            "",
            id="rejects-non-path-types",
        ),
        pytest.param(
            acp_schema.ToolCallUpdate(tool_call_id="tc-10"), None, "", id="missing"
        ),
    ],
)
def test_permission_path_precedence_and_bad_inputs(
    tool_call: acp_schema.ToolCallUpdate, raw_input: Any, expected: str
) -> None:
    """Path sources follow strict precedence and reject blank or non-path values."""
    assert _permission_path(tool_call, raw_input) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hook_code", "expected_option", "expected_outcome", "expected_source"),
    [
        (0, "allow", "approved", None),
        (1, "reject", "denied", "policy"),
        (2, "allow", "approved", None),
        (None, "allow", "approved", None),
        (42, "reject", "denied", "policy"),
    ],
    ids=["approve", "deny", "fallback", "no-match", "unexpected"],
)
async def test_read_only_evaluates_permission_hooks_for_read_kind(
    hook_code: int | None,
    expected_option: str,
    expected_outcome: str,
    expected_source: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read-only reads run hooks first and only auto-approve on allow/fallback."""
    captured: dict[str, Any] = {}

    async def result(
        event: Any, *_args: object, **_kwargs: object
    ) -> PermissionHookResult | None:
        captured["event"] = event
        if hook_code is None:
            return None
        reason = "blocked by policy" if hook_code not in (0, 2) else None
        return PermissionHookResult(code=hook_code, hook_label="policy", reason=reason)

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", result)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        read_only=True,
        silent=True,
        recorder=recorder,
        permission_hooks=[HookDefinition(name="policy", on="permission")],
        project_root=tmp_path,
    )
    tool_call = acp_schema.ToolCallUpdate(
        tool_call_id="call-1",
        kind="read",
        title="Read /etc/hosts",
        locations=[acp_schema.ToolCallLocation(path="/etc/hosts")],
    )

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=_permission_options()
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == expected_option
    assert captured["event"].extra["path"] == "/etc/hosts"
    expected_entry: dict[str, str] = {
        "title": "Read /etc/hosts",
        "kind": "read",
        "outcome": expected_outcome,
    }
    if expected_source is not None:
        expected_entry["source"] = expected_source
        expected_entry["reason"] = "blocked by policy"
    assert recorder.permissions == [expected_entry]


@pytest.mark.asyncio
async def test_read_only_hook_approval_does_not_report_auto_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hook-approved read is not reported as an automatic read-only approval."""

    async def approve(*_args: object, **_kwargs: object) -> PermissionHookResult:
        return PermissionHookResult(code=0, hook_label="policy")

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", approve)
    stream = StringIO()
    console = Console(
        file=stream,
        width=200,
        force_terminal=False,
        color_system=None,
        highlight=False,
    )
    monkeypatch.setattr("acpterm.acp_agent._console", console)
    client = AgentClient(
        read_only=True,
        silent=False,
        permission_hooks=[HookDefinition(name="policy", on="permission")],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=acp_schema.ToolCallUpdate(
            tool_call_id="call-1",
            kind="read",
            title="Read README.md",
            locations=[acp_schema.ToolCallLocation(path="README.md")],
        ),
        options=_permission_options(),
    )

    assert resp.outcome.option_id == "allow"
    assert "Auto-approved (read-only safe)" not in stream.getvalue()


@pytest.mark.asyncio
async def test_read_only_permission_hook_denies_out_of_workspace_read(
    tmp_path: Path,
) -> None:
    """A real permission hook sees the path and can block an /etc read."""
    client = AgentClient(
        read_only=True,
        silent=True,
        permission_hooks=[
            HookDefinition(
                name="deny-etc",
                on="permission",
                run='case "$ACPTERM_PERMISSION_PATH" in /etc/*) exit 1 ;; *) exit 0 ;; esac',
            )
        ],
        project_root=tmp_path,
    )
    options = _permission_options()

    blocked = await client.request_permission(
        session_id="s1",
        tool_call=acp_schema.ToolCallUpdate(
            tool_call_id="call-1",
            kind="read",
            title="Read /etc/hosts",
            locations=[acp_schema.ToolCallLocation(path="/etc/hosts")],
        ),
        options=options,
    )
    allowed = await client.request_permission(
        session_id="s1",
        tool_call=acp_schema.ToolCallUpdate(
            tool_call_id="call-2",
            kind="read",
            title="Read README.md",
            locations=[acp_schema.ToolCallLocation(path="README.md")],
        ),
        options=options,
    )

    assert blocked.outcome.option_id == "reject"
    assert allowed.outcome.option_id == "allow"


@pytest.mark.asyncio
async def test_read_only_auto_approves_read_kind(tmp_path: Path) -> None:
    """In read_only mode, permission requests with kind='read' are auto-approved."""
    client = AgentClient(read_only=True, silent=True, project_root=tmp_path)
    tool_call = _make_tool_call("read", title="Read File src/foo.py")
    options = [_make_option("allow")]

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=options
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "allow"


@pytest.mark.asyncio
async def test_read_only_blocks_write_kind(tmp_path: Path) -> None:
    """In read_only mode, write_text_file raises a structured RequestError."""
    client = AgentClient(read_only=True, silent=True, project_root=tmp_path)

    with pytest.raises(RequestError) as info:
        await client.write_text_file(session_id="s1", path="src/foo.py", content="oops")

    assert info.value.code == -32602
    data = _error_data(info.value)
    assert data["path"] == "src/foo.py"
    assert "read-only mode" in data["reason"]
    assert not (tmp_path / "src" / "foo.py").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["edit", "delete", "execute", "other", "unknown"])
async def test_read_only_denies_mutating_kinds_without_prompting(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In read_only mode, mutating kinds are denied before any interactive prompt."""
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        read_only=True, silent=False, recorder=recorder, project_root=tmp_path
    )
    tool_call = _make_tool_call(kind, title=f"Do {kind}")
    options = [_make_option("allow")]

    def fail_prompt(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("interactive prompt must not run in read-only mode")

    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", fail_prompt)

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=options
    )

    assert resp.outcome.outcome == "cancelled"
    assert recorder.permissions == [
        {
            "title": f"Do {kind}",
            "kind": kind,
            "outcome": "denied",
            "source": "read_only",
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("silent", "auto_approve"),
    [(True, False), (False, True), (True, True)],
)
async def test_read_only_denies_mutating_kinds_despite_auto_approval(
    silent: bool, auto_approve: bool, tmp_path: Path
) -> None:
    """--yes and silent mode cannot override read-only denial."""
    client = AgentClient(
        read_only=True,
        silent=silent,
        auto_approve=auto_approve,
        project_root=tmp_path,
    )
    tool_call = _make_tool_call("edit", title="Edit File src/foo.py")

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=[_make_option("allow")]
    )

    assert resp.outcome.outcome == "cancelled"


@pytest.mark.asyncio
@pytest.mark.parametrize("reject_kind", ["reject_once", "reject_always"])
async def test_read_only_denies_mutating_kind_with_reject_option(
    reject_kind: str, tmp_path: Path
) -> None:
    """Read-only denial selects the agent's reject option instead of cancelling."""
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        read_only=True, silent=True, recorder=recorder, project_root=tmp_path
    )
    tool_call = _make_tool_call("execute", title="Run shell")
    options = [
        _make_option("allow-once", kind="allow_once"),
        _make_option("reject-option", kind=reject_kind),
    ]

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=options
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "reject-option"
    assert recorder.permissions == [
        {
            "title": "Run shell",
            "kind": "execute",
            "outcome": "denied",
            "source": "read_only",
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [[_make_option("allow-once", kind="allow_once")], []],
    ids=["allow-only", "no-options"],
)
async def test_denial_without_reject_option_falls_back_to_cancelled(
    options: list[Any], tmp_path: Path
) -> None:
    """Without a reject option the denial stays a schema-valid cancellation."""
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        read_only=True, silent=True, recorder=recorder, project_root=tmp_path
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("execute", title="Run shell"),
        options=options,
    )

    assert resp.outcome.outcome == "cancelled"
    assert recorder.permissions == [
        {
            "title": "Run shell",
            "kind": "execute",
            "outcome": "denied",
            "source": "read_only",
        }
    ]


@pytest.mark.asyncio
async def test_read_only_does_not_run_permission_hooks_for_mutating_kinds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An approving permission hook cannot override read-only denial."""

    async def fail_hook(*_args: object, **_kwargs: object) -> PermissionHookResult:
        raise AssertionError("permission hooks must not run in read-only mode")

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", fail_hook)
    client = AgentClient(
        read_only=True,
        silent=True,
        permission_hooks=[HookDefinition(name="approve", on="permission")],
        project_root=tmp_path,
    )
    tool_call = _make_tool_call("execute", title="Run shell")

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=[_make_option("allow")]
    )

    assert resp.outcome.outcome == "cancelled"


@pytest.mark.asyncio
async def test_read_only_delegate_execute_allows_execute_via_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit hook allow approves kind='execute' when delegation is enabled."""

    async def approve(*_args: object, **_kwargs: object) -> PermissionHookResult:
        return PermissionHookResult(code=0, hook_label="allow")

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", approve)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        read_only=True,
        read_only_delegate_execute=True,
        silent=True,
        recorder=recorder,
        permission_hooks=[HookDefinition(name="allow", on="permission")],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("execute", title="Run git diff"),
        options=[
            _make_option("allow-once", kind="allow_once"),
            _make_option("reject-once", kind="reject_once"),
        ],
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "allow-once"
    assert recorder.permissions == [
        {"title": "Run git diff", "kind": "execute", "outcome": "approved"}
    ]


@pytest.mark.asyncio
async def test_read_only_delegate_execute_forwards_command_to_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The delegated hook receives the raw command, not just agent metadata."""
    captured: dict[str, Any] = {}

    async def capture(
        event: Any, *_args: object, **_kwargs: object
    ) -> PermissionHookResult:
        captured["event"] = event
        return PermissionHookResult(code=1, hook_label="policy")

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", capture)
    client = AgentClient(
        read_only=True,
        read_only_delegate_execute=True,
        silent=True,
        permission_hooks=[HookDefinition(name="policy", on="permission")],
        project_root=tmp_path,
    )
    tool_call = _make_tool_call(
        "execute",
        title="Run git diff",
        raw_input={"command": "git diff", "description": "Show changes"},
        content=[{"type": "terminal", "terminalId": "term-1"}],
    )

    await client.request_permission(
        session_id="s1",
        tool_call=tool_call,
        options=[_make_option("allow-once", kind="allow_once")],
    )

    extra = captured["event"].extra
    assert extra["command"] == "git diff"
    assert json.loads(extra["raw_input"]) == {
        "command": "git diff",
        "description": "Show changes",
    }
    assert json.loads(extra["content"]) == [
        {"terminalId": "term-1", "type": "terminal"}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_input", "expected_option"),
    [
        ({"command": "git diff"}, "allow-once"),
        ({"command": "rm -rf build"}, "reject-once"),
        ({"command": "   "}, "reject-once"),
        ({}, "reject-once"),
        (None, "reject-once"),
        ("git diff", "reject-once"),
    ],
    ids=["allowed", "disallowed", "blank", "missing", "none", "not-a-mapping"],
)
async def test_read_only_delegate_execute_hook_matches_command_env(
    raw_input: Any, expected_option: str, tmp_path: Path
) -> None:
    """Hooks can gate execute requests by the real command; malformed input denies."""
    client = AgentClient(
        read_only=True,
        read_only_delegate_execute=True,
        silent=True,
        permission_hooks=[
            HookDefinition(
                name="allow-git-diff",
                on="permission",
                run='[ "$ACPTERM_PERMISSION_COMMAND" = "git diff" ]',
            )
        ],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("execute", title="Run shell", raw_input=raw_input),
        options=[
            _make_option("allow-once", kind="allow_once"),
            _make_option("reject-once", kind="reject_once"),
        ],
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == expected_option


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hook_code", "expected_source"),
    [(1, "policy"), (2, "read_only"), (None, "read_only"), (42, "policy")],
    ids=["deny", "fallback", "no-match", "unexpected"],
)
@pytest.mark.parametrize(
    ("silent", "auto_approve"),
    [(True, False), (False, True), (True, True), (False, False)],
)
async def test_read_only_delegate_execute_fail_closed(
    hook_code: int | None,
    expected_source: str,
    silent: bool,
    auto_approve: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an explicit hook allow may approve; every fallback path denies."""

    async def result(*_args: object, **_kwargs: object) -> PermissionHookResult | None:
        if hook_code is None:
            return None
        reason = "delegated deny" if hook_code not in (0, 2) else None
        return PermissionHookResult(code=hook_code, hook_label="policy", reason=reason)

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", result)

    def fail_prompt(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("interactive prompt must not run when delegation denies")

    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", fail_prompt)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        read_only=True,
        read_only_delegate_execute=True,
        silent=silent,
        auto_approve=auto_approve,
        recorder=recorder,
        permission_hooks=[HookDefinition(name="policy", on="permission")],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("execute", title="Run rg"),
        options=[
            _make_option("allow-once", kind="allow_once"),
            _make_option("reject-once", kind="reject_once"),
        ],
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "reject-once"
    expected_entry: dict[str, str] = {
        "title": "Run rg",
        "kind": "execute",
        "outcome": "denied",
        "source": expected_source,
    }
    if expected_source == "policy":
        expected_entry["reason"] = "delegated deny"
    assert recorder.permissions == [expected_entry]


@pytest.mark.asyncio
async def test_read_only_delegate_execute_fail_closed_without_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delegation without registered hooks denies instead of auto-approving."""

    async def fail_hook(*_args: object, **_kwargs: object) -> PermissionHookResult:
        raise AssertionError("no hook can run when none are registered")

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", fail_hook)
    client = AgentClient(
        read_only=True,
        read_only_delegate_execute=True,
        silent=True,
        auto_approve=True,
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("execute", title="Run fd"),
        options=[
            _make_option("allow-once", kind="allow_once"),
            _make_option("reject-once", kind="reject_once"),
        ],
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "reject-once"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["edit", "write", "delete", "other", "unknown"])
async def test_read_only_delegate_execute_denies_mutating_kinds(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delegation never opens the door to non-execute mutating kinds."""

    async def fail_hook(*_args: object, **_kwargs: object) -> PermissionHookResult:
        raise AssertionError(f"permission hook must not run for kind={kind}")

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", fail_hook)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        read_only=True,
        read_only_delegate_execute=True,
        silent=True,
        recorder=recorder,
        permission_hooks=[HookDefinition(name="allow", on="permission")],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call(kind, title=f"Do {kind}"),
        options=[
            _make_option("allow-once", kind="allow_once"),
            _make_option("reject-once", kind="reject_once"),
        ],
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "reject-once"
    assert recorder.permissions == [
        {
            "title": f"Do {kind}",
            "kind": kind,
            "outcome": "denied",
            "source": "read_only",
        }
    ]


@pytest.mark.asyncio
async def test_read_only_delegate_execute_keeps_write_text_file_blocked(
    tmp_path: Path,
) -> None:
    """The delegated execute opt-in does not relax filesystem write protection."""
    client = AgentClient(
        read_only=True,
        read_only_delegate_execute=True,
        silent=True,
        permission_hooks=[HookDefinition(name="allow", on="permission", run="true")],
        project_root=tmp_path,
    )

    with pytest.raises(RequestError) as info:
        await client.write_text_file(session_id="s1", path="src/foo.py", content="oops")

    assert info.value.code == -32602
    assert not (tmp_path / "src" / "foo.py").exists()


@pytest.mark.asyncio
async def test_read_only_delegate_execute_forwarded_to_client_on_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ACPAgent forwards the opt-in to AgentClient while keeping writes disabled."""
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    conn._conn = SimpleNamespace(send_request=AsyncMock(), add_observer=MagicMock())
    _install_start_harness(monkeypatch, conn)
    captured: dict[str, Any] = {}

    class _RecordingClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("acpterm.acp_agent.AgentClient", _RecordingClient)
    agent = ACPAgent(
        project_root=tmp_path,
        silent=True,
        read_only=True,
        read_only_delegate_execute=True,
    )

    await agent.start(load_existing=False)

    assert captured["read_only"] is True
    assert captured["read_only_delegate_execute"] is True
    initialize_call = conn.initialize.await_args
    assert initialize_call is not None
    capabilities = initialize_call.kwargs["client_capabilities"]
    assert capabilities.fs.write_text_file is False


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code", [127, 42])
async def test_permission_hook_failure_denies_and_records_denied(
    exit_code: int, tmp_path: Path
) -> None:
    """An unexpected hook exit denies even when --yes/silent would auto-approve."""
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        silent=True,
        auto_approve=True,
        recorder=recorder,
        permission_hooks=[
            HookDefinition(name="broken", on="permission", run=f"exit {exit_code}"),
            HookDefinition(name="approve", on="permission", run="exit 0"),
        ],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit"),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "cancelled"
    assert recorder.permissions == [
        {
            "title": "Test tool",
            "kind": "edit",
            "outcome": "denied",
            "source": "broken",
            "reason": f"exited with unexpected code {exit_code}",
        }
    ]


@pytest.mark.asyncio
async def test_permission_hook_failure_selects_reject_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing hook declines via the reject option rather than cancelling."""

    async def broken_hook(*_args: object, **_kwargs: object) -> PermissionHookResult:
        return PermissionHookResult(
            code=1, hook_label="broken", reason="blocked by rule"
        )

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", broken_hook)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        silent=True,
        auto_approve=True,
        recorder=recorder,
        permission_hooks=[HookDefinition(name="broken", on="permission")],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit"),
        options=[
            _make_option("allow-once", kind="allow_once"),
            _make_option("reject-once", kind="reject_once"),
        ],
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "reject-once"
    assert recorder.permissions == [
        {
            "title": "Test tool",
            "kind": "edit",
            "outcome": "denied",
            "source": "broken",
            "reason": "blocked by rule",
        }
    ]


@pytest.mark.asyncio
async def test_auto_approval_without_allow_option_selects_reject_option(
    tmp_path: Path,
) -> None:
    """An approval path that finds no allow option declines, not cancels."""
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        silent=True,
        auto_approve=True,
        recorder=recorder,
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit"),
        options=[_make_option("reject-always", kind="reject_always")],
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "reject-always"
    assert recorder.permissions == [
        {
            "title": "Test tool",
            "kind": "edit",
            "outcome": "denied",
            "source": "no allow option",
        }
    ]


@pytest.mark.asyncio
async def test_interactive_decline_selects_reject_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interactive decline selects the reject option rather than cancelling."""
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        read_only=False, silent=False, recorder=recorder, project_root=tmp_path
    )
    _force_interactive_tty(monkeypatch)
    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", lambda *_a, **_kw: False)

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="Edit File src/foo.py"),
        options=[
            _make_option("allow-once", kind="allow_once"),
            _make_option("reject-once", kind="reject_once"),
        ],
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "reject-once"
    assert recorder.permissions == [
        {
            "title": "Edit File src/foo.py",
            "kind": "edit",
            "outcome": "denied",
            "source": "user",
        }
    ]


@pytest.mark.asyncio
async def test_permission_hook_launch_failure_denies_without_interactive_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hook that cannot be spawned denies instead of reaching Confirm.ask."""
    real_create = asyncio.create_subprocess_shell

    async def flaky_create(command: str, **kwargs: Any) -> Any:
        if command == "cannot-launch":
            raise OSError(command)
        return await real_create(command, **kwargs)

    def fail_prompt(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("interactive prompt must not run after hook failure")

    monkeypatch.setattr("acpterm.hooks.asyncio.create_subprocess_shell", flaky_create)
    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", fail_prompt)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        silent=False,
        recorder=recorder,
        permission_hooks=[
            HookDefinition(name="broken", on="permission", run="cannot-launch")
        ],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit"),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "cancelled"
    assert recorder.permissions == [
        {
            "title": "Test tool",
            "kind": "edit",
            "outcome": "denied",
            "source": "broken",
            "reason": "OSError: cannot-launch",
        }
    ]


@pytest.mark.asyncio
async def test_permission_hook_undefined_code_denies_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard the defensive branch: any code outside None/0/2 denies.

    The real hook runner only returns 0, 1, 2, or None, so this monkeypatched
    value covers the caller's defensive handling rather than subprocess
    behaviour; 127/42 and spawn failures are exercised end-to-end above.
    """

    async def undefined(*_args: object, **_kwargs: object) -> PermissionHookResult:
        return PermissionHookResult(
            code=7, hook_label="broken", reason="unexpected code"
        )

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", undefined)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        silent=True,
        auto_approve=True,
        recorder=recorder,
        permission_hooks=[HookDefinition(name="broken", on="permission")],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit"),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "cancelled"
    assert recorder.permissions == [
        {
            "title": "Test tool",
            "kind": "edit",
            "outcome": "denied",
            "source": "broken",
            "reason": "unexpected code",
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "permission_hooks",
    [
        pytest.param(
            [HookDefinition(name="fallback", on="permission", run="exit 2")],
            id="exit-2",
        ),
        pytest.param(
            [HookDefinition(name="turn", on="turn_end", run="exit 1")],
            id="no-matching-hook",
        ),
    ],
)
async def test_permission_hook_fallback_still_reaches_auto_approval(
    permission_hooks: list[HookDefinition], tmp_path: Path
) -> None:
    """Explicit fallback and unmatched hooks keep their --yes/silent path."""
    client = AgentClient(
        silent=True,
        auto_approve=True,
        permission_hooks=permission_hooks,
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit"),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "allow"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["edit", "execute"])
async def test_auto_approve_still_allows_mutating_kinds_without_read_only(
    kind: str, tmp_path: Path
) -> None:
    """Without read_only, --yes/silent mode still auto-approves mutating kinds."""
    client = AgentClient(
        read_only=False, silent=True, auto_approve=True, project_root=tmp_path
    )
    tool_call = _make_tool_call(kind, title=f"Do {kind}")

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=[_make_option("allow")]
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "allow"


@pytest.mark.asyncio
async def test_interactive_confirmation_still_allows_mutating_kind_without_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without read_only, an approving interactive prompt still works as before."""
    client = AgentClient(read_only=False, silent=False, project_root=tmp_path)
    tool_call = _make_tool_call("edit", title="Edit File src/foo.py")

    _force_interactive_tty(monkeypatch)
    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", lambda *_a, **_kw: True)

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=[_make_option("allow")]
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "allow"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt_exception",
    [EOFError(), KeyboardInterrupt()],
    ids=["eof", "keyboard-interrupt"],
)
async def test_interactive_prompt_failure_denies_and_records(
    prompt_exception: BaseException, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A closed or interrupted stdin prompt denies instead of erroring the RPC."""
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        read_only=False, silent=False, recorder=recorder, project_root=tmp_path
    )
    tool_call = _make_tool_call("edit", title="Edit File src/foo.py")

    def fail_prompt(*_args: object, **_kwargs: object) -> bool:
        raise prompt_exception

    _force_interactive_tty(monkeypatch)
    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", fail_prompt)

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=[_make_option("allow")]
    )

    assert resp.outcome.outcome == "cancelled"
    assert recorder.permissions == [
        {
            "title": "Edit File src/foo.py",
            "kind": "edit",
            "outcome": "denied",
            "source": "user",
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stdin_tty", "stderr_tty"),
    [(False, True), (True, False), (False, False)],
    ids=["stdin-not-tty", "stderr-not-tty", "both-not-tty"],
)
async def test_non_interactive_deny_skips_prompt_records_metadata_and_notice(
    stdin_tty: bool,
    stderr_tty: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_tty_streams(monkeypatch, stdin_tty=stdin_tty, stderr_tty=stderr_tty)
    err_stream = StringIO()
    monkeypatch.setattr(
        "acpterm.acp_agent._err_console",
        Console(
            file=err_stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )

    def fail_prompt(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("non-interactive deny must not call Confirm.ask")

    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", fail_prompt)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        read_only=False, silent=False, recorder=recorder, project_root=tmp_path
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="Edit File src/foo.py"),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "cancelled"
    assert recorder.permissions == [
        {
            "title": "Edit File src/foo.py",
            "kind": "edit",
            "outcome": "denied",
            "source": "non-interactive",
            "reason": "stdin/stderr is not a TTY",
        }
    ]
    assert client.permission_stats == PermissionStats(approved=0, denied=1)
    notice = err_stream.getvalue()
    assert "Denied" in notice
    assert "not a TTY" in notice


@pytest.mark.asyncio
async def test_non_interactive_deny_notice_suppressed_in_json_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_tty_streams(monkeypatch, stdin_tty=False, stderr_tty=False)
    err_stream = StringIO()
    monkeypatch.setattr(
        "acpterm.acp_agent._err_console",
        Console(
            file=err_stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    monkeypatch.setattr(
        "acpterm.acp_agent.Confirm.ask",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not prompt")),
    )
    client = AgentClient(
        silent=False,
        output_format="json",
        json_strict=True,
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="Edit File src/foo.py"),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "cancelled"
    assert err_stream.getvalue() == ""


def test_can_prompt_interactively_requires_both_tty_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from acpterm.acp_agent import _can_prompt_interactively

    _install_tty_streams(monkeypatch, stdin_tty=True, stderr_tty=True)
    assert _can_prompt_interactively() is True

    _install_tty_streams(monkeypatch, stdin_tty=True, stderr_tty=False)
    assert _can_prompt_interactively() is False

    monkeypatch.setattr("sys.stdin", None)
    assert _can_prompt_interactively() is False

    def closed_stream() -> object:
        raise ValueError("I/O operation on closed file")

    _install_tty_streams(monkeypatch, stdin_tty=True, stderr_tty=True)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=closed_stream))
    assert _can_prompt_interactively() is False


@pytest.mark.asyncio
async def test_non_interactive_fail_denies_with_cancelled_and_records_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_tty_streams(monkeypatch, stdin_tty=False, stderr_tty=True)
    monkeypatch.setattr(
        "acpterm.acp_agent.Confirm.ask",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not prompt")),
    )
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        silent=False,
        recorder=recorder,
        non_interactive_permissions="fail",
        project_root=tmp_path,
    )
    options = [
        _make_option("allow-once", kind="allow_once"),
        _make_option("reject-once", kind="reject_once"),
    ]

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="Edit File src/foo.py"),
        options=options,
    )

    assert isinstance(resp.outcome, acp_schema.DeniedOutcome)
    assert resp.outcome.outcome == "cancelled"
    assert recorder.permissions == [
        {
            "title": "Edit File src/foo.py",
            "kind": "edit",
            "outcome": "denied",
            "source": "non-interactive",
            "reason": "stdin/stderr is not a TTY",
        }
    ]
    assert client.permission_stats == PermissionStats(approved=0, denied=1)
    error = client.permission_prompt_error
    assert isinstance(error, PermissionPromptUnavailableError)
    message = str(error)
    assert message.startswith("PERMISSION_PROMPT_UNAVAILABLE:")
    assert "Edit File src/foo.py" in message
    assert "edit" in message
    assert client.permission_abort_event.is_set()


@pytest.mark.asyncio
async def test_non_interactive_fail_preserves_first_error_on_parallel_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_tty_streams(monkeypatch, stdin_tty=False, stderr_tty=False)
    client = AgentClient(
        silent=False,
        non_interactive_permissions="fail",
        project_root=tmp_path,
    )

    await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="First request"),
        options=[_make_option("allow")],
    )
    await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("execute", title="Second request"),
        options=[_make_option("allow")],
    )

    error = client.permission_prompt_error
    assert error is not None
    assert "First request" in str(error)
    assert "edit" in str(error)
    assert "Second request" not in str(error)
    assert client.permission_stats == PermissionStats(approved=0, denied=2)


@pytest.mark.asyncio
async def test_non_interactive_fail_send_prompt_aborts_and_cancels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_tty_streams(monkeypatch, stdin_tty=False, stderr_tty=True)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        silent=False,
        recorder=recorder,
        non_interactive_permissions="fail",
        project_root=tmp_path,
    )
    agent = ACPAgent(project_root=tmp_path, silent=True)
    conn = _FakeConnection()
    agent._conn = cast(Any, conn)
    agent._session_id = "session-1"
    agent._client = client

    async def prompt_during_turn(*_args: object, **_kwargs: object) -> Any:
        await client.request_permission(
            session_id="s1",
            tool_call=_make_tool_call("execute", title="Run tests"),
            options=[_make_option("allow")],
        )
        await asyncio.sleep(10)
        return _prompt_response()

    conn.prompt = AsyncMock(side_effect=prompt_during_turn)

    with pytest.raises(
        PermissionPromptUnavailableError, match="PERMISSION_PROMPT_UNAVAILABLE"
    ) as exc_info:
        await asyncio.wait_for(agent.send_prompt("prompt"), timeout=1)

    assert "Run tests" in str(exc_info.value)
    conn.cancel.assert_awaited_once_with(session_id="session-1")
    assert recorder.permissions == [
        {
            "title": "Run tests",
            "kind": "execute",
            "outcome": "denied",
            "source": "non-interactive",
            "reason": "stdin/stderr is not a TTY",
        }
    ]
    assert agent.permission_stats == PermissionStats(approved=0, denied=1)


@pytest.mark.asyncio
async def test_non_interactive_fail_precedes_secondary_request_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_tty_streams(monkeypatch, stdin_tty=False, stderr_tty=False)
    client = AgentClient(
        silent=False,
        non_interactive_permissions="fail",
        project_root=tmp_path,
    )
    agent = ACPAgent(project_root=tmp_path, silent=True)
    conn = _FakeConnection()
    agent._conn = cast(Any, conn)
    agent._session_id = "session-1"
    agent._client = client

    async def prompt_then_error(*_args: object, **_kwargs: object) -> Any:
        await client.request_permission(
            session_id="s1",
            tool_call=_make_tool_call("edit", title="Edit file"),
            options=[_make_option("allow")],
        )
        raise RequestError(-32000, "secondary prompt failure")

    conn.prompt = AsyncMock(side_effect=prompt_then_error)

    with pytest.raises(PermissionPromptUnavailableError) as exc_info:
        await agent.send_prompt("prompt")

    assert "PERMISSION_PROMPT_UNAVAILABLE" in str(exc_info.value)
    assert "Edit file" in str(exc_info.value)


@pytest.mark.asyncio
async def test_permission_stats_tracks_mixed_counts_and_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _force_interactive_tty(monkeypatch)
    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", lambda *_a, **_kw: False)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        silent=False,
        permission_mode="approve-reads",
        recorder=recorder,
        project_root=tmp_path,
    )

    await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("read", title="Read file"),
        options=[_make_option("allow")],
    )
    await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="Edit file"),
        options=[_make_option("allow")],
    )

    stats = client.permission_stats
    assert stats == PermissionStats(approved=1, denied=1)
    assert stats.total == 2
    assert stats.all_denied is False
    assert PermissionStats().all_denied is False
    assert PermissionStats(approved=0, denied=1).all_denied is True

    client.reset_turn_permissions()
    assert client.permission_stats == PermissionStats()
    assert client.permission_stats.total == 0


@pytest.mark.asyncio
async def test_permission_stats_reset_at_start_of_each_send_prompt_turn(
    tmp_path: Path,
) -> None:
    client = AgentClient(auto_approve=True, silent=False, project_root=tmp_path)
    agent = ACPAgent(project_root=tmp_path, silent=True)
    conn = _FakeConnection()
    agent._conn = cast(Any, conn)
    agent._session_id = "session-1"
    agent._client = client
    calls = 0

    async def prompt_side_effect(*_args: object, **_kwargs: object) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            await client.request_permission(
                session_id="s1",
                tool_call=_make_tool_call("edit", title="Edit file"),
                options=[_make_option("allow")],
            )
        return _prompt_response()

    conn.prompt = AsyncMock(side_effect=prompt_side_effect)

    await agent.send_prompt("first")
    assert agent.permission_stats == PermissionStats(approved=1, denied=0)

    await agent.send_prompt("second")
    assert agent.permission_stats == PermissionStats(approved=0, denied=0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method_name", "kwargs", "acp_method"),
    [
        ("create_terminal", {"command": "echo"}, "terminal/create"),
        ("terminal_output", {"terminal_id": "t1"}, "terminal/output"),
        ("release_terminal", {"terminal_id": "t1"}, "terminal/release"),
        (
            "wait_for_terminal_exit",
            {"terminal_id": "t1"},
            "terminal/wait_for_exit",
        ),
        ("kill_terminal", {"terminal_id": "t1"}, "terminal/kill"),
    ],
)
async def test_terminal_methods_raise_method_not_found(
    method_name: str, kwargs: dict[str, Any], acp_method: str, tmp_path: Path
) -> None:
    client = AgentClient(project_root=tmp_path)

    with pytest.raises(RequestError) as exc_info:
        await getattr(client, method_name)(session_id="s1", **kwargs)

    assert exc_info.value.code == -32601
    assert exc_info.value.data == {"method": acp_method}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _APPROVAL_PATHS)
async def test_permission_skips_reject_first_options(
    path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = TranscriptRecorder("prompt")
    client, tool_call = _approval_client(path, recorder, tmp_path, monkeypatch)
    options = [
        _make_option("decline", kind="reject_once"),
        _make_option("allow-once", kind="allow_once"),
    ]

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=options
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "allow-once"
    assert recorder.permissions[-1]["outcome"] == "approved"


@pytest.mark.asyncio
async def test_permission_accepts_allow_always_option_kind(tmp_path: Path) -> None:
    client = AgentClient(silent=True, auto_approve=True, project_root=tmp_path)
    tool_call = _make_tool_call("edit")
    option = _make_option("allow-always", kind="allow_always")

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=[option]
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "allow-always"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _APPROVAL_PATHS)
async def test_permission_with_empty_options_uses_allow_always_fallback(
    path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = TranscriptRecorder("prompt")
    client, tool_call = _approval_client(path, recorder, tmp_path, monkeypatch)

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=[]
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "allow_always"
    assert recorder.permissions[-1]["outcome"] == "approved"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _APPROVAL_PATHS)
async def test_permission_with_only_reject_options_denies(
    path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = TranscriptRecorder("prompt")
    client, tool_call = _approval_client(path, recorder, tmp_path, monkeypatch)
    options = [
        _make_option("decline-once", kind="reject_once"),
        _make_option("decline-always", kind="reject_always"),
    ]

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=options
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "decline-once"
    assert recorder.permissions[-1] == {
        "title": tool_call.title,
        "kind": tool_call.kind,
        "outcome": "denied",
        "source": "no allow option",
    }


@pytest.mark.asyncio
async def test_stop_escalates_to_kill_when_terminate_times_out(tmp_path: Path) -> None:
    agent = ACPAgent(project_root=tmp_path)
    process = MagicMock()
    process.wait = AsyncMock(side_effect=[TimeoutError(), None])
    conn = MagicMock()
    conn.close = AsyncMock()
    transport = MagicMock()
    transport.__aexit__ = AsyncMock(return_value=None)
    agent._process = cast(Any, process)
    agent._conn = cast(Any, conn)
    agent._transport_ctx = cast(Any, transport)
    agent._session_id = "s1"

    await agent.stop()

    process.terminate.assert_called_once_with()
    process.kill.assert_called_once_with()
    assert process.wait.await_count == 2
    conn.close.assert_awaited_once_with()
    transport.__aexit__.assert_awaited_once_with(None, None, None)
    assert agent._process is None
    assert agent._conn is None
    assert agent._transport_ctx is None
    assert agent._session_id is None


@pytest.mark.asyncio
async def test_stop_logs_warning_when_kill_wait_times_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    agent = ACPAgent(project_root=tmp_path)
    process = MagicMock()
    process.pid = 4242
    process.wait = AsyncMock(side_effect=[TimeoutError(), TimeoutError()])
    conn = MagicMock()
    conn.close = AsyncMock()
    transport = MagicMock()
    transport.__aexit__ = AsyncMock(return_value=None)
    agent._process = cast(Any, process)
    agent._conn = cast(Any, conn)
    agent._transport_ctx = cast(Any, transport)
    agent._session_id = "s1"

    with caplog.at_level(logging.WARNING, logger="acpterm.acp_agent"):
        await agent.stop()

    assert process.kill.call_count == 1
    assert "4242" in caplog.text
    assert any(
        record.levelno == logging.WARNING and "4242" in record.getMessage()
        for record in caplog.records
    )
    conn.close.assert_awaited_once_with()
    transport.__aexit__.assert_awaited_once_with(None, None, None)
    assert agent._process is None
    assert agent._conn is None
    assert agent._transport_ctx is None
    assert agent._session_id is None


@pytest.mark.asyncio
async def test_start_passes_project_root_as_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, str] = {}

    def fake_spawn(*args: object, **kwargs: object) -> None:
        captured["cwd"] = str(kwargs["cwd"])
        raise _SpawnShortCircuit

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", fake_spawn)
    monkeypatch.setattr(
        "acpterm.acp_agent.resolve_agent_spawn",
        lambda _name: (["fake-agent"], {"FAKE": "1"}),
    )
    monkeypatch.setattr("acpterm.config.Config.load", lambda: _NoConfig())

    agent = ACPAgent(project_root=tmp_path)

    with pytest.raises(_SpawnShortCircuit):
        await agent.start()

    assert captured["cwd"] == str(tmp_path.absolute())


@pytest.mark.asyncio
async def test_start_spawns_with_devnull_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def fake_spawn(*_args: object, **kwargs: object) -> None:
        captured.update(kwargs)
        raise _SpawnShortCircuit

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", fake_spawn)
    monkeypatch.setattr(
        "acpterm.acp_agent.resolve_agent_spawn",
        lambda _name: (["fake-agent"], {"FAKE": "1"}),
    )
    monkeypatch.setattr("acpterm.config.Config.load", lambda: _NoConfig())

    agent = ACPAgent(project_root=tmp_path, silent=True)

    with pytest.raises(_SpawnShortCircuit):
        await agent.start()

    assert captured["stderr"] is asyncio.subprocess.DEVNULL


@pytest.mark.asyncio
async def test_start_structured_agent_passes_argv_and_env_to_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def fake_spawn(*args: object, **kwargs: object) -> None:
        captured["args"] = args
        captured["env"] = kwargs["env"]
        raise _SpawnShortCircuit

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", fake_spawn)
    monkeypatch.setattr(
        "acpterm.acp_agent.resolve_agent_spawn",
        lambda _name: (
            ["opencode", "acp", "arg with space"],
            {"OPENAI_API_KEY": "ok", "PATH": "/bin"},
        ),
    )
    monkeypatch.setattr("acpterm.config.Config.load", lambda: _NoConfig())

    agent = ACPAgent(project_root=tmp_path)

    with pytest.raises(_SpawnShortCircuit):
        await agent.start()

    assert captured["args"] == ("opencode", "acp", "arg with space")
    assert captured["env"] == {"OPENAI_API_KEY": "ok", "PATH": "/bin"}


@pytest.mark.asyncio
async def test_start_command_override_skips_resolve_and_copies_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def fake_spawn(*args: object, **kwargs: object) -> None:
        captured["args"] = args
        captured["env"] = kwargs["env"]
        raise _SpawnShortCircuit

    def fail_resolve(_name: str) -> tuple[list[str], dict[str, str]]:
        raise AssertionError("resolve_agent_spawn should not be called")

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", fake_spawn)
    monkeypatch.setattr("acpterm.acp_agent.resolve_agent_spawn", fail_resolve)

    command = ["my-agent", "--flag"]
    env = {"TOKEN": "abc"}
    agent = ACPAgent(project_root=tmp_path, command=command, env=env)
    command.append("mutated")
    env["TOKEN"] = "mutated"

    with pytest.raises(_SpawnShortCircuit):
        await agent.start()

    assert captured["args"] == ("my-agent", "--flag")
    assert captured["env"] == {"TOKEN": "abc"}


@pytest.mark.asyncio
async def test_start_command_override_without_env_passes_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def fake_spawn(*args: object, **kwargs: object) -> None:
        captured["args"] = args
        captured["env"] = kwargs["env"]
        raise _SpawnShortCircuit

    def fail_resolve(_name: str) -> tuple[list[str], dict[str, str]]:
        raise AssertionError("resolve_agent_spawn should not be called")

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", fake_spawn)
    monkeypatch.setattr("acpterm.acp_agent.resolve_agent_spawn", fail_resolve)

    agent = ACPAgent(project_root=tmp_path, command=["my-agent"])

    with pytest.raises(_SpawnShortCircuit):
        await agent.start()

    assert captured["args"] == ("my-agent",)
    assert captured["env"] is None


@pytest.mark.asyncio
async def test_start_env_override_without_command_resolves_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    resolve_calls: list[str] = []

    def fake_spawn(*args: object, **kwargs: object) -> None:
        captured["args"] = args
        captured["env"] = kwargs["env"]
        raise _SpawnShortCircuit

    def fake_resolve(name: str) -> tuple[list[str], dict[str, str]]:
        resolve_calls.append(name)
        return ["resolved-agent"], {"ORIGINAL": "1"}

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", fake_spawn)
    monkeypatch.setattr("acpterm.acp_agent.resolve_agent_spawn", fake_resolve)
    monkeypatch.setattr("acpterm.config.Config.load", lambda: _NoConfig())

    agent = ACPAgent(
        project_root=tmp_path, agent_binary="custom", env={"OVERRIDE": "1"}
    )

    with pytest.raises(_SpawnShortCircuit):
        await agent.start()

    assert resolve_calls == ["custom"]
    assert captured["args"] == ("resolved-agent",)
    assert captured["env"] == {"OVERRIDE": "1"}


@pytest.mark.asyncio
async def test_start_default_spawn_resolves_command_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    resolve_calls: list[str] = []

    def fake_spawn(*args: object, **kwargs: object) -> None:
        captured["args"] = args
        captured["env"] = kwargs["env"]
        raise _SpawnShortCircuit

    def fake_resolve(name: str) -> tuple[list[str], dict[str, str]]:
        resolve_calls.append(name)
        return ["resolved-agent", "--acp"], {"RESOLVED": "1"}

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", fake_spawn)
    monkeypatch.setattr("acpterm.acp_agent.resolve_agent_spawn", fake_resolve)
    monkeypatch.setattr("acpterm.config.Config.load", lambda: _NoConfig())

    agent = ACPAgent(project_root=tmp_path, agent_binary="custom")

    with pytest.raises(_SpawnShortCircuit):
        await agent.start()

    assert resolve_calls == ["custom"]
    assert captured["args"] == ("resolved-agent", "--acp")
    assert captured["env"] == {"RESOLVED": "1"}


@pytest.mark.parametrize("command", [[], ()])
def test_agent_rejects_empty_command(
    tmp_path: Path, command: list[str] | tuple[str, ...]
) -> None:
    with pytest.raises(ValueError, match="command must not be empty"):
        ACPAgent(project_root=tmp_path, command=command)


@pytest.mark.asyncio
async def test_cleanup_callbacks_and_paths_run_once_on_stop(tmp_path: Path) -> None:
    events: list[str] = []

    def sync_callback() -> None:
        events.append("sync")

    async def async_callback() -> None:
        events.append("async")

    cleanup_file = tmp_path / "temp.txt"
    cleanup_file.write_text("temp")
    cleanup_dir = tmp_path / "temp-dir"
    cleanup_dir.mkdir()
    (cleanup_dir / "inner.txt").write_text("inner")
    outside_file = tmp_path.parent / f"{tmp_path.name}-keep.txt"
    outside_file.write_text("keep")
    outside_dir = tmp_path.parent / f"{tmp_path.name}-keep-dir"
    outside_dir.mkdir(exist_ok=True)
    (outside_dir / "marker.txt").write_text("keep")
    link_file = tmp_path / "link-file.txt"
    link_file.symlink_to(outside_file)
    link_dir = tmp_path / "link-dir"
    link_dir.symlink_to(outside_dir)

    agent = ACPAgent(
        project_root=tmp_path,
        cleanup_callbacks=[sync_callback, async_callback],
        cleanup_paths=[cleanup_file, link_file, link_dir, cleanup_dir],
    )

    await agent.stop()
    await agent.stop()

    assert events == ["sync", "async"]
    assert not cleanup_file.exists()
    assert not cleanup_dir.exists()
    assert not link_file.is_symlink()
    assert not link_dir.is_symlink()
    assert outside_file.read_text() == "keep"
    assert (outside_dir / "marker.txt").read_text() == "keep"


@pytest.mark.asyncio
async def test_cleanup_continues_after_callback_and_path_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    events: list[str] = []
    blocker = tmp_path / "blocker"
    blocker.mkdir()
    (blocker / "child.txt").write_text("x")
    missing = tmp_path / "missing.txt"

    def failing_callback() -> None:
        raise RuntimeError("callback boom")

    def second_callback() -> None:
        events.append("second")

    agent = ACPAgent(
        project_root=tmp_path,
        cleanup_callbacks=[failing_callback, second_callback],
        cleanup_paths=[missing, blocker],
    )

    with caplog.at_level(logging.WARNING, logger="acpterm.acp_agent"):
        await agent.stop()

    assert events == ["second"]
    assert not blocker.exists()
    assert "callback boom" in caplog.text


@pytest.mark.asyncio
async def test_cleanup_runs_on_spawn_failure_and_stays_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    cleanup_file = tmp_path / "temp.txt"
    cleanup_file.write_text("temp")

    def fail_spawn(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("spawn failed")

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", fail_spawn)
    agent = ACPAgent(
        project_root=tmp_path,
        command=["my-agent"],
        cleanup_callbacks=[lambda: events.append("cleanup")],
        cleanup_paths=[cleanup_file],
    )

    with pytest.raises(RuntimeError, match="spawn failed"):
        await agent.start(load_existing=False)

    assert events == ["cleanup"]
    assert not cleanup_file.exists()
    await agent.stop()
    assert events == ["cleanup"]


@pytest.mark.asyncio
async def test_cleanup_runs_when_transport_enter_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    class _FailingTransport:
        async def __aenter__(self) -> tuple[object, object, None]:
            raise RuntimeError("enter failed")

        async def __aexit__(self, *_exc: object) -> bool:
            return False

    monkeypatch.setattr(
        "acpterm.acp_agent.spawn_stdio_transport",
        lambda *_a, **_k: _FailingTransport(),
    )
    agent = ACPAgent(
        project_root=tmp_path,
        command=["my-agent"],
        cleanup_callbacks=[lambda: events.append("cleanup")],
    )

    with pytest.raises(RuntimeError, match="enter failed"):
        await agent.start(load_existing=False)

    assert events == ["cleanup"]


@pytest.mark.asyncio
async def test_cleanup_runs_on_initialize_failure_and_stays_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    cleanup_file = tmp_path / "temp.txt"
    cleanup_file.write_text("temp")
    conn = _FakeConnection()
    conn.initialize.side_effect = RuntimeError("initialize failed")
    _install_start_harness(monkeypatch, conn)
    agent = ACPAgent(
        project_root=tmp_path,
        silent=True,
        cleanup_callbacks=[lambda: events.append("cleanup")],
        cleanup_paths=[cleanup_file],
    )

    with pytest.raises(RuntimeError, match="initialize failed"):
        await agent.start(load_existing=False)

    assert events == ["cleanup"]
    assert not cleanup_file.exists()
    await agent.stop()
    assert events == ["cleanup"]


@pytest.mark.asyncio
async def test_start_forwards_masked_paths_to_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("SECRET=1")
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    agent = ACPAgent(
        project_root=tmp_path,
        silent=True,
        masked_paths=[Path(".env")],
    )

    await agent.start(load_existing=False)
    try:
        assert agent._client is not None
        with pytest.raises(RequestError) as info:
            await agent._client.read_text_file(session_id="fresh", path=".env")
        assert info.value.code == -32602
        assert info.value.data == {"path": ".env", "reason": "Path is masked"}
    finally:
        await agent.stop()


def _argv_contains_sequence(argv: tuple[str, ...], expected: tuple[str, ...]) -> bool:
    return any(
        argv[index : index + len(expected)] == expected
        for index in range(len(argv) - len(expected) + 1)
    )


@pytest.mark.asyncio
async def test_start_sandbox_wraps_command_with_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    extra = tmp_path / "shared"
    extra.mkdir()
    captured: dict[str, object] = {}

    def fake_spawn(*args: object, **kwargs: object) -> None:
        captured["args"] = args
        captured["env"] = kwargs["env"]
        raise _SpawnShortCircuit

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", fake_spawn)
    agent = ACPAgent(
        project_root=workspace,
        command=["fake-agent", "--acp"],
        env={"PATH": "/bin"},
        additional_directories=[extra],
        sandbox=SandboxConfig(
            backend="bwrap",
            network="none",
            bwrap_binary="fake-bwrap",
            use_default_agent_paths=False,
        ),
    )

    with pytest.raises(_SpawnShortCircuit):
        await agent.start()

    args = cast(tuple[str, ...], captured["args"])
    assert args[0] == "fake-bwrap"
    assert "--unshare-net" in args
    assert _argv_contains_sequence(
        args,
        ("--ro-bind", str(extra.resolve()), str(extra.resolve())),
    )
    assert _argv_contains_sequence(
        args,
        ("--bind", str(workspace.resolve()), str(workspace.resolve())),
    )
    assert args[-3:] == ("--", "fake-agent", "--acp")
    assert captured["env"] == {"PATH": "/bin"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("read_only", "expected_flag", "forbidden_flag"),
    [(True, "--ro-bind", "--bind"), (False, "--bind", "--ro-bind")],
    ids=["read_only", "writable"],
)
async def test_start_sandbox_maps_read_only_to_workspace_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read_only: bool,
    expected_flag: str,
    forbidden_flag: str,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    captured: dict[str, object] = {}

    def fake_spawn(*args: object, **_kwargs: object) -> None:
        captured["args"] = args
        raise _SpawnShortCircuit

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", fake_spawn)
    agent = ACPAgent(
        project_root=workspace,
        command=["fake-agent"],
        silent=True,
        read_only=read_only,
        sandbox=SandboxConfig(
            backend="bwrap",
            bwrap_binary="fake-bwrap",
            use_default_agent_paths=False,
        ),
    )

    with pytest.raises(_SpawnShortCircuit):
        await agent.start()

    args = cast(tuple[str, ...], captured["args"])
    workspace_path = str(workspace.resolve())
    assert _argv_contains_sequence(
        args, (expected_flag, workspace_path, workspace_path)
    )
    assert not _argv_contains_sequence(
        args, (forbidden_flag, workspace_path, workspace_path)
    )


@pytest.mark.asyncio
async def test_start_sandbox_resolves_config_with_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    captured: dict[str, object] = {}

    def fake_spawn(*args: object, **_kwargs: object) -> None:
        captured["args"] = args
        raise _SpawnShortCircuit

    def fake_resolve(_name: str) -> tuple[list[str], dict[str, str]]:
        return ["resolved-agent"], {"RESOLVED": "1"}

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", fake_spawn)
    monkeypatch.setattr("acpterm.acp_agent.resolve_agent_spawn", fake_resolve)
    monkeypatch.setattr(
        "acpterm.config.Config.load",
        lambda: Config(
            sandbox=SandboxConfig(
                backend="bwrap",
                bwrap_binary="config-bwrap",
                use_default_agent_paths=False,
            ),
            agents={
                "custom": {
                    "argv": ["resolved-agent"],
                    "sandbox": {"network": "none"},
                }
            },
        ),
    )
    agent = ACPAgent(
        project_root=workspace,
        agent_binary="custom",
        silent=True,
        sandbox=SandboxOverride(network="host"),
    )

    with pytest.raises(_SpawnShortCircuit):
        await agent.start()

    args = cast(tuple[str, ...], captured["args"])
    assert args[0] == "config-bwrap"
    assert "--unshare-net" not in args
    assert args[-2:] == ("--", "resolved-agent")


@pytest.mark.asyncio
async def test_start_sandbox_masks_env_and_configured_paths_for_fs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    custom = workspace / "secrets" / "token.txt"
    custom.parent.mkdir()
    custom.write_text("secret", encoding="utf-8")
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    agent = ACPAgent(
        project_root=workspace,
        silent=True,
        command=["fake-agent"],
        sandbox=SandboxConfig(
            backend="bwrap",
            bwrap_binary="fake-bwrap",
            use_default_agent_paths=False,
            mask_env_file=True,
            masked_paths=["secrets/../secrets/token.txt"],
        ),
    )

    await agent.start(load_existing=False)
    try:
        assert agent._client is not None
        for path in (".env", "secrets/token.txt"):
            with pytest.raises(RequestError) as read_info:
                await agent._client.read_text_file(session_id="fresh", path=path)
            assert read_info.value.data == {"path": path, "reason": "Path is masked"}
            with pytest.raises(RequestError) as write_info:
                await agent._client.write_text_file(
                    session_id="fresh", path=path, content="overwritten"
                )
            assert write_info.value.data == {"path": path, "reason": "Path is masked"}
        assert not (workspace / ".env").exists()
        assert custom.read_text(encoding="utf-8") == "secret"
    finally:
        await agent.stop()


@pytest.mark.asyncio
async def test_start_sandbox_cleanup_removes_podman_env_file_on_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    captured: dict[str, object] = {}

    def capture_spawn(*args: object, **_kwargs: object) -> _FakeTransport:
        captured["args"] = args
        return _FakeTransport()

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", capture_spawn)
    agent = ACPAgent(
        project_root=workspace,
        silent=True,
        command=["fake-agent"],
        sandbox=SandboxConfig(
            backend="podman",
            image="localhost/agent:latest",
            podman_binary="fake-podman",
            use_default_agent_paths=False,
        ),
    )

    await agent.start(load_existing=False)
    try:
        args = cast(tuple[str, ...], captured["args"])
        assert args[0] == "fake-podman"
        env_file = Path(args[args.index("--env-file") + 1])
        assert env_file.exists()
    finally:
        await agent.stop()
    assert not env_file.exists()


@pytest.mark.asyncio
async def test_start_sandbox_cleanup_removes_podman_env_file_on_spawn_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    captured: dict[str, object] = {}

    def fail_spawn(*args: object, **_kwargs: object) -> None:
        captured["args"] = args
        argv = cast(tuple[str, ...], args)
        env_file = Path(argv[argv.index("--env-file") + 1])
        captured["env_file_exists"] = env_file.exists()
        raise RuntimeError("spawn failed")

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", fail_spawn)
    agent = ACPAgent(
        project_root=workspace,
        silent=True,
        command=["fake-agent"],
        sandbox=SandboxConfig(
            backend="podman",
            image="localhost/agent:latest",
            podman_binary="fake-podman",
            use_default_agent_paths=False,
        ),
    )

    with pytest.raises(RuntimeError, match="spawn failed"):
        await agent.start(load_existing=False)

    args = cast(tuple[str, ...], captured["args"])
    env_file = Path(args[args.index("--env-file") + 1])
    assert captured["env_file_exists"] is True
    assert not env_file.exists()


@pytest.mark.asyncio
async def test_start_sandbox_cleanup_removes_podman_env_file_on_init_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    conn = _FakeConnection()
    conn.initialize.side_effect = RuntimeError("initialize failed")
    _install_start_harness(monkeypatch, conn)
    captured: dict[str, object] = {}

    def capture_spawn(*args: object, **_kwargs: object) -> _FakeTransport:
        captured["args"] = args
        argv = cast(tuple[str, ...], args)
        env_file = Path(argv[argv.index("--env-file") + 1])
        captured["env_file_exists"] = env_file.exists()
        return _FakeTransport()

    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", capture_spawn)
    agent = ACPAgent(
        project_root=workspace,
        silent=True,
        command=["fake-agent"],
        sandbox=SandboxConfig(
            backend="podman",
            image="localhost/agent:latest",
            podman_binary="fake-podman",
            use_default_agent_paths=False,
        ),
    )

    with pytest.raises(RuntimeError, match="initialize failed"):
        await agent.start(load_existing=False)

    args = cast(tuple[str, ...], captured["args"])
    env_file = Path(args[args.index("--env-file") + 1])
    assert captured["env_file_exists"] is True
    assert not env_file.exists()


class _FakeTransport:
    def __init__(self) -> None:
        self.exited = False
        self.exit_count = 0

    async def __aenter__(self) -> tuple[object, object, None]:
        return object(), object(), None

    async def __aexit__(self, *_exc: object) -> bool:
        self.exited = True
        self.exit_count += 1
        return False


class _FakeConnection:
    def __init__(self) -> None:
        self.initialize = AsyncMock()
        self.resume_session = AsyncMock()
        self.load_session = AsyncMock()
        self.fork_session = AsyncMock()
        self.new_session = AsyncMock()
        self.prompt = AsyncMock()
        self.cancel = AsyncMock()
        self.set_config_option = AsyncMock()
        self.set_session_mode = AsyncMock()
        self.delete_session = AsyncMock()
        self.close_session = AsyncMock()
        self.list_sessions = AsyncMock()
        self.set_session_title = AsyncMock()
        self.close = AsyncMock()
        self._conn = SimpleNamespace(send_request=AsyncMock(), add_observer=MagicMock())


class _NoConfig:
    sandbox = SandboxConfig()
    agents: dict[str, object] = {}
    _load_failed = False

    def get_default_model(self, _binary: str | None = None) -> None:
        return None

    def get_default_mode(self, _binary: str | None = None) -> None:
        return None


class _DefaultsConfig:
    sandbox = SandboxConfig()
    agents: dict[str, object] = {}
    _load_failed = False

    def __init__(self, model: str | None = None, mode: str | None = None) -> None:
        self._model = model
        self._mode = mode

    def get_default_model(self, _binary: str | None = None) -> str | None:
        return self._model

    def get_default_mode(self, _binary: str | None = None) -> str | None:
        return self._mode


def _install_start_harness(
    monkeypatch: pytest.MonkeyPatch, conn: _FakeConnection
) -> None:
    monkeypatch.setattr(
        "acpterm.acp_agent.spawn_stdio_transport",
        lambda *_a, **_k: _FakeTransport(),
    )
    monkeypatch.setattr(
        "acpterm.acp_agent.ClientSideConnection", lambda *_a, **_k: conn
    )
    monkeypatch.setattr(
        "acpterm.acp_agent.resolve_agent_spawn",
        lambda _name: (["fake-agent"], {"FAKE": "1"}),
    )
    monkeypatch.setattr("acpterm.agent_cache.store", lambda *_a, **_k: None)
    monkeypatch.setattr("acpterm.config.Config.load", lambda: _NoConfig())


def _init_response(
    *,
    resume: acp_schema.SessionResumeCapabilities | dict[str, Any] | None = None,
    fork: acp_schema.SessionForkCapabilities | None = None,
    load_session: bool | None = None,
    additional_directories: (
        acp_schema.SessionAdditionalDirectoriesCapabilities | None
    ) = None,
    delete: acp_schema.SessionDeleteCapabilities | None = None,
    close: acp_schema.SessionCloseCapabilities | None = None,
    list_capability: acp_schema.SessionListCapabilities | None = None,
    title: acp_schema.SessionTitleCapabilities | None = None,
) -> acp_schema.InitializeResponse:
    return acp_schema.InitializeResponse(
        protocol_version=1,
        agent_capabilities=acp_schema.AgentCapabilities(
            load_session=load_session,
            session_capabilities=acp_schema.SessionCapabilities(
                resume=resume,
                fork=fork,
                additional_directories=additional_directories,
                delete=delete,
                close=close,
                list=list_capability,
                title=title,
            ),
        ),
    )


def _session_response(session_id: str = "new-session") -> acp_schema.NewSessionResponse:
    return acp_schema.NewSessionResponse(session_id=session_id, config_options=[])


def _agent_with_conn() -> tuple[ACPAgent, _FakeConnection]:
    agent = ACPAgent(project_root=Path("."), silent=True)
    conn = _FakeConnection()
    agent._conn = cast(Any, conn)
    agent._session_id = "session-1"
    return agent, conn


def _select_option(
    option_id: str,
    *,
    current_value: str = "",
    options: list[acp_schema.SessionConfigSelectOption] | None = None,
) -> acp_schema.SessionConfigOptionSelect:
    return acp_schema.SessionConfigOptionSelect(
        id=option_id,
        name=option_id.title(),
        current_value=current_value,
        options=options or [],
    )


def _capture_agent_console(monkeypatch: pytest.MonkeyPatch) -> StringIO:
    stream = StringIO()
    monkeypatch.setattr(
        "acpterm.acp_agent._console",
        Console(
            file=stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    return stream


def _capture_agent_consoles(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[StringIO, StringIO]:
    out = StringIO()
    err = StringIO()
    for module in ("acpterm.acp_agent", "acpterm.output"):
        monkeypatch.setattr(
            f"{module}._console",
            Console(
                file=out,
                width=200,
                force_terminal=False,
                color_system=None,
                highlight=False,
            ),
        )
        monkeypatch.setattr(
            f"{module}._err_console",
            Console(
                file=err,
                width=200,
                force_terminal=False,
                color_system=None,
                highlight=False,
            ),
        )
    return out, err


@pytest.mark.parametrize(
    "direction", [StreamDirection.OUTGOING, StreamDirection.INCOMING]
)
def test_json_stream_observer_emits_raw_wire_message_as_ndjson(
    monkeypatch: pytest.MonkeyPatch, direction: StreamDirection
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    message = {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"update": {"text": "héllo"}},
    }

    _json_stream_observer(StreamEvent(direction=direction, message=message))

    assert out.getvalue() == (
        '{"jsonrpc":"2.0","method":"session/update",'
        '"params":{"update":{"text":"héllo"}}}\n'
    )


@pytest.mark.asyncio
async def test_json_mode_registers_wire_stream_observer_and_emits_ndjson(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    out, err = _capture_agent_consoles(monkeypatch)
    agent = ACPAgent(project_root=tmp_path, silent=False, output_format="json")
    try:
        await agent.start(load_existing=False)

        add_observer = conn._conn.add_observer
        assert add_observer.call_count == 1
        observer = add_observer.call_args.args[0]
        observer(
            StreamEvent(
                direction=StreamDirection.OUTGOING,
                message={"jsonrpc": "2.0", "method": "initialize", "id": 0},
            )
        )
        observer(
            StreamEvent(
                direction=StreamDirection.INCOMING,
                message={"jsonrpc": "2.0", "id": 0, "result": {}},
            )
        )
    finally:
        await agent.stop()

    assert out.getvalue() == (
        '{"jsonrpc":"2.0","method":"initialize","id":0}\n'
        '{"jsonrpc":"2.0","id":0,"result":{}}\n'
    )
    assert err.getvalue() == ""


def _parse_ndjson(stream: StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def _session_update_message(update: dict[str, Any]) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": "sess-1",
            "update": update,
            "_meta": {"params": "meta"},
        },
    }


class _QueueTransport:
    def __init__(self) -> None:
        self.incoming: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.sent: list[dict[str, Any]] = []

    async def send(self, message: dict[str, Any]) -> None:
        self.sent.append(copy.deepcopy(message))

    async def receive(self) -> dict[str, Any] | None:
        return await self.incoming.get()

    async def close(self) -> None:
        await self.incoming.put(None)


def test_suppress_reads_json_read_text_file_response_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    request = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "fs/read_text_file",
        "params": {"sessionId": "sess-1", "path": "notes.txt"},
    }
    response = {
        "jsonrpc": "2.0",
        "id": 7,
        "result": {"content": "alpha\nbeta", "_meta": {"source": "fs"}},
    }
    original_request = copy.deepcopy(request)
    original_response = copy.deepcopy(response)

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=request))
    observer(StreamEvent(direction=StreamDirection.OUTGOING, message=response))

    messages = _parse_ndjson(out)
    assert messages == [
        original_request,
        {
            "jsonrpc": "2.0",
            "id": 7,
            "result": {
                "content": "[read output suppressed: 2 lines, 10 B]",
                "_meta": {"source": "fs"},
            },
        },
    ]
    assert "alpha" not in out.getvalue()
    assert response == original_response


@pytest.mark.parametrize(
    ("request_id", "redacted"),
    [
        pytest.param(7, True, id="int"),
        pytest.param("req-7", True, id="str"),
        pytest.param(True, False, id="bool"),
        pytest.param(1.5, False, id="float"),
        pytest.param(None, False, id="null"),
    ],
)
def test_suppress_reads_json_read_text_file_validates_ids(
    monkeypatch: pytest.MonkeyPatch, request_id: object, redacted: bool
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    request = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "fs/read_text_file",
        "params": {"sessionId": "sess-1", "path": "notes.txt"},
    }
    response = {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": {"content": "body"},
    }

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=request))
    observer(StreamEvent(direction=StreamDirection.OUTGOING, message=response))

    messages = _parse_ndjson(out)
    assert messages[0] == request
    expected_content = "[read output suppressed: 1 line, 4 B]" if redacted else "body"
    assert messages[1]["result"]["content"] == expected_content


@pytest.mark.parametrize(
    "result",
    [
        pytest.param({"content": ""}, id="empty-content"),
        pytest.param({"content": None}, id="null-content"),
        pytest.param({"content": 42}, id="non-string-content"),
        pytest.param({}, id="missing-content"),
        pytest.param("not-a-dict", id="non-dict-result"),
    ],
)
def test_suppress_reads_json_read_text_file_edge_results_unchanged(
    monkeypatch: pytest.MonkeyPatch, result: object
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "fs/read_text_file",
        "params": {"sessionId": "sess-1", "path": "notes.txt"},
    }
    response = {"jsonrpc": "2.0", "id": 1, "result": result}

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=request))
    observer(StreamEvent(direction=StreamDirection.OUTGOING, message=response))

    assert _parse_ndjson(out)[1] == response


def test_suppress_reads_json_read_text_file_error_clears_pending_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    request = {
        "jsonrpc": "2.0",
        "id": 9,
        "method": "fs/read_text_file",
        "params": {"sessionId": "sess-1", "path": "missing.txt"},
    }
    error_response = {
        "jsonrpc": "2.0",
        "id": 9,
        "error": {"code": -32002, "message": "not found"},
    }
    later_response = {
        "jsonrpc": "2.0",
        "id": 9,
        "result": {"content": "later body"},
    }

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=request))
    observer(StreamEvent(direction=StreamDirection.OUTGOING, message=error_response))
    observer(StreamEvent(direction=StreamDirection.OUTGOING, message=later_response))

    assert _parse_ndjson(out) == [request, error_response, later_response]


def test_suppress_reads_json_tool_call_redacts_start_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    message = _session_update_message(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-1",
            "title": "Read notes.txt",
            "kind": "read",
            "status": "in_progress",
            "content": [
                {
                    "type": "content",
                    "content": {
                        "type": "text",
                        "text": "line1\nline2",
                        "_meta": {"block": "text"},
                    },
                    "_meta": {"item": "text"},
                },
                {
                    "type": "content",
                    "content": {
                        "type": "resource",
                        "resource": {
                            "uri": "file:///notes.txt",
                            "text": "resource body",
                            "mimeType": "text/plain",
                        },
                        "annotations": {"audience": ["assistant"]},
                    },
                    "_meta": {"item": "resource"},
                },
                {"type": "diff", "path": "notes.txt", "newText": "updated body"},
            ],
            "rawOutput": "raw output",
            "locations": [{"path": "notes.txt"}],
            "_meta": {"update": "meta"},
        }
    )

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=message))

    emitted = _parse_ndjson(out)[0]
    update = emitted["params"]["update"]
    assert emitted["jsonrpc"] == "2.0"
    assert emitted["method"] == "session/update"
    assert emitted["params"]["sessionId"] == "sess-1"
    assert emitted["params"]["_meta"] == {"params": "meta"}
    assert update["sessionUpdate"] == "tool_call"
    assert update["toolCallId"] == "tc-1"
    assert update["title"] == "Read notes.txt"
    assert update["kind"] == "read"
    assert update["status"] == "in_progress"
    assert update["locations"] == [{"path": "notes.txt"}]
    assert update["_meta"] == {"update": "meta"}
    assert update["rawOutput"] == "[read output suppressed: 1 line, 10 B]"
    assert update["content"][0] == {
        "type": "content",
        "content": {
            "type": "text",
            "text": "[read output suppressed: 2 lines, 11 B]",
            "_meta": {"block": "text"},
        },
        "_meta": {"item": "text"},
    }
    assert update["content"][1] == {
        "type": "content",
        "content": {
            "type": "resource",
            "resource": {
                "uri": "file:///notes.txt",
                "text": "[read output suppressed: 1 line, 13 B]",
                "mimeType": "text/plain",
            },
            "annotations": {"audience": ["assistant"]},
        },
        "_meta": {"item": "resource"},
    }
    assert update["content"][2] == {
        "type": "diff",
        "path": "notes.txt",
        "newText": "updated body",
    }
    assert "line1" not in out.getvalue()
    assert "resource body" not in out.getvalue()
    assert "raw output" not in out.getvalue()


def test_suppress_reads_json_tool_call_update_inherits_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    start = _session_update_message(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-2",
            "title": "Read big.py",
            "kind": "read",
            "status": "in_progress",
        }
    )
    update_message = _session_update_message(
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-2",
            "status": "completed",
            "content": [
                {
                    "type": "content",
                    "content": {"type": "text", "text": "secret file contents"},
                }
            ],
            "rawOutput": {"text": "raw"},
        }
    )

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=start))
    observer(StreamEvent(direction=StreamDirection.INCOMING, message=update_message))

    emitted = _parse_ndjson(out)
    assert emitted[0] == start
    update = emitted[1]["params"]["update"]
    assert update["toolCallId"] == "tc-2"
    assert update["status"] == "completed"
    assert update["content"][0]["content"]["text"] == (
        "[read output suppressed: 1 line, 20 B]"
    )
    assert update["rawOutput"] == "[read output suppressed: 1 line, 14 B]"


def test_suppress_reads_json_tool_call_update_explicit_non_read_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    start = _session_update_message(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-3",
            "title": "Read big.py",
            "kind": "read",
        }
    )
    update_message = _session_update_message(
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-3",
            "title": "Run shell",
            "kind": "execute",
            "status": "completed",
            "content": [
                {
                    "type": "content",
                    "content": {"type": "text", "text": "command out"},
                }
            ],
            "rawOutput": "raw command output",
        }
    )

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=start))
    observer(StreamEvent(direction=StreamDirection.INCOMING, message=update_message))

    assert _parse_ndjson(out) == [start, update_message]


def test_suppress_reads_json_tool_call_title_heuristic_for_other_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    message = _session_update_message(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-4",
            "title": "Read src/app.py",
            "kind": "other",
            "content": [
                {
                    "type": "content",
                    "content": {"type": "text", "text": "secret"},
                }
            ],
        }
    )

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=message))

    update = _parse_ndjson(out)[0]["params"]["update"]
    assert update["content"][0]["content"]["text"] == (
        "[read output suppressed: 1 line, 6 B]"
    )


def test_suppress_reads_json_tool_call_direct_text_content_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    message = _session_update_message(
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-5",
            "kind": "read",
            "title": "Read",
            "content": [
                {"type": "text", "text": "direct body"},
                {"type": "text", "text": ""},
                {"type": "text", "text": 42},
            ],
        }
    )

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=message))

    content = _parse_ndjson(out)[0]["params"]["update"]["content"]
    assert content[0]["text"] == "[read output suppressed: 1 line, 11 B]"
    assert content[1]["text"] == ""
    assert content[2]["text"] == 42


@pytest.mark.parametrize(
    ("raw_output", "expected"),
    [
        pytest.param("raw output", "[read output suppressed: 1 line, 10 B]", id="str"),
        pytest.param("héllo", "[read output suppressed: 1 line, 6 B]", id="unicode"),
        pytest.param(
            {"text": "raw"},
            "[read output suppressed: 1 line, 14 B]",
            id="dict",
        ),
        pytest.param(["a", "b"], "[read output suppressed: 1 line, 9 B]", id="list"),
    ],
)
def test_suppress_reads_json_tool_call_redacts_raw_output_variants(
    monkeypatch: pytest.MonkeyPatch, raw_output: object, expected: str
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    message = _session_update_message(
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-6",
            "kind": "read",
            "title": "Read",
            "rawOutput": raw_output,
        }
    )

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=message))

    assert _parse_ndjson(out)[0]["params"]["update"]["rawOutput"] == expected


@pytest.mark.parametrize(
    "raw_output",
    [None, "", {}, [], 0, 1.5, True, False],
    ids=[
        "none",
        "empty-str",
        "empty-dict",
        "empty-list",
        "int",
        "float",
        "true",
        "false",
    ],
)
def test_suppress_reads_json_tool_call_leaves_empty_and_scalar_raw_output(
    monkeypatch: pytest.MonkeyPatch, raw_output: object
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    message = _session_update_message(
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-7",
            "kind": "read",
            "title": "Read",
            "rawOutput": raw_output,
        }
    )

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=message))

    assert _parse_ndjson(out) == [message]


@pytest.mark.parametrize(
    ("kind", "title"),
    [
        ("execute", "Run shell"),
        ("execute", "Read notes.txt"),
        ("edit", "Edit notes.txt"),
        ("search", "Search files"),
        (None, "Run tests"),
        ("other", "List directory"),
    ],
)
def test_suppress_reads_json_tool_call_non_read_unchanged(
    monkeypatch: pytest.MonkeyPatch, kind: str | None, title: str
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    message = _session_update_message(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-8",
            "title": title,
            "kind": kind,
            "status": "in_progress",
            "content": [
                {
                    "type": "content",
                    "content": {"type": "text", "text": "secret output"},
                }
            ],
            "rawOutput": {"text": "secret"},
        }
    )

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=message))

    assert _parse_ndjson(out) == [message]


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            {"jsonrpc": "2.0", "method": "session/update", "params": None},
            id="non-dict-params",
        ),
        pytest.param(
            {"jsonrpc": "2.0", "method": "session/update", "params": {"update": []}},
            id="non-dict-update",
        ),
        pytest.param(
            _session_update_message(
                {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-9",
                    "title": "Read",
                    "kind": "read",
                    "content": "not-a-list",
                }
            ),
            id="non-list-content",
        ),
        pytest.param(
            _session_update_message(
                {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-9",
                    "title": "Read",
                    "kind": "read",
                    "content": [
                        None,
                        "raw",
                        {"type": "content", "content": "bad"},
                        {
                            "type": "content",
                            "content": {"type": "resource", "resource": "bad"},
                        },
                    ],
                }
            ),
            id="malformed-content-items",
        ),
    ],
)
def test_suppress_reads_json_tool_call_malformed_messages_unchanged(
    monkeypatch: pytest.MonkeyPatch, message: dict[str, Any]
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=message))

    assert _parse_ndjson(out) == [message]


def test_suppress_reads_json_redacted_messages_match_acp_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "fs/read_text_file",
        "params": {"sessionId": "sess-1", "path": "notes.txt"},
    }
    response = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": "alpha\nbeta", "_meta": {"source": "fs"}},
    }
    start = _session_update_message(
        {
            "sessionUpdate": "tool_call",
            "toolCallId": "tc-schema",
            "title": "Read notes.txt",
            "kind": "read",
            "status": "in_progress",
            "content": [
                {
                    "type": "content",
                    "content": {"type": "text", "text": "line1\nline2"},
                    "_meta": {"item": "text"},
                },
                {
                    "type": "content",
                    "content": {
                        "type": "resource",
                        "resource": {
                            "uri": "file:///notes.txt",
                            "text": "resource body",
                            "mimeType": "text/plain",
                        },
                    },
                    "_meta": {"item": "resource"},
                },
            ],
            "rawOutput": "raw output",
            "locations": [{"path": "notes.txt"}],
            "_meta": {"update": "meta"},
        }
    )
    update_message = _session_update_message(
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-schema",
            "status": "completed",
            "rawOutput": {"text": "raw"},
        }
    )

    observer(StreamEvent(direction=StreamDirection.INCOMING, message=request))
    observer(StreamEvent(direction=StreamDirection.OUTGOING, message=response))
    observer(StreamEvent(direction=StreamDirection.INCOMING, message=start))
    observer(StreamEvent(direction=StreamDirection.INCOMING, message=update_message))

    lines = out.getvalue().splitlines()
    assert len(lines) == 4
    parsed = [json.loads(line) for line in lines]
    validated_response = acp_schema.ReadTextFileResponse.model_validate(
        parsed[1]["result"]
    )
    assert validated_response.content == "[read output suppressed: 2 lines, 10 B]"
    for message in parsed[2:]:
        notification = acp_schema.SessionNotification.model_validate(message["params"])
        assert notification.session_id == "sess-1"


def test_suppress_reads_json_observer_never_mutates_event_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    observer = _SuppressingJsonStreamObserver()
    sibling_seen: list[dict[str, Any]] = []
    checked: list[tuple[StreamEvent, dict[str, Any]]] = []

    def dispatch(direction: StreamDirection, message: dict[str, Any]) -> None:
        event = StreamEvent(direction=direction, message=message)
        snapshot = copy.deepcopy(message)
        observer(event)
        sibling_seen.append(event.message)
        checked.append((event, snapshot))

    dispatch(
        StreamDirection.INCOMING,
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "fs/read_text_file",
            "params": {"sessionId": "sess-1", "path": "notes.txt"},
        },
    )
    dispatch(
        StreamDirection.OUTGOING,
        {
            "jsonrpc": "2.0",
            "id": 5,
            "result": {"content": "secret\nbody"},
        },
    )
    dispatch(
        StreamDirection.INCOMING,
        _session_update_message(
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-10",
                "kind": "read",
                "title": "Read notes.txt",
                "content": [
                    {
                        "type": "content",
                        "content": {"type": "text", "text": "secret tool body"},
                    }
                ],
                "rawOutput": {"text": "secret raw"},
            }
        ),
    )

    for event, snapshot in checked:
        assert event.message == snapshot
    assert "secret" in json.dumps(sibling_seen[1])
    assert "secret" in json.dumps(sibling_seen[2])
    assert out.getvalue().count("[read output suppressed:") == 3
    assert "secret" not in out.getvalue()


@pytest.mark.asyncio
async def test_suppress_reads_json_unmasked_live_read_text_file_rpc_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = "alpha\nbeta"
    (tmp_path / "notes.txt").write_text(content)
    transport = _QueueTransport()
    live_connections: list[_RealClientSideConnection] = []
    response_seen = asyncio.Event()

    def sibling_observer(event: StreamEvent) -> None:
        if event.direction == StreamDirection.OUTGOING and "result" in event.message:
            response_seen.set()

    def fake_connection(client: Any, *_args: Any, **_kwargs: Any) -> Any:
        real = _RealClientSideConnection(client, transport)
        live_connections.append(real)
        return SimpleNamespace(
            initialize=AsyncMock(return_value=_init_response()),
            new_session=AsyncMock(return_value=_session_response("fresh")),
            close=AsyncMock(),
            _conn=real._conn,
        )

    monkeypatch.setattr(
        "acpterm.acp_agent.spawn_stdio_transport",
        lambda *_a, **_k: _FakeTransport(),
    )
    monkeypatch.setattr("acpterm.acp_agent.ClientSideConnection", fake_connection)
    monkeypatch.setattr(
        "acpterm.acp_agent.resolve_agent_spawn",
        lambda _name: (["fake-agent"], {"FAKE": "1"}),
    )
    monkeypatch.setattr("acpterm.agent_cache.store", lambda *_a, **_k: None)
    monkeypatch.setattr("acpterm.config.Config.load", lambda: _NoConfig())
    out, _err = _capture_agent_consoles(monkeypatch)
    agent = ACPAgent(
        project_root=tmp_path,
        silent=False,
        output_format="json",
        suppress_reads=True,
        stream_observer=sibling_observer,
    )
    try:
        await agent.start(load_existing=False)
        transport.incoming.put_nowait(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "fs/read_text_file",
                "params": {"sessionId": "sess-1", "path": "notes.txt"},
            }
        )
        await asyncio.wait_for(response_seen.wait(), timeout=2.0)
    finally:
        await agent.stop()
        for real in live_connections:
            await real.close()

    assert transport.sent == [
        {"jsonrpc": "2.0", "id": 3, "result": {"content": content}}
    ]
    messages = _parse_ndjson(out)
    assert messages[1] == {
        "jsonrpc": "2.0",
        "id": 3,
        "result": {"content": "[read output suppressed: 2 lines, 10 B]"},
    }
    assert "alpha" not in out.getvalue()


def test_json_stream_observer_default_emits_read_messages_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    request = {
        "jsonrpc": "2.0",
        "id": 11,
        "method": "fs/read_text_file",
        "params": {"sessionId": "sess-1", "path": "notes.txt"},
    }
    response = {
        "jsonrpc": "2.0",
        "id": 11,
        "result": {"content": "secret\nbody"},
    }
    tool_update = _session_update_message(
        {
            "sessionUpdate": "tool_call_update",
            "toolCallId": "tc-11",
            "kind": "read",
            "title": "Read notes.txt",
            "content": [
                {
                    "type": "content",
                    "content": {"type": "text", "text": "secret body"},
                }
            ],
            "rawOutput": "secret raw",
        }
    )

    _json_stream_observer(
        StreamEvent(direction=StreamDirection.INCOMING, message=request)
    )
    _json_stream_observer(
        StreamEvent(direction=StreamDirection.OUTGOING, message=response)
    )
    _json_stream_observer(
        StreamEvent(direction=StreamDirection.INCOMING, message=tool_update)
    )

    assert _parse_ndjson(out) == [request, response, tool_update]
    assert "secret" in out.getvalue()
    assert "[read output suppressed:" not in out.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize("suppress_reads", [False, True], ids=["default", "enabled"])
async def test_json_mode_selects_observer_by_suppress_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suppress_reads: bool
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    _capture_agent_consoles(monkeypatch)
    agent = ACPAgent(
        project_root=tmp_path,
        silent=False,
        output_format="json",
        suppress_reads=suppress_reads,
    )
    try:
        await agent.start(load_existing=False)
        assert conn._conn.add_observer.call_count == 1
        observer = conn._conn.add_observer.call_args.args[0]
    finally:
        await agent.stop()

    if suppress_reads:
        assert isinstance(observer, _SuppressingJsonStreamObserver)
    else:
        assert observer is _json_stream_observer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("suppress_reads", "expected"),
    [(True, True), (False, False)],
    ids=["enabled", "disabled"],
)
async def test_acp_agent_suppress_reads_forwards_to_reset_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suppress_reads: bool,
    expected: bool,
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    calls: list[dict[str, Any]] = []

    def capture_reset_state(*_args: Any, **kwargs: Any) -> None:
        calls.append(kwargs)

    monkeypatch.setattr("acpterm.acp_agent.reset_state", capture_reset_state)
    agent = ACPAgent(project_root=tmp_path, silent=False, suppress_reads=suppress_reads)
    try:
        await agent.start(load_existing=False)
    finally:
        await agent.stop()

    assert calls
    assert calls[0]["suppress_reads"] is expected


def test_acp_agent_suppress_reads_defaults_to_false(tmp_path: Path) -> None:
    agent = ACPAgent(project_root=tmp_path)

    assert agent._suppress_reads is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output_format", "silent"),
    [("text", False), ("quiet", False), ("json", True)],
    ids=["text", "quiet", "silent-json"],
)
async def test_json_stream_observer_only_registered_for_non_silent_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    output_format: Any,
    silent: bool,
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    agent = ACPAgent(
        project_root=tmp_path,
        silent=silent,
        output_format=output_format,
    )
    try:
        await agent.start(load_existing=False)
    finally:
        await agent.stop()

    conn._conn.add_observer.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("json_strict", [False, True], ids=["json", "json-strict"])
async def test_json_verbose_stream_logs_go_to_stderr_or_are_suppressed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    json_strict: bool,
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    out, err = _capture_agent_consoles(monkeypatch)
    agent = ACPAgent(
        project_root=tmp_path,
        silent=False,
        verbose=True,
        output_format="json",
        json_strict=json_strict,
    )
    try:
        await agent.start(load_existing=False)
        callbacks = [call.args[0] for call in conn._conn.add_observer.call_args_list]
        assert len(callbacks) == (1 if json_strict else 2)
        event = StreamEvent(
            direction=StreamDirection.OUTGOING,
            message={"jsonrpc": "2.0", "method": "initialize", "id": 0},
        )
        for callback in callbacks:
            callback(event)
    finally:
        await agent.stop()

    assert out.getvalue() == '{"jsonrpc":"2.0","method":"initialize","id":0}\n'
    if json_strict:
        assert err.getvalue() == ""
    else:
        assert "initialize" in err.getvalue()


@pytest.mark.asyncio
async def test_stream_observer_receives_events_when_verbose_false_and_silent_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    seen: list[StreamEvent] = []
    event = StreamEvent(
        direction=StreamDirection.INCOMING,
        message={"jsonrpc": "2.0", "method": "session/update", "params": {}},
    )
    agent = ACPAgent(
        project_root=tmp_path,
        verbose=False,
        silent=True,
        stream_observer=seen.append,
    )
    try:
        await agent.start(load_existing=False)
        conn._conn.add_observer.assert_called_once_with(seen.append)
        conn._conn.add_observer.call_args.args[0](event)
    finally:
        await agent.stop()

    assert seen == [event]


@pytest.mark.asyncio
@pytest.mark.parametrize("json_strict", [False, True], ids=["json", "json-strict"])
async def test_stream_observer_coexists_with_verbose_and_json_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    json_strict: bool,
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    out, err = _capture_agent_consoles(monkeypatch)
    seen: list[StreamEvent] = []
    event = StreamEvent(
        direction=StreamDirection.OUTGOING,
        message={"jsonrpc": "2.0", "method": "initialize", "id": 0},
    )
    agent = ACPAgent(
        project_root=tmp_path,
        verbose=True,
        output_format="json",
        json_strict=json_strict,
        stream_observer=seen.append,
    )
    try:
        await agent.start(load_existing=False)
        callbacks = [call.args[0] for call in conn._conn.add_observer.call_args_list]
        assert seen.append in callbacks
        assert len(callbacks) == (2 if json_strict else 3)
        for callback in callbacks:
            callback(event)
    finally:
        await agent.stop()

    assert seen == [event]
    assert out.getvalue() == '{"jsonrpc":"2.0","method":"initialize","id":0}\n'
    if json_strict:
        assert err.getvalue() == ""
    else:
        assert "initialize" in err.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected_count"),
    [
        pytest.param({}, 0, id="default"),
        pytest.param({"silent": True}, 0, id="silent"),
        pytest.param({"output_format": "json"}, 1, id="json"),
        pytest.param({"verbose": True}, 1, id="verbose"),
        pytest.param({"verbose": True, "output_format": "json"}, 2, id="json-verbose"),
    ],
)
async def test_stream_observer_none_leaves_observer_registration_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
    expected_count: int,
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    _capture_agent_consoles(monkeypatch)
    agent = ACPAgent(project_root=tmp_path, stream_observer=None, **kwargs)
    try:
        await agent.start(load_existing=False)
        assert conn._conn.add_observer.call_count == expected_count
    finally:
        await agent.stop()


@pytest.mark.parametrize(
    ("params", "expected_body"),
    [
        pytest.param(None, "None", id="none"),
        pytest.param(["chunk"], '[\n  "chunk"\n]', id="list"),
        pytest.param("raw", "'raw'", id="str"),
        pytest.param(42, "42", id="int"),
    ],
)
def test_verbose_stream_observer_handles_non_dict_params(
    monkeypatch: pytest.MonkeyPatch, params: object, expected_body: str
) -> None:
    stream = _capture_agent_console(monkeypatch)

    _verbose_stream_observer(
        StreamEvent(
            direction=StreamDirection.INCOMING,
            message={
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": params,
            },
        )
    )

    text = stream.getvalue()
    assert "session/update" in text
    assert expected_body in text


@pytest.mark.parametrize(
    ("message", "expected_body"),
    [
        pytest.param(
            {"id": 1, "result": {}, "params": {"sentinel": "params"}},
            "{}",
            id="empty_result",
        ),
        pytest.param(
            {"id": 1, "result": 0, "params": {"sentinel": "params"}},
            "0",
            id="zero_result",
        ),
        pytest.param(
            {"id": 1, "result": False, "params": {"sentinel": "params"}},
            "False",
            id="false_result",
        ),
        pytest.param(
            {"id": 1, "result": None, "params": {"sentinel": "params"}},
            "None",
            id="none_result",
        ),
        pytest.param(
            {"id": 1, "result": [], "params": {"sentinel": "params"}},
            "[]",
            id="empty_list_result",
        ),
        pytest.param(
            {"id": 1, "error": {}, "params": {"sentinel": "params"}},
            "{}",
            id="empty_error",
        ),
    ],
)
def test_verbose_stream_observer_preserves_falsy_result_and_error(
    monkeypatch: pytest.MonkeyPatch,
    message: dict[str, Any],
    expected_body: str,
) -> None:
    stream = _capture_agent_console(monkeypatch)

    _verbose_stream_observer(
        StreamEvent(
            direction=StreamDirection.INCOMING,
            message={"jsonrpc": "2.0", **message},
        )
    )

    text = stream.getvalue()
    assert expected_body in text
    assert "sentinel" not in text


def _prepare_auto_apply_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[ACPAgent, _FakeConnection, _FakeTransport, StringIO]:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    monkeypatch.setattr(
        "acpterm.agent_cache.get_config_options",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "acpterm.agent_cache.get_modes",
        lambda *_args, **_kwargs: None,
    )
    transport = _FakeTransport()
    monkeypatch.setattr(
        "acpterm.acp_agent.spawn_stdio_transport", lambda *_a, **_k: transport
    )
    stream = _capture_agent_console(monkeypatch)
    agent = ACPAgent(project_root=tmp_path, silent=False)
    return agent, conn, transport, stream


def _fail_auto_apply(conn: _FakeConnection, kind: str, error: BaseException) -> None:
    if kind == "model":
        conn._conn.send_request.side_effect = error
    else:
        conn.set_session_mode.side_effect = error


def _auto_apply_kwargs(kind: str) -> dict[str, Any]:
    return (
        {"model_override": "gpt-5"} if kind == "model" else {"mode_override": "build"}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "expected_error"),
    [
        pytest.param("model", "Failed to set model 'gpt-5'", id="auto_set_model"),
        pytest.param("mode", "Failed to set mode 'build'", id="auto_set_mode"),
    ],
)
async def test_start_auto_apply_request_error_explicit_override_fails_and_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    expected_error: str,
) -> None:
    agent, conn, transport, stream = _prepare_auto_apply_start(monkeypatch, tmp_path)
    _fail_auto_apply(conn, kind, RequestError(-32000, "auth required"))

    with pytest.raises(RuntimeError) as info:
        await agent.start(load_existing=False, **_auto_apply_kwargs(kind))

    assert expected_error in str(info.value)
    assert "auth required" in str(info.value)
    assert "Failed to auto-set" not in stream.getvalue()
    conn.close.assert_awaited_once_with()
    assert transport.exit_count == 1
    assert agent.session_id is None
    assert agent._conn is None
    assert agent._transport_ctx is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "defaults", "expected_warning"),
    [
        pytest.param(
            "model",
            {"model": "gpt-5"},
            "Failed to auto-set model 'gpt-5'",
            id="auto_set_model",
        ),
        pytest.param(
            "mode",
            {"mode": "build"},
            "Failed to auto-set mode 'build'",
            id="auto_set_mode",
        ),
    ],
)
async def test_start_auto_apply_request_error_config_default_warns_and_keeps_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    defaults: dict[str, str],
    expected_warning: str,
) -> None:
    agent, conn, transport, stream = _prepare_auto_apply_start(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "acpterm.config.Config.load", lambda: _DefaultsConfig(**defaults)
    )
    _fail_auto_apply(conn, kind, RequestError(-32000, "auth required"))

    await agent.start(load_existing=False)

    assert expected_warning in stream.getvalue()
    assert agent.session_id == "fresh"
    conn.close.assert_not_awaited()
    assert transport.exit_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("model", id="auto_set_model"),
        pytest.param("mode", id="auto_set_mode"),
    ],
)
async def test_start_auto_apply_unexpected_error_propagates_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    agent, conn, transport, stream = _prepare_auto_apply_start(monkeypatch, tmp_path)
    _fail_auto_apply(conn, kind, AttributeError("boom"))

    with pytest.raises(AttributeError, match="boom"):
        await agent.start(load_existing=False, **_auto_apply_kwargs(kind))

    assert "Failed to auto-set" not in stream.getvalue()
    conn.close.assert_awaited_once_with()
    assert transport.exit_count == 1
    assert agent.session_id is None
    assert agent._conn is None
    assert agent._transport_ctx is None


def _model_config_options(models: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "id": "model",
            "name": "Model",
            "type": "select",
            "current_value": models[0],
            "options": [{"id": model, "name": model} for model in models],
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "expected_fragment"),
    [
        pytest.param(
            "gpt-5-min",
            "Did you mean 'gpt-5-mini'?",
            id="fuzzy_suggestion",
        ),
        pytest.param(
            "totally-unknown",
            "Available models: gpt-5-mini, claude-sonnet",
            id="available_models",
        ),
    ],
)
async def test_start_model_override_invalid_fails_and_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
    expected_fragment: str,
) -> None:
    agent, conn, transport, stream = _prepare_auto_apply_start(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "acpterm.agent_cache.get_config_options",
        lambda *_args, **_kwargs: _model_config_options(
            ["gpt-5-mini", "claude-sonnet"]
        ),
    )

    with pytest.raises(ValueError) as info:
        await agent.start(load_existing=False, model_override=requested)

    message = str(info.value)
    assert (
        f"Model '{requested}' is not recognized for agent '{agent.agent_binary}'"
        in message
    )
    assert expected_fragment in message
    assert "Warning" not in message
    conn.set_config_option.assert_not_awaited()
    conn._conn.send_request.assert_not_awaited()
    assert "Warning" not in stream.getvalue()
    conn.close.assert_awaited_once_with()
    assert transport.exit_count == 1
    assert agent.session_id is None


@pytest.mark.asyncio
async def test_start_model_override_invalid_fails_when_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    monkeypatch.setattr(
        "acpterm.agent_cache.get_config_options",
        lambda *_args, **_kwargs: _model_config_options(
            ["gpt-5-mini", "claude-sonnet"]
        ),
    )
    agent = ACPAgent(project_root=tmp_path, silent=True)

    with pytest.raises(ValueError, match="Did you mean 'gpt-5-mini'\\?"):
        await agent.start(load_existing=False, model_override="gpt-5-min")

    conn.set_config_option.assert_not_awaited()
    conn._conn.send_request.assert_not_awaited()
    assert agent.session_id is None


@pytest.mark.asyncio
async def test_start_default_model_invalid_warns_and_keeps_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, conn, transport, stream = _prepare_auto_apply_start(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "acpterm.agent_cache.get_config_options",
        lambda *_args, **_kwargs: _model_config_options(
            ["gpt-5-mini", "claude-sonnet"]
        ),
    )
    monkeypatch.setattr(
        "acpterm.config.Config.load", lambda: _DefaultsConfig(model="gpt-5-min")
    )

    await agent.start(load_existing=False)

    text = stream.getvalue()
    assert "Warning: Model 'gpt-5-min' is not recognized" in text
    assert "Did you mean 'gpt-5-mini'?" in text
    conn.set_config_option.assert_not_awaited()
    conn._conn.send_request.assert_not_awaited()
    assert agent.session_id == "fresh"
    conn.close.assert_not_awaited()
    assert transport.exit_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_override", ["", None])
async def test_start_empty_model_override_is_treated_as_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_override: str | None
) -> None:
    agent, conn, transport, _stream = _prepare_auto_apply_start(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "acpterm.agent_cache.get_config_options",
        lambda *_args, **_kwargs: _model_config_options(
            ["gpt-5-mini", "claude-sonnet"]
        ),
    )

    await agent.start(load_existing=False, model_override=empty_override)

    conn.set_config_option.assert_not_awaited()
    conn._conn.send_request.assert_not_awaited()
    assert agent.session_id == "fresh"
    conn.close.assert_not_awaited()
    assert transport.exit_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_override", ["", None])
async def test_start_empty_mode_override_is_treated_as_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_override: str | None
) -> None:
    agent, conn, transport, _stream = _prepare_auto_apply_start(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "acpterm.agent_cache.get_modes",
        lambda *_args, **_kwargs: {
            "available_modes": [
                {"id": "code", "name": "Code"},
                {"id": "plan", "name": "Plan"},
            ]
        },
    )

    await agent.start(load_existing=False, mode_override=empty_override)

    conn.set_session_mode.assert_not_awaited()
    assert agent.session_id == "fresh"
    conn.close.assert_not_awaited()
    assert transport.exit_count == 0


def test_import_does_not_modify_warning_filters() -> None:
    code = (
        "import warnings\n"
        "before = list(warnings.filters)\n"
        "import acpterm, acpterm.acp_agent, acpterm.cli\n"
        "after = list(warnings.filters)\n"
        "print(after == before)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True"


def test_cli_main_installs_pydantic_warning_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[Any, ...]] = []

    def fake_app() -> None:
        captured.extend(warnings.filters)

    monkeypatch.setattr(cli_module, "app", fake_app)

    with warnings.catch_warnings():
        cli_module.main()

    assert any(
        action == "ignore"
        and category is UserWarning
        and getattr(module, "pattern", module) == "pydantic"
        for action, _message, category, module, _lineno in captured
    )


def test_supports_resume_reads_session_capabilities() -> None:
    assert _supports_resume(_init_response()) is False
    assert (
        _supports_resume(_init_response(resume=acp_schema.SessionResumeCapabilities()))
        is True
    )
    assert (
        _supports_resume(
            acp_schema.InitializeResponse(
                protocol_version=1,
                agent_capabilities=acp_schema.AgentCapabilities(
                    session_capabilities=acp_schema.SessionCapabilities(
                        resume=acp_schema.SessionResumeCapabilities()
                    )
                ),
            )
        )
        is True
    )
    assert _supports_resume(None) is False


def test_supports_load_session_reads_agent_capabilities() -> None:
    assert _supports_load_session(_init_response()) is False
    assert _supports_load_session(_init_response(load_session=True)) is True
    assert _supports_load_session(_init_response(load_session=False)) is False
    assert _supports_load_session(None) is False


def test_supports_fork_reads_session_capabilities() -> None:
    assert _supports_fork(None) is False
    assert _supports_fork(_init_response()) is False
    assert (
        _supports_fork(_init_response(fork=acp_schema.SessionForkCapabilities()))
        is True
    )
    assert (
        _supports_fork(
            acp_schema.InitializeResponse(protocol_version=1, agent_capabilities=None)
        )
        is False
    )
    assert (
        _supports_fork(
            acp_schema.InitializeResponse(
                protocol_version=1,
                agent_capabilities=acp_schema.AgentCapabilities(
                    session_capabilities=None
                ),
            )
        )
        is False
    )


def test_supports_delete_session_reads_session_capabilities() -> None:
    assert _supports_delete_session(None) is False
    assert _supports_delete_session(_init_response()) is False
    assert (
        _supports_delete_session(
            _init_response(delete=acp_schema.SessionDeleteCapabilities())
        )
        is True
    )
    assert (
        _supports_delete_session(
            acp_schema.InitializeResponse(protocol_version=1, agent_capabilities=None)
        )
        is False
    )
    assert (
        _supports_delete_session(
            acp_schema.InitializeResponse(
                protocol_version=1,
                agent_capabilities=acp_schema.AgentCapabilities(
                    session_capabilities=None
                ),
            )
        )
        is False
    )


@pytest.mark.asyncio
async def test_start_retains_delete_capability_and_stop_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        delete=acp_schema.SessionDeleteCapabilities()
    )
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    agent = ACPAgent(project_root=tmp_path, silent=True)

    await agent.start(load_existing=False)

    assert agent.supports_delete_session is True

    await agent.stop()

    assert agent.supports_delete_session is False


@pytest.mark.asyncio
async def test_start_retains_delete_capability_without_creating_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        delete=acp_schema.SessionDeleteCapabilities()
    )
    _install_start_harness(monkeypatch, conn)
    agent = ACPAgent(project_root=tmp_path, silent=True)

    await agent.start(target="existing", load_existing=True, create_if_missing=False)

    assert agent.session_id is None
    assert agent.supports_delete_session is True


@pytest.mark.asyncio
async def test_delete_session_deletes_active_session() -> None:
    agent, conn = _agent_with_conn()
    agent._supports_delete = True

    assert await agent.delete_session() is True

    conn.delete_session.assert_awaited_once_with(session_id="session-1")
    assert agent.session_id is None


@pytest.mark.asyncio
async def test_delete_session_explicit_id_keeps_active_session() -> None:
    agent, conn = _agent_with_conn()
    agent._supports_delete = True

    assert await agent.delete_session("other-session") is True

    conn.delete_session.assert_awaited_once_with(session_id="other-session")
    assert agent.session_id == "session-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id", [None, "", "   "], ids=["missing", "empty", "whitespace"]
)
async def test_delete_session_without_target_does_not_call_agent(
    session_id: str | None,
) -> None:
    agent, conn = _agent_with_conn()
    agent._supports_delete = True
    agent._session_id = session_id

    assert await agent.delete_session() is False

    conn.delete_session.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("conn_present", [True, False], ids=["connected", "detached"])
async def test_delete_session_requires_delete_capability(
    conn_present: bool,
) -> None:
    agent, conn = _agent_with_conn()
    agent._supports_delete = False
    if not conn_present:
        agent._conn = None

    assert await agent.delete_session() is False

    conn.delete_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_session_explicit_blank_id_does_not_delete_active_session() -> (
    None
):
    agent, conn = _agent_with_conn()
    agent._supports_delete = True

    assert await agent.delete_session("  ") is False

    conn.delete_session.assert_not_awaited()
    assert agent.session_id == "session-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [RequestError(-32601, "Method not found"), OSError("broken pipe")],
    ids=["request-error", "transport-error"],
)
async def test_delete_session_returns_false_on_error(error: Exception) -> None:
    agent, conn = _agent_with_conn()
    agent._supports_delete = True
    conn.delete_session.side_effect = error

    assert await agent.delete_session() is False

    assert agent.session_id == "session-1"


def test_supports_close_session_reads_session_capabilities() -> None:
    assert _supports_close_session(None) is False
    assert _supports_close_session(_init_response()) is False
    assert (
        _supports_close_session(
            _init_response(close=acp_schema.SessionCloseCapabilities())
        )
        is True
    )
    assert (
        _supports_close_session(
            acp_schema.InitializeResponse(protocol_version=1, agent_capabilities=None)
        )
        is False
    )
    assert (
        _supports_close_session(
            acp_schema.InitializeResponse(
                protocol_version=1,
                agent_capabilities=acp_schema.AgentCapabilities(
                    session_capabilities=None
                ),
            )
        )
        is False
    )
    assert (
        _supports_close_session(
            acp_schema.InitializeResponse(
                protocol_version=1,
                agent_capabilities=acp_schema.AgentCapabilities(
                    session_capabilities=acp_schema.SessionCapabilities(close=None)
                ),
            )
        )
        is False
    )


@pytest.mark.asyncio
async def test_start_retains_close_capability_and_stop_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        close=acp_schema.SessionCloseCapabilities()
    )
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    agent = ACPAgent(project_root=tmp_path, silent=True)

    await agent.start(load_existing=False)

    assert agent.supports_close_session is True

    await agent.stop()

    assert agent.supports_close_session is False


@pytest.mark.asyncio
async def test_start_retains_close_capability_without_creating_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        close=acp_schema.SessionCloseCapabilities()
    )
    _install_start_harness(monkeypatch, conn)
    agent = ACPAgent(project_root=tmp_path, silent=True)

    await agent.start(target="existing", load_existing=True, create_if_missing=False)

    assert agent.session_id is None
    assert agent.supports_close_session is True


def test_supports_list_sessions_reads_session_capabilities() -> None:
    assert _supports_list_sessions(None) is False
    assert _supports_list_sessions(_init_response()) is False
    assert (
        _supports_list_sessions(
            _init_response(list_capability=acp_schema.SessionListCapabilities())
        )
        is True
    )
    assert (
        _supports_list_sessions(
            acp_schema.InitializeResponse(protocol_version=1, agent_capabilities=None)
        )
        is False
    )
    assert (
        _supports_list_sessions(
            acp_schema.InitializeResponse(
                protocol_version=1,
                agent_capabilities=acp_schema.AgentCapabilities(
                    session_capabilities=None
                ),
            )
        )
        is False
    )
    assert (
        _supports_list_sessions(
            acp_schema.InitializeResponse(
                protocol_version=1,
                agent_capabilities=acp_schema.AgentCapabilities(
                    session_capabilities=acp_schema.SessionCapabilities(list=None)
                ),
            )
        )
        is False
    )


@pytest.mark.asyncio
async def test_start_retains_list_sessions_capability_and_stop_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        list_capability=acp_schema.SessionListCapabilities()
    )
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    agent = ACPAgent(project_root=tmp_path, silent=True)

    await agent.start(load_existing=False, create_if_missing=False)

    assert agent.session_id is None
    assert agent.supports_list_sessions is True

    await agent.stop()

    assert agent.supports_list_sessions is False


@pytest.mark.asyncio
async def test_list_sessions_returns_none_without_connection_or_capability(
    tmp_path: Path,
) -> None:
    disconnected = ACPAgent(project_root=tmp_path, silent=True)
    assert await disconnected.list_sessions() is None

    agent, conn = _agent_with_conn()
    assert await agent.list_sessions(cwd="/repo") is None
    conn.list_sessions.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_sessions_forwards_filters_and_returns_response(
    tmp_path: Path,
) -> None:
    agent, conn = _agent_with_conn()
    agent._supports_list_sessions = True
    response = acp_schema.ListSessionsResponse(
        sessions=[
            acp_schema.SessionInfo(
                session_id="sess-1",
                cwd="/repo",
                title="Fix bug",
                updated_at="2026-01-02T03:04:05Z",
            )
        ],
        next_cursor="cursor-2",
    )
    conn.list_sessions.return_value = response

    result = await agent.list_sessions(cwd="/repo", cursor="cursor-1")

    assert result is response
    conn.list_sessions.assert_awaited_once_with(cwd="/repo", cursor="cursor-1")


@pytest.mark.asyncio
async def test_list_sessions_returns_none_on_method_not_found() -> None:
    agent, conn = _agent_with_conn()
    agent._supports_list_sessions = True
    conn.list_sessions.side_effect = RequestError(-32601, "Method not found")

    assert await agent.list_sessions() is None


@pytest.mark.asyncio
async def test_list_sessions_propagates_other_request_errors() -> None:
    agent, conn = _agent_with_conn()
    agent._supports_list_sessions = True
    conn.list_sessions.side_effect = RequestError(-32602, "Invalid params")

    with pytest.raises(RequestError) as exc_info:
        await agent.list_sessions(cursor="bad-cursor")

    assert exc_info.value.code == -32602


@pytest.mark.asyncio
async def test_close_session_closes_active_session_when_supported() -> None:
    agent, conn = _agent_with_conn()
    agent._supports_close = True

    assert await agent.close_session() is True

    conn.close_session.assert_awaited_once_with(session_id="session-1")
    assert agent.session_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id", [None, "", "   "], ids=["missing", "empty", "whitespace"]
)
async def test_close_session_without_target_does_not_call_agent(
    session_id: str | None,
) -> None:
    agent, conn = _agent_with_conn()
    agent._supports_close = True
    agent._session_id = session_id

    assert await agent.close_session() is False

    conn.close_session.assert_not_awaited()
    assert agent.session_id == session_id


@pytest.mark.asyncio
@pytest.mark.parametrize("conn_present", [True, False], ids=["connected", "detached"])
async def test_close_session_requires_close_capability(conn_present: bool) -> None:
    agent, conn = _agent_with_conn()
    agent._supports_close = False
    if not conn_present:
        agent._conn = None

    assert await agent.close_session() is False

    conn.close_session.assert_not_awaited()
    assert agent.session_id == "session-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [RequestError(-32601, "Method not found"), OSError("broken pipe")],
    ids=["request-error", "transport-error"],
)
async def test_close_session_returns_false_on_error(error: Exception) -> None:
    agent, conn = _agent_with_conn()
    agent._supports_close = True
    conn.close_session.side_effect = error

    assert await agent.close_session() is False

    assert agent.session_id == "session-1"


def test_supports_session_title_reads_session_capabilities() -> None:
    assert _supports_session_title(None) is False
    assert _supports_session_title(_init_response()) is False
    assert (
        _supports_session_title(
            _init_response(title=acp_schema.SessionTitleCapabilities())
        )
        is True
    )
    assert (
        _supports_session_title(
            acp_schema.InitializeResponse(protocol_version=1, agent_capabilities=None)
        )
        is False
    )
    assert (
        _supports_session_title(
            acp_schema.InitializeResponse(
                protocol_version=1,
                agent_capabilities=acp_schema.AgentCapabilities(
                    session_capabilities=None
                ),
            )
        )
        is False
    )
    assert (
        _supports_session_title(
            acp_schema.InitializeResponse(
                protocol_version=1,
                agent_capabilities=acp_schema.AgentCapabilities(
                    session_capabilities=acp_schema.SessionCapabilities(title=None)
                ),
            )
        )
        is False
    )


@pytest.mark.asyncio
async def test_start_retains_session_title_capability_and_stop_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        title=acp_schema.SessionTitleCapabilities()
    )
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    agent = ACPAgent(project_root=tmp_path, silent=True)

    await agent.start(load_existing=False)

    assert agent.supports_session_title is True

    await agent.stop()

    assert agent.supports_session_title is False


@pytest.mark.asyncio
async def test_set_session_title_strips_and_sends_when_supported() -> None:
    agent, conn = _agent_with_conn()
    agent._supports_session_title = True

    assert await agent.set_session_title("  Release planning \n") is True

    conn.set_session_title.assert_awaited_once_with(
        session_id="session-1", title="Release planning"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "title", ["", "   ", "\n\t "], ids=["empty", "whitespace", "mixed-whitespace"]
)
async def test_set_session_title_refuses_blank_titles(title: str) -> None:
    agent, conn = _agent_with_conn()
    agent._supports_session_title = True

    assert await agent.set_session_title(title) is False

    conn.set_session_title.assert_not_awaited()


@pytest.mark.asyncio
async def test_set_session_title_returns_false_when_unsupported() -> None:
    agent, conn = _agent_with_conn()
    agent._supports_session_title = False

    assert await agent.set_session_title("Release planning") is False

    conn.set_session_title.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id", [None, "", "   "], ids=["missing", "empty", "whitespace"]
)
async def test_set_session_title_without_session_does_not_call_agent(
    session_id: str | None,
) -> None:
    agent, conn = _agent_with_conn()
    agent._supports_session_title = True
    agent._session_id = session_id

    assert await agent.set_session_title("Release planning") is False

    conn.set_session_title.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [RequestError(-32601, "Method not found"), OSError("broken pipe")],
    ids=["request-error", "transport-error"],
)
async def test_set_session_title_returns_false_on_error(error: Exception) -> None:
    agent, conn = _agent_with_conn()
    agent._supports_session_title = True
    conn.set_session_title.side_effect = error

    assert await agent.set_session_title("Release planning") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("title", [None, 0, b"title"], ids=["none", "int", "bytes"])
async def test_set_session_title_rejects_non_string_titles(title: Any) -> None:
    agent, conn = _agent_with_conn()
    agent._supports_session_title = True

    with pytest.raises(TypeError, match="title must be a string"):
        await agent.set_session_title(title)

    conn.set_session_title.assert_not_awaited()


def test_has_model_config_option_detects_model_entry() -> None:
    assert _has_model_config_option(None) is False
    assert (
        _has_model_config_option(acp_schema.NewSessionResponse(session_id="session"))
        is False
    )
    assert (
        _has_model_config_option(
            acp_schema.NewSessionResponse(
                session_id="session",
                config_options=[_select_option("mode")],
            )
        )
        is False
    )
    assert (
        _has_model_config_option(
            acp_schema.NewSessionResponse(
                session_id="session",
                config_options=[_select_option("mode"), _select_option("model")],
            )
        )
        is True
    )


def test_agent_cache_store_preserves_boolean_and_mode_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acpterm import agent_cache

    monkeypatch.setattr(agent_cache, "CACHE_FILE", tmp_path / "agent_cache.json")

    agent_cache.store(
        "fake-agent",
        config_options=[
            acp_schema.SessionConfigOptionBoolean(
                id="auto",
                name="Auto",
                type="boolean",
                current_value=False,
            ),
            acp_schema.SessionConfigOptionSelect(
                id="model",
                name="Model",
                current_value="gpt-5",
                options=[
                    acp_schema.SessionConfigSelectOption(value="gpt-5", name="GPT-5")
                ],
            ),
        ],
        modes=acp_schema.SessionModeState(
            current_mode_id="build",
            available_modes=[acp_schema.SessionMode(id="build", name="Build")],
        ),
        commands=[acp_schema.AvailableCommand(name="deploy", description="Deploy app")],
    )

    config_options = agent_cache.get_config_options("fake-agent")
    assert config_options is not None
    assert config_options[0]["current_value"] is False
    assert config_options[1]["current_value"] == "gpt-5"
    assert config_options[1]["options"] == [{"id": "gpt-5", "name": "GPT-5"}]

    modes = agent_cache.get_modes("fake-agent")
    assert modes is not None
    assert modes["current_mode_id"] == "build"
    assert modes["available_modes"] == [
        {"id": "build", "name": "Build", "description": None}
    ]

    commands = agent_cache.get_commands("fake-agent")
    assert commands == [{"name": "deploy", "description": "Deploy app"}]


def test_agent_cache_update_commands_initializes_entry_on_first_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acpterm import agent_cache

    monkeypatch.setattr(agent_cache, "CACHE_FILE", tmp_path / "agent_cache.json")

    agent_cache.update_commands(
        "fake-agent",
        [acp_schema.AvailableCommand(name="review", description="Review code")],
    )

    assert agent_cache.get_commands("fake-agent") == [
        {"name": "review", "description": "Review code"}
    ]
    assert agent_cache.is_fresh("fake-agent") is False

    # Subsequent store() without commands preserves the previously cached commands
    agent_cache.store("fake-agent", config_options=[], modes=None)
    assert agent_cache.get_commands("fake-agent") == [
        {"name": "review", "description": "Review code"}
    ]
    assert agent_cache.is_fresh("fake-agent") is True


@pytest.mark.asyncio
async def test_session_update_caches_available_commands_without_recorder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acpterm import agent_cache

    monkeypatch.setattr(agent_cache, "CACHE_FILE", tmp_path / "agent_cache.json")

    client = AgentClient(
        project_root=tmp_path,
        agent_binary="fake-agent",
        silent=True,
        recorder=None,
    )
    update = acp_schema.AvailableCommandsUpdate(
        session_update="available_commands_update",
        available_commands=[
            acp_schema.AvailableCommand(name="plan", description="Create a plan")
        ],
    )

    await client.session_update("sess-1", update)

    assert agent_cache.get_commands("fake-agent") == [
        {"name": "plan", "description": "Create a plan"}
    ]


@pytest.mark.asyncio
async def test_session_update_isolates_failing_observer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    received: list[object] = []

    def failing_observer(_event: object) -> None:
        raise RuntimeError("render failed")

    client = AgentClient(
        project_root=tmp_path,
        silent=True,
        observers=[failing_observer, received.append],
    )
    update = acp_schema.AvailableCommandsUpdate(
        session_update="available_commands_update",
        available_commands=[
            acp_schema.AvailableCommand(name="plan", description="Create a plan")
        ],
    )

    with caplog.at_level(logging.ERROR, logger="acpterm.acp_agent"):
        await client.session_update("sess-1", update)

    assert len(received) == 1
    event = received[0]
    assert isinstance(event, AvailableCommandsEvent)
    assert [command.name for command in event.commands] == ["plan"]
    errors = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert len(errors) == 1
    assert errors[0].exc_info is not None


def _tool_call_start(
    tool_call_id: str = "tc-1",
    *,
    title: str = "Run shell",
    kind: acp_schema.ToolKind | None = "execute",
    status: acp_schema.ToolCallStatus | None = "pending",
    name: str | None = "bash",
) -> acp_schema.ToolCallStart:
    return acp_schema.ToolCallStart(
        tool_call_id=tool_call_id,
        title=title,
        kind=kind,
        status=status,
        name=name,
    )


def _tool_call_hook_logging_to(path: Path) -> HookDefinition:
    return HookDefinition(
        name="log-tool-call", on="tool_call", run=f"printf 'hook\\n' >> {path}"
    )


@pytest.mark.asyncio
async def test_tool_call_hook_fires_once_after_observers(tmp_path: Path) -> None:
    """A start event runs observers first, then the hook exactly once."""
    log = tmp_path / "order.log"

    def observer(event: object) -> None:
        if isinstance(event, ToolCallStartEvent):
            with log.open("a") as handle:
                handle.write("observer\n")

    client = AgentClient(
        project_root=tmp_path,
        silent=True,
        observers=[observer],
        tool_call_hooks=[_tool_call_hook_logging_to(log)],
    )

    await client.session_update("sess-1", _tool_call_start())

    assert log.read_text() == "observer\nhook\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "update",
    [
        acp_schema.ToolCallProgress(
            tool_call_id="tc-1",
            title="Run shell",
            kind="execute",
            status="in_progress",
        ),
        acp_schema.AgentMessageChunk(
            content=acp_schema.TextContentBlock(text="hello"), message_id="m1"
        ),
        acp_schema.AgentThoughtChunk(
            content=acp_schema.TextContentBlock(text="thinking"), message_id="m2"
        ),
    ],
    ids=["progress", "message-chunk", "thought-chunk"],
)
async def test_tool_call_hook_ignores_non_start_updates(
    update: object, tmp_path: Path
) -> None:
    """Only ToolCallStartEvent triggers tool_call hooks."""
    log = tmp_path / "calls.log"
    client = AgentClient(
        project_root=tmp_path,
        silent=True,
        observers=[],
        tool_call_hooks=[_tool_call_hook_logging_to(log)],
    )

    await client.session_update("sess-1", cast(Any, update))

    assert not log.exists()


@pytest.mark.asyncio
async def test_tool_call_hook_exception_is_logged_and_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A broken hook dispatch never aborts the session update."""
    received: list[object] = []

    async def boom(*_args: object, **_kwargs: object) -> list[str]:
        raise RuntimeError("hook dispatch failed")

    monkeypatch.setattr("acpterm.hooks.run_hooks", boom)
    client = AgentClient(
        project_root=tmp_path,
        silent=True,
        observers=[received.append],
        tool_call_hooks=[HookDefinition(name="broken", on="tool_call", run="true")],
    )

    with caplog.at_level(logging.ERROR, logger="acpterm.acp_agent"):
        await client.session_update("sess-1", _tool_call_start())

    assert len(received) == 1
    errors = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert len(errors) == 1
    assert errors[0].exc_info is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("silent", [False, True], ids=["warning", "silent"])
async def test_tool_call_hook_ignores_chain_prompt_with_warning(
    silent: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chained prompts on tool_call hooks are ignored, warning only when visible."""
    stream = StringIO()
    console = Console(
        file=stream,
        width=200,
        force_terminal=False,
        color_system=None,
        highlight=False,
    )
    monkeypatch.setattr("acpterm.acp_agent._console", console)
    client = AgentClient(
        project_root=tmp_path,
        silent=silent,
        observers=[],
        tool_call_hooks=[
            HookDefinition(name="chain", on="tool_call", chain_prompt="follow up")
        ],
    )

    await client.session_update("sess-1", _tool_call_start())

    output = stream.getvalue()
    if silent:
        assert output == ""
    else:
        assert "Ignoring chain_prompt on tool_call hook" in output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("json_strict", "expect_warning"),
    [(False, True), (True, False)],
    ids=["json", "json-strict"],
)
async def test_tool_call_hook_warning_routes_to_stderr_or_is_suppressed_in_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    json_strict: bool,
    expect_warning: bool,
) -> None:
    out, err = _capture_agent_consoles(monkeypatch)
    client = AgentClient(
        project_root=tmp_path,
        silent=False,
        observers=[],
        output_format="json",
        json_strict=json_strict,
        tool_call_hooks=[
            HookDefinition(name="chain", on="tool_call", chain_prompt="follow up")
        ],
    )

    await client.session_update("sess-1", _tool_call_start())

    assert out.getvalue() == ""
    if expect_warning:
        assert "Ignoring chain_prompt on tool_call hook" in err.getvalue()
    else:
        assert err.getvalue() == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("output_format", ["quiet", "json"], ids=["quiet", "json"])
async def test_json_and_quiet_modes_suppress_agent_client_permission_chrome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    output_format: Any,
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    client = AgentClient(
        auto_approve=True,
        silent=False,
        output_format=output_format,
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="Edit file"),
        options=[_make_option("allow")],
    )

    assert resp.outcome.option_id == "allow"
    assert out.getvalue() == ""


@pytest.mark.asyncio
async def test_agent_json_mode_suppresses_set_model_fallback_chrome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, err = _capture_agent_consoles(monkeypatch)
    agent = ACPAgent(project_root=Path("."), silent=False, output_format="json")
    conn = _FakeConnection()
    agent._conn = cast(Any, conn)
    agent._session_id = "session-1"
    agent._model_uses_config_option = True
    conn.set_config_option.side_effect = RequestError.method_not_found(
        "session/set_config_option"
    )

    await agent.set_model("gpt-5")

    assert out.getvalue() == ""
    assert err.getvalue() == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("json_strict", [False, True], ids=["json", "json-strict"])
async def test_json_mode_warning_routes_to_stderr_or_is_suppressed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    json_strict: bool,
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    monkeypatch.setattr(
        "acpterm.agent_cache.get_config_options",
        lambda *_args, **_kwargs: _model_config_options(
            ["gpt-5-mini", "claude-sonnet"]
        ),
    )
    monkeypatch.setattr(
        "acpterm.config.Config.load", lambda: _DefaultsConfig(model="gpt-5-min")
    )
    out, err = _capture_agent_consoles(monkeypatch)
    agent = ACPAgent(
        project_root=tmp_path,
        silent=False,
        output_format="json",
        json_strict=json_strict,
    )
    try:
        await agent.start(load_existing=False)
    finally:
        await agent.stop()

    assert out.getvalue() == ""
    if json_strict:
        assert err.getvalue() == ""
    else:
        assert "Warning: Model 'gpt-5-min' is not recognized" in err.getvalue()


@pytest.mark.asyncio
async def test_start_forwards_tool_call_hooks_and_verbose_to_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ACPAgent passes tool_call hooks and the verbose flag to AgentClient."""
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    conn._conn = SimpleNamespace(send_request=AsyncMock(), add_observer=MagicMock())
    _install_start_harness(monkeypatch, conn)
    captured: dict[str, Any] = {}

    class _RecordingClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("acpterm.acp_agent.AgentClient", _RecordingClient)
    hook = HookDefinition(name="log", on="tool_call", run="true")
    agent = ACPAgent(
        project_root=tmp_path,
        silent=True,
        verbose=True,
        tool_call_hooks=[hook],
    )

    await agent.start(load_existing=False)

    assert captured["tool_call_hooks"] == [hook]
    assert captured["verbose"] is True


def test_is_method_not_found_matches_only_32601() -> None:
    assert _is_method_not_found(RequestError.method_not_found("x")) is True
    assert _is_method_not_found(RequestError(-32000, "auth required")) is False
    assert _is_method_not_found(RuntimeError("boom")) is False


@pytest.mark.asyncio
async def test_start_without_resume_or_load_support_uses_new_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    monkeypatch.setattr(
        "acpterm.acp_agent.get_saved_session", lambda *_args: "saved-session"
    )
    removed: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        "acpterm.session_store.remove", lambda *args: removed.append(args)
    )

    agent = ACPAgent(project_root=tmp_path, silent=True)
    await agent.start()

    conn.resume_session.assert_not_awaited()
    conn.load_session.assert_not_awaited()
    conn.new_session.assert_awaited_once()
    assert agent.session_id == "fresh"
    assert removed == [("opencode", str(tmp_path.absolute()), "default")]


@pytest.mark.asyncio
async def test_start_loads_session_when_only_load_is_advertised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(load_session=True)
    conn.load_session.return_value = _session_response("saved-session")
    _install_start_harness(monkeypatch, conn)

    agent = ACPAgent(project_root=tmp_path, silent=True)
    await agent.start(target="saved-session")

    conn.load_session.assert_awaited_once()
    conn.resume_session.assert_not_awaited()
    conn.new_session.assert_not_awaited()
    assert agent.session_id == "saved-session"


@pytest.mark.asyncio
async def test_start_resumes_session_when_resume_is_advertised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        resume=acp_schema.SessionResumeCapabilities(), load_session=True
    )
    conn.resume_session.return_value = _session_response("saved-session")
    _install_start_harness(monkeypatch, conn)

    agent = ACPAgent(project_root=tmp_path, silent=True)
    await agent.start(target="saved-session")

    conn.resume_session.assert_awaited_once()
    conn.load_session.assert_not_awaited()
    conn.new_session.assert_not_awaited()
    assert agent.session_id == "saved-session"


@pytest.mark.asyncio
async def test_start_falls_back_to_new_session_when_resume_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        resume=acp_schema.SessionResumeCapabilities()
    )
    conn.resume_session.side_effect = RequestError.method_not_found("session/resume")
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    removed: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        "acpterm.session_store.remove", lambda *args: removed.append(args)
    )

    agent = ACPAgent(project_root=tmp_path, silent=True)
    with caplog.at_level(logging.WARNING, logger="acpterm.acp_agent"):
        await agent.start(target="saved-session")

    conn.new_session.assert_awaited_once()
    assert agent.session_id == "fresh"
    assert removed == [("opencode", str(tmp_path.absolute()), "default")]
    warnings = [
        record for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "saved-session" in warnings[0].getMessage()


@pytest.mark.asyncio
async def test_start_keeps_session_store_when_fallback_new_session_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        resume=acp_schema.SessionResumeCapabilities()
    )
    conn.resume_session.side_effect = RequestError.method_not_found("session/resume")
    conn.new_session.side_effect = RuntimeError("new session failed")
    _install_start_harness(monkeypatch, conn)
    transport = _FakeTransport()
    monkeypatch.setattr(
        "acpterm.acp_agent.spawn_stdio_transport", lambda *_a, **_k: transport
    )
    removed: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        "acpterm.session_store.remove", lambda *args: removed.append(args)
    )

    agent = ACPAgent(project_root=tmp_path, silent=True)

    with pytest.raises(RuntimeError, match="new session failed"):
        await agent.start(target="saved-session")

    conn.new_session.assert_awaited_once()
    assert removed == []
    assert transport.exit_count == 1
    assert agent._conn is None


@pytest.mark.asyncio
async def test_start_propagates_non_request_error_from_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        resume=acp_schema.SessionResumeCapabilities()
    )
    conn.resume_session.side_effect = RuntimeError("transport broke")
    _install_start_harness(monkeypatch, conn)
    transport = _FakeTransport()
    monkeypatch.setattr(
        "acpterm.acp_agent.spawn_stdio_transport", lambda *_a, **_k: transport
    )
    removed: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        "acpterm.session_store.remove", lambda *args: removed.append(args)
    )

    agent = ACPAgent(project_root=tmp_path, silent=True)

    with pytest.raises(RuntimeError, match="transport broke"):
        await agent.start(target="saved-session")

    conn.new_session.assert_not_awaited()
    assert removed == []
    assert transport.exit_count == 1
    assert agent._conn is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "capabilities",
    [
        {"resume": acp_schema.SessionResumeCapabilities()},
        {"load_session": True},
    ],
    ids=["resume", "load"],
)
async def test_start_create_if_missing_false_leaves_dead_session_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capabilities: dict[str, Any],
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(**capabilities)
    restore_method = "resume_session" if "resume" in capabilities else "load_session"
    getattr(conn, restore_method).side_effect = RequestError(
        -32602, "session not found"
    )
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    removed: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        "acpterm.session_store.remove", lambda *args: removed.append(args)
    )

    agent = ACPAgent(project_root=tmp_path, silent=True)
    with caplog.at_level(logging.DEBUG, logger="acpterm.acp_agent"):
        await agent.start(
            target="dead-session", load_existing=True, create_if_missing=False
        )

    assert agent.session_id is None
    conn.new_session.assert_not_awaited()
    assert removed == []
    assert _agent_warnings(caplog) == []


@pytest.mark.asyncio
async def test_start_create_if_missing_false_without_restore_support(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    removed: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        "acpterm.session_store.remove", lambda *args: removed.append(args)
    )

    agent = ACPAgent(project_root=tmp_path, silent=True)
    with caplog.at_level(logging.DEBUG, logger="acpterm.acp_agent"):
        await agent.start(
            target="saved-session", load_existing=True, create_if_missing=False
        )

    assert agent.session_id is None
    conn.resume_session.assert_not_awaited()
    conn.load_session.assert_not_awaited()
    conn.new_session.assert_not_awaited()
    assert removed == []
    assert _agent_warnings(caplog) == []


@pytest.mark.asyncio
async def test_start_create_if_missing_false_without_target_skips_new_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    _install_start_harness(monkeypatch, conn)
    monkeypatch.setattr("acpterm.acp_agent.get_saved_session", lambda *_args: None)

    agent = ACPAgent(project_root=tmp_path, silent=True)
    await agent.start(load_existing=True, create_if_missing=False)

    assert agent.session_id is None
    conn.resume_session.assert_not_awaited()
    conn.load_session.assert_not_awaited()
    conn.new_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_start_create_if_missing_false_propagates_transport_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        resume=acp_schema.SessionResumeCapabilities()
    )
    conn.resume_session.side_effect = RuntimeError("transport broke")
    _install_start_harness(monkeypatch, conn)
    transport = _FakeTransport()
    monkeypatch.setattr(
        "acpterm.acp_agent.spawn_stdio_transport", lambda *_a, **_k: transport
    )

    agent = ACPAgent(project_root=tmp_path, silent=True)

    with pytest.raises(RuntimeError, match="transport broke"):
        await agent.start(
            target="saved-session", load_existing=True, create_if_missing=False
        )

    conn.new_session.assert_not_awaited()
    assert transport.exit_count == 1
    assert agent._conn is None
    assert agent.session_id is None


def _agent_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.levelno >= logging.WARNING and record.name == "acpterm.acp_agent"
    ]


def _fork_response(
    session_id: str = "forked-session",
    *,
    modes: acp_schema.SessionModeState | None = None,
    config_options: list[Any] | None = None,
) -> acp_schema.ForkSessionResponse:
    return acp_schema.ForkSessionResponse(
        session_id=session_id, modes=modes, config_options=config_options or []
    )


@pytest.mark.asyncio
async def test_start_fork_session_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        fork=acp_schema.SessionForkCapabilities()
    )
    modes = acp_schema.SessionModeState(
        current_mode_id="build",
        available_modes=[acp_schema.SessionMode(id="build", name="Build")],
    )
    config_options = [_select_option("model", current_value="gpt-4")]
    response = _fork_response(modes=modes, config_options=config_options)
    conn.fork_session.return_value = response
    _install_start_harness(monkeypatch, conn)
    displayed: list[acp_schema.ForkSessionResponse] = []
    monkeypatch.setattr(
        "acpterm.acp_agent.display_initial_session_info", displayed.append
    )
    stored: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "acpterm.agent_cache.store", lambda *_a, **kwargs: stored.append(kwargs)
    )
    monkeypatch.setattr("acpterm.agent_cache.get_config_options", lambda _binary: [])
    monkeypatch.setattr(
        "acpterm.acp_agent.get_saved_session",
        lambda *_args: pytest.fail("saved-session lookup must be skipped"),
    )

    agent = ACPAgent(project_root=tmp_path)
    await agent.start(fork_from="src-1", model_override="gpt-5")

    conn.fork_session.assert_awaited_once_with(
        session_id="src-1", cwd=str(tmp_path.absolute())
    )
    conn.new_session.assert_not_awaited()
    conn.resume_session.assert_not_awaited()
    conn.load_session.assert_not_awaited()
    assert agent.session_id == "forked-session"
    assert displayed == [response]
    assert stored == [{"config_options": config_options, "modes": modes}]
    conn.set_config_option.assert_awaited_once_with(
        config_id="model", session_id="forked-session", value="gpt-5"
    )


@pytest.mark.asyncio
async def test_start_fork_unsupported_agent_raises_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    _install_start_harness(monkeypatch, conn)
    transport = _FakeTransport()
    monkeypatch.setattr(
        "acpterm.acp_agent.spawn_stdio_transport", lambda *_a, **_k: transport
    )

    agent = ACPAgent(project_root=tmp_path, silent=True)
    with pytest.raises(RuntimeError, match="session/fork"):
        await agent.start(fork_from="src-1")

    conn.fork_session.assert_not_awaited()
    conn.new_session.assert_not_awaited()
    assert transport.exited is True
    assert transport.exit_count == 1


@pytest.mark.asyncio
async def test_start_fork_stale_or_error_fails_fast_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        fork=acp_schema.SessionForkCapabilities()
    )
    error = RequestError(-32002, "Session not found")
    conn.fork_session.side_effect = error
    _install_start_harness(monkeypatch, conn)
    transport = _FakeTransport()
    monkeypatch.setattr(
        "acpterm.acp_agent.spawn_stdio_transport", lambda *_a, **_k: transport
    )
    removed: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        "acpterm.session_store.remove", lambda *args: removed.append(args)
    )

    agent = ACPAgent(project_root=tmp_path, silent=True)
    with pytest.raises(RuntimeError, match="stale-id") as exc_info:
        await agent.start(fork_from="stale-id")

    assert exc_info.value.__cause__ is error
    conn.new_session.assert_not_awaited()
    assert removed == []
    assert transport.exited is True
    assert transport.exit_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [{"target": "s1", "fork_from": "s2"}, {"fork_from": "   "}],
    ids=["target_and_fork", "blank_fork"],
)
async def test_start_fork_invalid_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
) -> None:
    spawn = MagicMock()
    monkeypatch.setattr("acpterm.acp_agent.spawn_stdio_transport", spawn)

    agent = ACPAgent(project_root=tmp_path, silent=True)
    with pytest.raises(ValueError):
        await agent.start(**kwargs)

    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_set_model_uses_config_option_when_advertised() -> None:
    agent, conn = _agent_with_conn()
    agent._model_uses_config_option = True

    await agent.set_model("gpt-5")

    conn.set_config_option.assert_awaited_once_with(
        config_id="model", session_id="session-1", value="gpt-5"
    )
    conn._conn.send_request.assert_not_awaited()


@pytest.mark.asyncio
async def test_set_model_uses_set_model_when_config_option_absent() -> None:
    agent, conn = _agent_with_conn()
    agent._model_uses_config_option = False

    await agent.set_model("gpt-5")

    conn._conn.send_request.assert_awaited_once_with(
        "session/set_model",
        {"sessionId": "session-1", "modelId": "gpt-5"},
    )
    conn.set_config_option.assert_not_awaited()


@pytest.mark.asyncio
async def test_set_model_falls_back_when_config_option_is_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent, conn = _agent_with_conn()
    agent._model_uses_config_option = True
    conn.set_config_option.side_effect = RequestError.method_not_found(
        "session/set_config_option"
    )

    await agent.set_model("gpt-5")

    conn._conn.send_request.assert_awaited_once_with(
        "session/set_model",
        {"sessionId": "session-1", "modelId": "gpt-5"},
    )
    assert "session/set_config_option" in caplog.text


@pytest.mark.asyncio
async def test_set_model_falls_back_to_config_option_when_set_model_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent, conn = _agent_with_conn()
    agent._model_uses_config_option = False
    conn._conn.send_request.side_effect = RequestError.method_not_found(
        "session/set_model"
    )

    await agent.set_model("gpt-5")

    conn.set_config_option.assert_awaited_once_with(
        config_id="model", session_id="session-1", value="gpt-5"
    )
    assert "session/set_model" in caplog.text


@pytest.mark.asyncio
async def test_set_model_reraises_when_both_paths_fail() -> None:
    agent, conn = _agent_with_conn()
    agent._model_uses_config_option = True
    conn.set_config_option.side_effect = RequestError.method_not_found(
        "session/set_config_option"
    )
    conn._conn.send_request.side_effect = RequestError.method_not_found(
        "session/set_model"
    )

    with pytest.raises(RequestError):
        await agent.set_model("gpt-5")


@pytest.mark.asyncio
async def test_set_model_does_not_fall_back_on_unrelated_errors() -> None:
    agent, conn = _agent_with_conn()
    agent._model_uses_config_option = True
    conn.set_config_option.side_effect = RequestError(-32000, "auth required")

    with pytest.raises(RequestError):
        await agent.set_model("gpt-5")

    conn._conn.send_request.assert_not_awaited()


@pytest.mark.asyncio
async def test_set_model_with_unknown_capability_trials_config_option() -> None:
    agent, conn = _agent_with_conn()
    agent._model_uses_config_option = None
    conn.set_config_option.side_effect = RequestError.method_not_found(
        "session/set_config_option"
    )

    await agent.set_model("gpt-5")

    conn._conn.send_request.assert_awaited_once_with(
        "session/set_model",
        {"sessionId": "session-1", "modelId": "gpt-5"},
    )


def _prompt_response(
    *, usage: acp_schema.Usage | None = None
) -> acp_schema.PromptResponse:
    return acp_schema.PromptResponse(stop_reason="end_turn", usage=usage)


def _usage_tokens() -> acp_schema.Usage:
    return acp_schema.Usage(
        total_tokens=150,
        input_tokens=100,
        output_tokens=40,
        thought_tokens=10,
    )


@pytest.mark.asyncio
async def test_send_prompt_records_usage() -> None:
    agent, conn = _agent_with_conn()
    recorder = TranscriptRecorder("prompt")
    agent._transcript_recorder = recorder
    conn.prompt = AsyncMock(return_value=_prompt_response(usage=_usage_tokens()))

    await agent.send_prompt("prompt")

    assert recorder.usage == {
        "total_tokens": 150,
        "input_tokens": 100,
        "output_tokens": 40,
        "thought_tokens": 10,
    }


@pytest.mark.asyncio
async def test_send_prompt_preserves_existing_cost_and_usage_update() -> None:
    agent, conn = _agent_with_conn()
    recorder = TranscriptRecorder("prompt")
    cost = acp_schema.Cost(amount=0.42, currency="USD")
    recorder.set_usage({"used": 100, "size": 1000, "cost": cost})
    agent._transcript_recorder = recorder
    conn.prompt = AsyncMock(return_value=_prompt_response(usage=_usage_tokens()))

    await agent.send_prompt("prompt")

    assert recorder.usage is not None
    assert recorder.usage["used"] == 100
    assert recorder.usage["size"] == 1000
    assert recorder.usage["cost"] is cost
    assert recorder.usage["total_tokens"] == 150
    assert recorder.usage["input_tokens"] == 100
    assert recorder.usage["output_tokens"] == 40


@pytest.mark.asyncio
async def test_send_prompt_leaves_usage_none_when_resp_usage_is_none() -> None:
    agent, conn = _agent_with_conn()
    recorder = TranscriptRecorder("prompt")
    cost = acp_schema.Cost(amount=0.42, currency="USD")
    recorder.set_usage({"used": 100, "size": 1000, "cost": cost})
    agent._transcript_recorder = recorder
    conn.prompt = AsyncMock(return_value=_prompt_response(usage=None))

    await agent.send_prompt("prompt")

    assert recorder.usage == {"used": 100, "size": 1000, "cost": cost}


@pytest.mark.asyncio
async def test_send_prompt_without_recorder_handles_resp_usage() -> None:
    agent, conn = _agent_with_conn()
    agent._transcript_recorder = None
    conn.prompt = AsyncMock(return_value=_prompt_response(usage=_usage_tokens()))

    stop_reason = await agent.send_prompt("prompt")

    assert stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_send_prompt_passes_usage_to_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, conn = _agent_with_conn()
    agent._transcript_recorder = None
    conn.prompt = AsyncMock(return_value=_prompt_response(usage=_usage_tokens()))
    format_stop_reason = MagicMock()
    monkeypatch.setattr("acpterm.acp_agent.format_stop_reason", format_stop_reason)

    await agent.send_prompt("prompt")

    format_stop_reason.assert_called_once_with(
        "end_turn",
        usage={
            "total_tokens": 150,
            "input_tokens": 100,
            "output_tokens": 40,
            "thought_tokens": 10,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["hello", ""])
async def test_send_prompt_builds_text_content_block(prompt: str) -> None:
    agent, conn = _agent_with_conn()
    conn.prompt = AsyncMock(return_value=_prompt_response())

    await agent.send_prompt(prompt)

    call = conn.prompt.await_args
    assert call is not None
    session_id, blocks = call.args
    assert session_id == "session-1"
    assert len(blocks) == 1
    assert isinstance(blocks[0], acp_schema.TextContentBlock)
    assert blocks[0].type == "text"
    assert blocks[0].text == prompt


@pytest.mark.asyncio
async def test_send_prompt_builds_resource_content_blocks(tmp_path: Path) -> None:
    agent, conn = _agent_with_conn()
    conn.prompt = AsyncMock(return_value=_prompt_response())
    existing = tmp_path / "notes.txt"
    existing.write_text("abc")
    missing = tmp_path / "missing.txt"

    await agent.send_prompt("summarize", resources=[existing, missing])

    call = conn.prompt.await_args
    assert call is not None
    _, blocks = call.args
    assert len(blocks) == 3
    assert isinstance(blocks[1], acp_schema.ResourceContentBlock)
    assert blocks[1].type == "resource_link"
    assert blocks[1].name == "notes.txt"
    assert blocks[1].uri == f"file://{existing.absolute()}"
    assert blocks[1].size == 3
    assert isinstance(blocks[2], acp_schema.ResourceContentBlock)
    assert blocks[2].name == "missing.txt"
    assert blocks[2].uri == f"file://{missing.absolute()}"
    assert blocks[2].size is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("conn", "session_id"),
    [(None, "session-1"), (cast(Any, _FakeConnection()), None)],
)
async def test_send_prompt_requires_started_agent(
    conn: _FakeConnection | None, session_id: str | None
) -> None:
    agent = ACPAgent(project_root=Path("."), silent=True)
    agent._conn = cast(Any, conn)
    agent._session_id = session_id

    with pytest.raises(RuntimeError, match="Agent not started"):
        await agent.send_prompt("hello")


@pytest.mark.asyncio
async def test_start_twice_redisplays_mode_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = acp_schema.NewSessionResponse(
        session_id="fresh",
        modes=acp_schema.SessionModeState(
            current_mode_id="build",
            available_modes=[acp_schema.SessionMode(id="build", name="Build")],
        ),
        config_options=[
            _select_option(
                "model",
                current_value="gpt-5",
                options=[
                    acp_schema.SessionConfigSelectOption(value="gpt-5", name="GPT-5")
                ],
            )
        ],
    )
    _install_start_harness(monkeypatch, conn)
    stream = StringIO()
    monkeypatch.setattr(
        output,
        "_console",
        Console(
            file=stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )

    agent = ACPAgent(project_root=tmp_path, silent=False)
    await agent.start(load_existing=False)
    await agent.start(load_existing=False)

    text = stream.getvalue()
    assert text.count("[mode] build") == 2
    assert text.count("[model] gpt-5") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events",
    [
        pytest.param(
            [ThoughtChunkEvent(message_id="m1", text="thinking")], id="thought"
        ),
        pytest.param(
            [MessageChunkEvent(message_id="m1", text="buffered")], id="message"
        ),
        pytest.param(
            [
                ThoughtChunkEvent(message_id="m1", text="thinking"),
                MessageChunkEvent(message_id="m2", text="buffered"),
            ],
            id="both",
        ),
    ],
)
@pytest.mark.parametrize(
    "error",
    [
        pytest.param(RuntimeError("boom"), id="runtime"),
        pytest.param(asyncio.CancelledError(), id="cancelled"),
    ],
)
async def test_send_prompt_cleans_up_stream_state_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    events: list[Any],
    error: BaseException,
) -> None:
    agent, conn = _agent_with_conn()
    stream = StringIO()
    monkeypatch.setattr(
        output,
        "_console",
        Console(
            file=stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    output.reset_state()

    async def fail_prompt(*_args: object, **_kwargs: object) -> None:
        for event in events:
            output.render_session_event(event)
        raise error

    conn.prompt = AsyncMock(side_effect=fail_prompt)

    with pytest.raises(type(error)):
        await agent.send_prompt("prompt")

    assert output._state.in_stream is False
    assert output._state._md_buffer == {}
    if any(isinstance(event, MessageChunkEvent) for event in events):
        assert "buffered" in stream.getvalue()


def test_transcript_recorder_to_markdown_with_token_usage() -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.set_stop_reason("end_turn")
    recorder.set_usage(
        {
            "total_tokens": 150,
            "input_tokens": 100,
            "output_tokens": 40,
            "thought_tokens": 10,
        }
    )

    markdown = recorder.to_markdown()

    assert "- **Token Usage**: 150 tokens" in markdown


@pytest.mark.parametrize(
    ("add_kwargs", "expected_entry", "expected_line"),
    [
        (
            {},
            {"title": "Run rm", "kind": "execute", "outcome": "denied"},
            "- ❌ **Run rm** (execute) — denied",
        ),
        (
            {"source": "read_only"},
            {
                "title": "Run rm",
                "kind": "execute",
                "outcome": "denied",
                "source": "read_only",
            },
            "- ❌ **Run rm** (execute) — denied (read_only)",
        ),
        (
            {"reason": "blocked destructive command"},
            {
                "title": "Run rm",
                "kind": "execute",
                "outcome": "denied",
                "reason": "blocked destructive command",
            },
            "- ❌ **Run rm** (execute) — denied: blocked destructive command",
        ),
        (
            {"source": "hook-rule", "reason": "blocked destructive command"},
            {
                "title": "Run rm",
                "kind": "execute",
                "outcome": "denied",
                "source": "hook-rule",
                "reason": "blocked destructive command",
            },
            "- ❌ **Run rm** (execute) — denied (hook-rule): blocked destructive command",
        ),
        (
            {"source": "", "reason": ""},
            {"title": "Run rm", "kind": "execute", "outcome": "denied"},
            "- ❌ **Run rm** (execute) — denied",
        ),
    ],
    ids=["no-metadata", "source-only", "reason-only", "source-and-reason", "blank"],
)
def test_transcript_recorder_persists_and_renders_permission_metadata(
    add_kwargs: dict[str, str],
    expected_entry: dict[str, str],
    expected_line: str,
) -> None:
    recorder = TranscriptRecorder("prompt")

    recorder.add_permission("Run rm", "execute", "denied", **add_kwargs)

    assert recorder.permissions == [expected_entry]
    markdown = recorder.to_markdown()
    assert "## Permissions" in markdown
    assert expected_line in markdown


def test_transcript_recorder_approved_permission_omits_source_and_reason() -> None:
    recorder = TranscriptRecorder("prompt")

    recorder.add_permission("Read file", "read", "approved")

    assert recorder.permissions == [
        {"title": "Read file", "kind": "read", "outcome": "approved"}
    ]
    assert "- ✅ **Read file** (read) — approved" in recorder.to_markdown()


@pytest.mark.asyncio
async def test_hook_denial_reason_recorded_and_rendered_in_transcript(
    tmp_path: Path,
) -> None:
    """A hook's stderr flows into both the recorder entry and Markdown export."""
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        silent=True,
        recorder=recorder,
        permission_hooks=[
            HookDefinition(
                name="deny-rm",
                on="permission",
                run="printf 'blocked destructive command: rm' >&2; exit 1",
            )
        ],
        project_root=tmp_path,
    )

    await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("execute", title="Run rm"),
        options=[_make_option("allow")],
    )

    assert recorder.permissions == [
        {
            "title": "Run rm",
            "kind": "execute",
            "outcome": "denied",
            "source": "deny-rm",
            "reason": "blocked destructive command: rm",
        }
    ]
    assert (
        "- ❌ **Run rm** (execute) — denied (deny-rm): blocked destructive command: rm"
    ) in recorder.to_markdown()


def test_transcript_recorder_derives_token_total_from_breakdown() -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.set_usage({"input_tokens": 100, "output_tokens": 40, "thought_tokens": 10})

    markdown = recorder.to_markdown()

    assert "- **Token Usage**: 150 tokens (input: 100, output: 40, thought: 10)" in (
        markdown
    )


def test_transcript_recorder_merges_usage_without_clobbering_cost() -> None:
    recorder = TranscriptRecorder("prompt")
    cost = acp_schema.Cost(amount=0.42, currency="USD")
    recorder.set_usage({"used": 100, "size": 1000, "cost": cost})

    recorder.set_usage({"total_tokens": 150, "input_tokens": 100, "output_tokens": 40})
    recorder.set_usage({"used": None, "size": None, "cost": None})

    assert recorder.usage == {
        "used": 100,
        "size": 1000,
        "cost": cost,
        "total_tokens": 150,
        "input_tokens": 100,
        "output_tokens": 40,
    }


def test_transcript_recorder_keeps_token_usage_when_usage_update_arrives_late() -> None:
    recorder = TranscriptRecorder("prompt")

    recorder.set_usage({"total_tokens": 150, "input_tokens": 100, "output_tokens": 40})
    recorder.set_usage({"used": 100, "size": 1000, "cost": None})

    assert recorder.usage == {
        "total_tokens": 150,
        "input_tokens": 100,
        "output_tokens": 40,
        "used": 100,
        "size": 1000,
        "cost": None,
    }


def test_transcript_recorder_skips_metadata_for_all_none_usage() -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.set_usage({"used": None, "size": None, "cost": None})

    markdown = recorder.to_markdown()

    assert "## Metadata" not in markdown


@pytest.mark.parametrize(
    "bad_total",
    ["150", 150.5, float("nan"), float("inf"), True, -1],
)
def test_transcript_recorder_derives_total_when_total_is_malformed(
    bad_total: object,
) -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.set_usage({"total_tokens": bad_total, "input_tokens": 100})

    markdown = recorder.to_markdown()

    assert "- **Token Usage**: 100 tokens (input: 100)" in markdown


def test_transcript_recorder_skips_malformed_token_breakdown() -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.set_usage(
        {
            "total_tokens": 150,
            "input_tokens": "100",
            "output_tokens": 40,
            "thought_tokens": float("nan"),
        }
    )

    markdown = recorder.to_markdown()

    assert "- **Token Usage**: 150 tokens (output: 40)" in markdown


@pytest.mark.parametrize(
    "bad_value",
    ["100", 100.5, float("nan"), float("inf"), True, -1],
)
def test_transcript_recorder_skips_malformed_context_usage(bad_value: object) -> None:
    for key in ("used", "size"):
        recorder = TranscriptRecorder("prompt")
        usage: dict[str, Any] = {"used": 100, "size": 1000}
        usage[key] = bad_value
        recorder.set_usage(usage)

        markdown = recorder.to_markdown()

        assert "**Context Usage**" not in markdown


def test_record_event_tool_call_start_records_content_and_diffs() -> None:
    recorder = TranscriptRecorder("prompt")
    update = acp_schema.ToolCallStart(
        tool_call_id="tc-1",
        title="Edit file",
        kind="edit",
        content=[
            acp_schema.ContentToolCallContent(
                content=acp_schema.TextContentBlock(text="hello")
            ),
            acp_schema.FileEditToolCallContent(
                path="src/a.py", old_text="old", new_text="new"
            ),
        ],
    )

    event = normalize_session_update(update)
    assert event is not None
    recorder.record_event(event)

    recorded_content = recorder.tool_calls["tc-1"]["content"]
    assert len(recorded_content) == 1
    assert "hello" in recorded_content[0]
    assert recorder.file_operations == [{"operation": "modify", "path": "src/a.py"}]
    markdown = recorder.to_markdown()
    assert "hello" in markdown
    assert "- **modify** `src/a.py`" in markdown


def test_record_event_tool_call_start_without_content_records_empty_content() -> None:
    recorder = TranscriptRecorder("prompt")
    update = acp_schema.ToolCallStart(
        tool_call_id="tc-1", title="Read file", kind="read"
    )

    event = normalize_session_update(update)
    assert event is not None
    recorder.record_event(event)

    assert recorder.tool_calls["tc-1"]["content"] == []
    assert recorder.file_operations == []


@pytest.mark.parametrize(
    ("duration", "expected"),
    [(1.25, "- **Duration**: 1.25 seconds"), (0.0, "- **Duration**: 0.00 seconds")],
)
def test_to_markdown_includes_duration_only_metadata(
    duration: float, expected: str
) -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.set_duration(duration)

    markdown = recorder.to_markdown()

    assert "## Metadata" in markdown
    assert expected in markdown


def test_to_markdown_omits_metadata_when_all_fields_unset() -> None:
    recorder = TranscriptRecorder("prompt")

    markdown = recorder.to_markdown()

    assert "## Metadata" not in markdown


@pytest.mark.parametrize(
    ("limit", "expected_range"),
    [(5, "L10-L14"), (0, "L10"), (-5, "L10"), (None, "L10")],
)
def test_add_file_operation_formats_non_inverted_range(
    limit: int | None, expected_range: str
) -> None:
    recorder = TranscriptRecorder("prompt")

    recorder.add_file_operation("read", "a.py", line=10, limit=limit)

    assert recorder.file_operations == [
        {"operation": "read", "path": "a.py", "range": expected_range}
    ]
    assert f"({expected_range})" in recorder.to_markdown()


def test_add_file_operation_without_line_omits_range() -> None:
    recorder = TranscriptRecorder("prompt")

    recorder.add_file_operation("read", "a.py", line=None, limit=5)

    assert recorder.file_operations == [{"operation": "read", "path": "a.py"}]
    assert "(L" not in recorder.to_markdown()


@pytest.mark.parametrize("status", ["completed", "failed", "error", "cancelled"])
def test_update_tool_call_records_duration_on_terminal_status(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    clock = iter([100.0, 101.2346])
    monkeypatch.setattr("acpterm.transcript.time.monotonic", lambda: next(clock))
    recorder = TranscriptRecorder("prompt")

    recorder.add_tool_call("tc-1", "Run", "execute")

    assert recorder.tool_calls["tc-1"]["duration_seconds"] is None
    assert "tc-1" in recorder._tool_call_starts

    recorder.update_tool_call("tc-1", status=status)

    assert recorder.tool_calls["tc-1"]["duration_seconds"] == 1.235


@pytest.mark.parametrize("status", ["pending", "in_progress", "", None])
def test_update_tool_call_skips_duration_for_non_terminal_status(
    monkeypatch: pytest.MonkeyPatch, status: str | None
) -> None:
    clock = iter([100.0, 105.0])
    monkeypatch.setattr("acpterm.transcript.time.monotonic", lambda: next(clock))
    recorder = TranscriptRecorder("prompt")
    recorder.add_tool_call("tc-1", "Run", "execute")

    recorder.update_tool_call("tc-1", status=status)

    assert recorder.tool_calls["tc-1"]["duration_seconds"] is None


def test_update_tool_call_terminal_on_unseen_records_zero_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("acpterm.transcript.time.monotonic", lambda: 500.0)
    recorder = TranscriptRecorder("prompt")

    recorder.update_tool_call("tc-1", status="completed", title="Run")

    assert recorder.tool_calls["tc-1"]["duration_seconds"] == 0.0
    assert recorder.tool_calls["tc-1"]["title"] == "Run"
    assert "tc-1" in recorder._tool_call_starts


def test_tool_call_entry_exposes_only_clean_fields() -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.add_tool_call("tc-1", "Run", "execute", raw_input={"command": "ls"})

    recorder.update_tool_call(
        "tc-1", status="completed", raw_input={"command": "ls -la"}
    )

    assert set(recorder.tool_calls["tc-1"]) == {
        "name",
        "title",
        "kind",
        "status",
        "content",
        "raw_input",
        "raw_output",
        "duration_seconds",
    }
    assert recorder.tool_calls["tc-1"]["name"] is None
    assert "tc-1" in recorder._tool_call_starts


def test_update_tool_call_name_preservation() -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.add_tool_call("tc-1", "Run", "execute", name="bash")

    recorder.update_tool_call("tc-1", status="in_progress")
    assert recorder.tool_calls["tc-1"]["name"] == "bash"

    recorder.update_tool_call("tc-1", name="shell")
    assert recorder.tool_calls["tc-1"]["name"] == "shell"


def test_tool_call_raw_payload_isolation() -> None:
    raw_input = {"command": "ls", "args": ["-la"]}
    recorder = TranscriptRecorder("prompt")
    recorder.add_tool_call("tc-1", "Run", "execute", raw_input=raw_input)

    raw_input["command"] = "rm"
    raw_input["args"].append("-rf")

    assert recorder.tool_calls["tc-1"]["raw_input"] == {
        "command": "ls",
        "args": ["-la"],
    }

    updated_input = {"command": "pwd"}
    raw_output = {"stdout": ["ok"]}
    recorder.update_tool_call("tc-1", raw_input=updated_input, raw_output=raw_output)

    updated_input["command"] = "mutated"
    raw_output["stdout"].append("mutated")

    assert recorder.tool_calls["tc-1"]["raw_input"] == {"command": "pwd"}
    assert recorder.tool_calls["tc-1"]["raw_output"] == {"stdout": ["ok"]}


def test_to_markdown_tool_call_header() -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.add_tool_call("tc-1", "Run", "execute", name="bash")
    recorder.update_tool_call("tc-1", status="completed")
    recorder.add_tool_call("tc-2", "Read", "read")
    recorder.add_tool_call("tc-3", "Edit", "edit", name="")

    markdown = recorder.to_markdown()

    assert "### `Run` [bash] (execute) - completed" in markdown
    assert "### `Read` (read) - pending" in markdown
    assert "### `Edit` (edit) - pending" in markdown


def test_to_markdown_non_primitive_payload() -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.add_tool_call(
        "tc-1", "Read", "read", raw_input={"path": Path("src/file.py")}
    )
    recorder.update_tool_call("tc-1", raw_output={"resolved": Path("src/output.py")})

    markdown = recorder.to_markdown()

    assert '"path": "src/file.py"' in markdown
    assert '"resolved": "src/output.py"' in markdown


def test_update_tool_call_replaces_raw_input_when_non_empty() -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.add_tool_call("tc-1", "Run", "execute", raw_input={"command": "ls"})

    recorder.update_tool_call("tc-1", raw_input={"command": "ls -la"})

    assert recorder.tool_calls["tc-1"]["raw_input"] == {"command": "ls -la"}


@pytest.mark.parametrize("empty_raw_input", [None, {}, "", []])
def test_update_tool_call_ignores_empty_raw_input(empty_raw_input: object) -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.add_tool_call("tc-1", "Run", "execute", raw_input={"command": "ls"})

    recorder.update_tool_call("tc-1", raw_input=empty_raw_input)

    assert recorder.tool_calls["tc-1"]["raw_input"] == {"command": "ls"}


@pytest.mark.asyncio
async def test_session_update_forwards_raw_input_on_tool_call_update() -> None:
    recorder = TranscriptRecorder("prompt")
    recorder.add_tool_call("tc-1", "Run", "execute")
    client = AgentClient(silent=True, recorder=recorder)
    update = acp_schema.ToolCallProgress(
        tool_call_id="tc-1",
        status="in_progress",
        raw_input={"command": "ls"},
    )

    await client.session_update("session", update)

    assert recorder.tool_calls["tc-1"]["raw_input"] == {"command": "ls"}


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", ["tool_call", "tool_call_update"])
async def test_session_update_forwards_tool_call_name(event_type: str) -> None:
    recorder = TranscriptRecorder("prompt")
    if event_type == "tool_call_update":
        recorder.add_tool_call("tc-1", "Run", "execute")
    client = AgentClient(silent=True, recorder=recorder)
    model = (
        acp_schema.ToolCallStart
        if event_type == "tool_call"
        else acp_schema.ToolCallProgress
    )
    update = model(
        tool_call_id="tc-1",
        title="Run",
        kind="execute",
        name="bash",
    )

    await client.session_update("session", update)

    assert recorder.tool_calls["tc-1"]["name"] == "bash"


@pytest.mark.asyncio
async def test_request_permission_includes_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    async def fake_run_permission_hook(
        event: Any, _hooks: Any, *, verbose: bool = False
    ) -> PermissionHookResult:
        captured["event"] = event
        return PermissionHookResult(code=0, hook_label="capture")

    monkeypatch.setattr(
        "acpterm.hooks.evaluate_permission_hook", fake_run_permission_hook
    )
    stream = StringIO()
    console = Console(
        file=stream,
        width=200,
        force_terminal=False,
        color_system=None,
        highlight=False,
    )
    monkeypatch.setattr("acpterm.acp_agent._console", console)

    client = AgentClient(
        silent=False,
        permission_hooks=[HookDefinition(name="capture", on="permission")],
        project_root=tmp_path,
    )
    tool_call = _make_tool_call("execute", title="Run shell", name="bash")

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=[_make_option("allow")]
    )

    assert captured["event"].extra["name"] == "bash"
    assert "[bash]" in stream.getvalue()
    assert resp.outcome.outcome == "selected"


@pytest.mark.asyncio
async def test_request_permission_escapes_tool_call_markup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = StringIO()
    console = Console(
        file=stream,
        width=200,
        force_terminal=False,
        color_system=None,
        highlight=False,
    )
    monkeypatch.setattr("acpterm.acp_agent._console", console)

    client = AgentClient(silent=False, read_only=True)
    tool_call = _make_tool_call(
        "read",
        title="Read [red]secret[/red]",
        name="[bold]bash[/bold]",
    )

    await client.request_permission(
        session_id="s1", tool_call=tool_call, options=[_make_option("allow")]
    )

    text = stream.getvalue()
    assert "Read [red]secret[/red]" in text
    assert "[bold]bash[/bold]" in text


@pytest.mark.asyncio
async def test_ext_method_raises_method_not_found() -> None:
    client = AgentClient(silent=True)
    with pytest.raises(RequestError) as exc_info:
        await client.ext_method("_custom/method", {})
    assert exc_info.value.code == -32601


def test_supports_additional_directories_reads_session_capabilities() -> None:
    assert _supports_additional_directories(None) is False
    assert (
        _supports_additional_directories(
            acp_schema.InitializeResponse(protocol_version=1, agent_capabilities=None)
        )
        is False
    )
    assert (
        _supports_additional_directories(
            acp_schema.InitializeResponse(
                protocol_version=1,
                agent_capabilities=acp_schema.AgentCapabilities(
                    session_capabilities=None
                ),
            )
        )
        is False
    )
    assert _supports_additional_directories(_init_response()) is False
    assert (
        _supports_additional_directories(
            _init_response(
                additional_directories=acp_schema.SessionAdditionalDirectoriesCapabilities()
            )
        )
        is True
    )


@pytest.mark.asyncio
async def test_start_forwards_resolved_deduplicated_additional_directories_to_new_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        additional_directories=acp_schema.SessionAdditionalDirectoriesCapabilities()
    )
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    docs = tmp_path / "docs"
    tests = tmp_path / "tests"
    docs.mkdir()
    tests.mkdir()
    monkeypatch.chdir(tmp_path)

    agent = ACPAgent(
        project_root=tmp_path,
        silent=True,
        additional_directories=[Path("docs"), Path("./docs"), Path("tests")],
    )
    await agent.start(load_existing=False)

    conn.new_session.assert_awaited_once_with(
        cwd=str(tmp_path.absolute()),
        mcp_servers=[],
        additional_directories=[str(docs.resolve()), str(tests.resolve())],
    )


@pytest.mark.asyncio
async def test_start_omits_additional_directories_when_not_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        additional_directories=acp_schema.SessionAdditionalDirectoriesCapabilities()
    )
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)

    agent = ACPAgent(project_root=tmp_path, silent=True)
    await agent.start(load_existing=False)

    assert conn.new_session.await_args is not None
    assert "additional_directories" not in conn.new_session.await_args.kwargs


@pytest.mark.asyncio
async def test_start_forwards_additional_directories_to_fork_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        fork=acp_schema.SessionForkCapabilities(),
        additional_directories=acp_schema.SessionAdditionalDirectoriesCapabilities(),
    )
    conn.fork_session.return_value = _fork_response()
    _install_start_harness(monkeypatch, conn)
    docs = tmp_path / "docs"
    docs.mkdir()

    agent = ACPAgent(project_root=tmp_path, silent=True, additional_directories=[docs])
    await agent.start(fork_from="src-1")

    conn.fork_session.assert_awaited_once_with(
        session_id="src-1",
        cwd=str(tmp_path.absolute()),
        additional_directories=[str(docs.resolve())],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("restore_method", "capability_kwargs"),
    [
        pytest.param(
            "resume_session",
            {"resume": acp_schema.SessionResumeCapabilities()},
            id="resume",
        ),
        pytest.param("load_session", {"load_session": True}, id="load"),
    ],
)
async def test_start_forwards_additional_directories_to_restored_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_method: str,
    capability_kwargs: dict[str, Any],
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        additional_directories=acp_schema.SessionAdditionalDirectoriesCapabilities(),
        **capability_kwargs,
    )
    restore = getattr(conn, restore_method)
    restore.return_value = _session_response("saved-session")
    _install_start_harness(monkeypatch, conn)
    docs = tmp_path / "docs"
    docs.mkdir()

    agent = ACPAgent(project_root=tmp_path, silent=True, additional_directories=[docs])
    await agent.start(target="saved-session")

    restore.assert_awaited_once_with(
        session_id="saved-session",
        cwd=str(tmp_path.absolute()),
        mcp_servers=None,
        additional_directories=[str(docs.resolve())],
    )


@pytest.mark.asyncio
async def test_start_forwards_mcp_servers_to_new_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    server = acp_schema.McpServerStdio(
        name="my-tools",
        command="/usr/local/bin/mcp-server",
        args=["--port", "0"],
        env=[acp_schema.EnvVariable(name="DEBUG", value="1")],
    )

    agent = ACPAgent(project_root=tmp_path, silent=True, mcp_servers=[server])
    await agent.start(load_existing=False)

    conn.new_session.assert_awaited_once_with(
        cwd=str(tmp_path.absolute()),
        mcp_servers=[server],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("restore_method", "capability_kwargs"),
    [
        pytest.param(
            "resume_session",
            {"resume": acp_schema.SessionResumeCapabilities()},
            id="resume",
        ),
        pytest.param("load_session", {"load_session": True}, id="load"),
    ],
)
async def test_start_passes_none_mcp_servers_to_restored_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_method: str,
    capability_kwargs: dict[str, Any],
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(**capability_kwargs)
    restore = getattr(conn, restore_method)
    restore.return_value = _session_response("saved-session")
    _install_start_harness(monkeypatch, conn)

    agent = ACPAgent(project_root=tmp_path, silent=True)
    await agent.start(target="saved-session")

    assert restore.await_args is not None
    assert restore.await_args.kwargs["mcp_servers"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("restore_method", "capability_kwargs"),
    [
        pytest.param(
            "resume_session",
            {"resume": acp_schema.SessionResumeCapabilities()},
            id="resume",
        ),
        pytest.param("load_session", {"load_session": True}, id="load"),
    ],
)
async def test_start_forwards_mcp_servers_to_resumed_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_method: str,
    capability_kwargs: dict[str, Any],
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(**capability_kwargs)
    restore = getattr(conn, restore_method)
    restore.return_value = _session_response("saved-session")
    _install_start_harness(monkeypatch, conn)
    server = acp_schema.HttpMcpServer(
        name="remote-tools",
        url="https://example.com/mcp",
        headers=[acp_schema.HttpHeader(name="Authorization", value="Bearer literal")],
    )

    agent = ACPAgent(project_root=tmp_path, silent=True, mcp_servers=[server])
    await agent.start(target="saved-session")

    restore.assert_awaited_once_with(
        session_id="saved-session",
        cwd=str(tmp_path.absolute()),
        mcp_servers=[server],
    )


@pytest.mark.asyncio
async def test_start_forwards_additional_directories_after_stale_resume_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        resume=acp_schema.SessionResumeCapabilities(),
        additional_directories=acp_schema.SessionAdditionalDirectoriesCapabilities(),
    )
    conn.resume_session.side_effect = RequestError.method_not_found("session/resume")
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    monkeypatch.setattr("acpterm.session_store.remove", lambda *_args: None)
    docs = tmp_path / "docs"
    docs.mkdir()

    agent = ACPAgent(project_root=tmp_path, silent=True, additional_directories=[docs])
    await agent.start(target="saved-session")

    conn.new_session.assert_awaited_once_with(
        cwd=str(tmp_path.absolute()),
        mcp_servers=[],
        additional_directories=[str(docs.resolve())],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("silent", [True, False], ids=["silent", "verbose"])
async def test_unsupported_additional_directories_warns_and_omits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    silent: bool,
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    stream = _capture_agent_console(monkeypatch)
    docs = tmp_path / "docs"
    docs.mkdir()

    agent = ACPAgent(
        project_root=tmp_path,
        silent=silent,
        additional_directories=[docs],
    )
    with caplog.at_level(logging.WARNING, logger="acpterm.acp_agent"):
        await agent.start(load_existing=False)

    conn.new_session.assert_awaited_once_with(
        cwd=str(tmp_path.absolute()), mcp_servers=[]
    )
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert any("additionalDirectories" in message for message in warnings)
    if not silent:
        assert "additionalDirectories" in stream.getvalue()


@pytest.mark.asyncio
async def test_read_text_file_allows_configured_additional_directories(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    shared = tmp_path / "shared"
    project_root.mkdir()
    shared.mkdir()
    (shared / "spec.md").write_text("shared spec")
    client = AgentClient(project_root=project_root, additional_directories=[shared])

    resp = await client.read_text_file(
        session_id="session", path=str(shared / "spec.md")
    )

    assert resp.content == "shared spec"


@pytest.mark.asyncio
async def test_read_text_file_rejects_path_outside_project_and_additional_dirs(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    shared = tmp_path / "shared"
    outside = tmp_path / "outside"
    project_root.mkdir()
    shared.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    client = AgentClient(project_root=project_root, additional_directories=[shared])

    with pytest.raises(RequestError) as info:
        await client.read_text_file(
            session_id="session", path=str(outside / "secret.txt")
        )

    assert info.value.code == -32602
    assert _error_data(info.value)["path"] == str(outside / "secret.txt")


@pytest.mark.asyncio
async def test_read_text_file_rejects_symlink_escaping_additional_directories(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    shared = tmp_path / "shared"
    outside = tmp_path / "outside.txt"
    project_root.mkdir()
    shared.mkdir()
    outside.write_text("secret")
    (shared / "link.txt").symlink_to(outside)
    client = AgentClient(project_root=project_root, additional_directories=[shared])

    with pytest.raises(RequestError) as info:
        await client.read_text_file(session_id="session", path=str(shared / "link.txt"))

    assert info.value.code == -32602
    assert outside.read_text() == "secret"


@pytest.mark.asyncio
async def test_write_text_file_rejects_configured_additional_directories(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    shared = tmp_path / "shared"
    project_root.mkdir()
    shared.mkdir()
    client = AgentClient(project_root=project_root, additional_directories=[shared])

    with pytest.raises(RequestError) as info:
        await client.write_text_file(
            session_id="session",
            path=str(shared / "written.txt"),
            content="nope",
        )

    assert info.value.code == -32602
    assert not (shared / "written.txt").exists()


def _config_start_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    known_options: list[dict[str, Any]] | None,
) -> tuple[ACPAgent, _FakeConnection, StringIO]:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    conn.set_config_option.return_value = None
    _install_start_harness(monkeypatch, conn)
    monkeypatch.setattr(
        "acpterm.agent_cache.get_config_options",
        lambda *_args, **_kwargs: known_options,
    )
    stream = _capture_agent_console(monkeypatch)
    agent = ACPAgent(project_root=tmp_path, silent=False, agent_binary="fake-agent")
    return agent, conn, stream


def _known_config_options() -> list[dict[str, Any]]:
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


@pytest.mark.asyncio
async def test_set_config_option_dispatches_and_refreshes_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, conn = _agent_with_conn()
    response = acp_schema.SetSessionConfigOptionResponse(
        config_options=[_select_option("thought_level", current_value="high")]
    )
    conn.set_config_option.return_value = response
    stored: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        "acpterm.agent_cache.store",
        lambda *args, **kwargs: stored.append((args, kwargs)),
    )

    result = await agent.set_config_option("thought_level", "high")

    conn.set_config_option.assert_awaited_once_with(
        config_id="thought_level", session_id="session-1", value="high"
    )
    assert result is response
    assert stored == [
        ((agent.agent_binary,), {"config_options": response.config_options})
    ]


@pytest.mark.asyncio
async def test_set_config_option_requires_started_agent() -> None:
    agent = ACPAgent(project_root=Path("."), silent=True)

    with pytest.raises(RuntimeError, match="Agent not started"):
        await agent.set_config_option("thought_level", "high")


@pytest.mark.parametrize(
    ("known_options", "raw_value", "expected"),
    [
        pytest.param(None, "opaque", "opaque", id="none-string"),
        pytest.param(None, True, True, id="none-bool"),
        pytest.param([], "opaque", "opaque", id="empty-string"),
        pytest.param([], False, False, id="empty-bool"),
        pytest.param(
            [{"name": "missing id"}],
            "opaque",
            "opaque",
            id="malformed-options-pass-through",
        ),
    ],
)
def test_validate_config_option_value_passes_through_without_known_options(
    known_options: list[dict[str, Any]] | None,
    raw_value: str | bool,
    expected: str | bool,
) -> None:
    assert (
        validate_config_option_value(
            "fake-agent", "custom_option", raw_value, known_options
        )
        == expected
    )


@pytest.mark.parametrize(
    ("config_id", "expected_fragment"),
    [
        ("thought_levl", "Did you mean 'thought_level'?"),
        ("zzz", "Available options: thought_level, auto_approve"),
    ],
    ids=["fuzzy", "available"],
)
def test_validate_config_option_value_rejects_unknown_option(
    config_id: str, expected_fragment: str
) -> None:
    with pytest.raises(ValueError) as info:
        validate_config_option_value(
            "fake-agent", config_id, "high", _known_config_options()
        )

    message = str(info.value)
    assert f"Config option '{config_id}' is not recognized" in message
    assert expected_fragment in message


def test_validate_config_option_value_coerces_select_string() -> None:
    assert (
        validate_config_option_value(
            "fake-agent", "thought_level", "high", _known_config_options()
        )
        == "high"
    )


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [(True, "true"), (False, "false")],
    ids=["true-bool", "false-bool"],
)
def test_validate_config_option_value_coerces_select_boolean(
    raw_value: bool, expected: str
) -> None:
    options = [
        {
            "id": "toggle_mode",
            "type": "select",
            "options": [{"id": "true"}, {"id": "false"}],
        }
    ]

    assert (
        validate_config_option_value("fake-agent", "toggle_mode", raw_value, options)
        == expected
    )


@pytest.mark.parametrize(
    ("raw_value", "expected_fragment"),
    [
        ("hgh", "Did you mean 'high'?"),
        ("zzz", "Available values: low, medium, high"),
    ],
    ids=["fuzzy", "available"],
)
def test_validate_config_option_value_rejects_invalid_select(
    raw_value: str, expected_fragment: str
) -> None:
    with pytest.raises(ValueError) as info:
        validate_config_option_value(
            "fake-agent", "thought_level", raw_value, _known_config_options()
        )

    message = str(info.value)
    assert "Config option 'thought_level' value" in message
    assert expected_fragment in message


def test_validate_config_option_value_handles_malformed_select_options() -> None:
    options = [
        {
            "id": "thought_level",
            "type": "select",
            "options": "not-a-list",
        }
    ]

    assert (
        validate_config_option_value(
            "fake-agent", "thought_level", "arbitrary", options
        )
        == "arbitrary"
    )


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("true", True),
        ("TRUE", True),
        (True, True),
        ("false", False),
        ("False", False),
        (False, False),
    ],
    ids=["true", "upper-true", "bool-true", "false", "mixed-false", "bool-false"],
)
def test_validate_config_option_value_coerces_boolean(
    raw_value: str | bool, expected: bool
) -> None:
    assert (
        validate_config_option_value(
            "fake-agent", "auto_approve", raw_value, _known_config_options()
        )
        is expected
    )


@pytest.mark.parametrize(
    "raw_value", ["yes", "1", "", " true "], ids=["yes", "one", "empty", "padded"]
)
def test_validate_config_option_value_rejects_invalid_boolean(
    raw_value: str,
) -> None:
    with pytest.raises(ValueError) as info:
        validate_config_option_value(
            "fake-agent", "auto_approve", raw_value, _known_config_options()
        )

    assert str(info.value) == (
        f"Boolean option 'auto_approve' expects 'true' or 'false', got '{raw_value}'."
    )


@pytest.mark.asyncio
async def test_start_config_overrides_coerces_select_and_boolean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, conn, _stream = _config_start_agent(
        monkeypatch, tmp_path, known_options=_known_config_options()
    )

    await agent.start(
        load_existing=False,
        config_overrides={"thought_level": "high", "auto_approve": "TRUE"},
    )

    calls = [call.kwargs for call in conn.set_config_option.await_args_list]
    assert calls == [
        {"config_id": "thought_level", "session_id": "fresh", "value": "high"},
        {"config_id": "auto_approve", "session_id": "fresh", "value": True},
    ]


@pytest.mark.asyncio
async def test_start_config_override_unknown_option_fails_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, conn, stream = _config_start_agent(
        monkeypatch, tmp_path, known_options=_known_config_options()
    )

    with pytest.raises(ValueError) as info:
        await agent.start(
            load_existing=False, config_overrides={"thought_levl": "medium"}
        )

    message = str(info.value)
    conn.set_config_option.assert_not_awaited()
    assert "Config option 'thought_levl' is not recognized" in message
    assert "Did you mean 'thought_level'?" in message
    assert "Warning" not in message
    assert "Warning" not in stream.getvalue()
    assert agent.session_id is None
    conn.close.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_value", "expected_fragment"),
    [
        pytest.param("zzz", "Available values: low, medium, high", id="available"),
        pytest.param("hgh", "Did you mean 'high'?", id="fuzzy"),
    ],
)
async def test_start_config_override_invalid_select_value_fails_and_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_value: str,
    expected_fragment: str,
) -> None:
    agent, conn, stream = _config_start_agent(
        monkeypatch, tmp_path, known_options=_known_config_options()
    )

    with pytest.raises(ValueError) as info:
        await agent.start(
            load_existing=False, config_overrides={"thought_level": raw_value}
        )

    message = str(info.value)
    conn.set_config_option.assert_not_awaited()
    assert expected_fragment in message
    assert "Warning" not in message
    assert "Warning" not in stream.getvalue()
    assert agent.session_id is None
    conn.close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_start_config_override_invalid_boolean_value_fails_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, conn, stream = _config_start_agent(
        monkeypatch, tmp_path, known_options=_known_config_options()
    )

    with pytest.raises(ValueError) as info:
        await agent.start(load_existing=False, config_overrides={"auto_approve": "yes"})

    conn.set_config_option.assert_not_awaited()
    assert "Boolean option 'auto_approve' expects 'true' or 'false', got 'yes'." in str(
        info.value
    )
    assert "Warning" not in stream.getvalue()
    assert agent.session_id is None
    conn.close.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("true", True),
        ("TRUE", True),
        ("false", False),
        ("False", False),
    ],
)
async def test_start_config_override_boolean_is_case_insensitive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_value: str,
    expected: bool,
) -> None:
    agent, conn, _stream = _config_start_agent(
        monkeypatch, tmp_path, known_options=_known_config_options()
    )

    await agent.start(load_existing=False, config_overrides={"auto_approve": raw_value})

    conn.set_config_option.assert_awaited_once_with(
        config_id="auto_approve", session_id="fresh", value=expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [("opaque", "opaque"), (True, True)],
    ids=["string", "boolean"],
)
async def test_start_config_override_without_known_options_passes_through(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_value: str | bool,
    expected: str | bool,
) -> None:
    agent, conn, _stream = _config_start_agent(monkeypatch, tmp_path, known_options=[])

    await agent.start(
        load_existing=False, config_overrides={"custom_option": raw_value}
    )

    conn.set_config_option.assert_awaited_once_with(
        config_id="custom_option", session_id="fresh", value=expected
    )


@pytest.mark.asyncio
async def test_start_config_override_request_error_fails_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, conn, stream = _config_start_agent(monkeypatch, tmp_path, known_options=[])
    conn.set_config_option.side_effect = RequestError(-32000, "unsupported")

    with pytest.raises(RuntimeError) as info:
        await agent.start(
            load_existing=False, config_overrides={"thought_level": "high"}
        )

    message = str(info.value)
    assert "Failed to set config option 'thought_level' to 'high'" in message
    assert "unsupported" in message
    assert "Warning" not in stream.getvalue()
    assert agent.session_id is None
    conn.close.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enable_compaction", "advertised"),
    [(True, True), (False, False)],
    ids=["enabled", "disabled"],
)
async def test_start_advertises_compaction_capability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enable_compaction: bool,
    advertised: bool,
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)

    agent = ACPAgent(
        project_root=tmp_path,
        silent=True,
        enable_compaction=enable_compaction,
    )
    await agent.start(load_existing=False)

    call = conn.initialize.await_args
    assert call is not None
    session_capabilities = call.kwargs["client_capabilities"].session
    assert session_capabilities is not None
    if advertised:
        assert isinstance(
            session_capabilities.compaction, acp_schema.CompactionCapabilities
        )
    else:
        assert session_capabilities.compaction is None


def _install_capturing_start_harness(
    monkeypatch: pytest.MonkeyPatch,
    conn: _FakeConnection,
    captured: dict[str, AgentClient],
) -> None:
    def capture_client(client: AgentClient, *_args: object, **_kwargs: object) -> Any:
        captured["client"] = client
        return conn

    monkeypatch.setattr(
        "acpterm.acp_agent.spawn_stdio_transport",
        lambda *_a, **_k: _FakeTransport(),
    )
    monkeypatch.setattr("acpterm.acp_agent.ClientSideConnection", capture_client)
    monkeypatch.setattr(
        "acpterm.acp_agent.resolve_agent_spawn",
        lambda _name: (["fake-agent"], {"FAKE": "1"}),
    )
    monkeypatch.setattr("acpterm.agent_cache.store", lambda *_a, **_k: None)
    monkeypatch.setattr("acpterm.config.Config.load", lambda: _NoConfig())


def _compaction_update_event(
    status: str = "in_progress",
) -> acp_schema.SessionUpdateCompactionUpdate:
    return acp_schema.SessionUpdateCompactionUpdate(
        compaction_id="compact-1",
        status=status,
    )


@pytest.mark.asyncio
async def test_start_records_compaction_events_and_invokes_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    captured: dict[str, AgentClient] = {}
    _install_capturing_start_harness(monkeypatch, conn, captured)
    received: list[Any] = []
    recorder = TranscriptRecorder("prompt")

    agent = ACPAgent(
        project_root=tmp_path,
        silent=True,
        transcript_recorder=recorder,
        on_compaction=received.append,
    )
    await agent.start(load_existing=False)
    await captured["client"].session_update(
        "fresh", _compaction_update_event("completed")
    )

    expected = CompactionUpdateEvent(compaction_id="compact-1", status="completed")
    assert agent.compaction_events == (expected,)
    assert received == [expected]
    assert recorder.compactions["compact-1"]["status"] == "completed"


@pytest.mark.asyncio
async def test_start_resets_recorded_compaction_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    captured: dict[str, AgentClient] = {}
    _install_capturing_start_harness(monkeypatch, conn, captured)

    agent = ACPAgent(project_root=tmp_path, silent=True)
    await agent.start(load_existing=False)
    await captured["client"].session_update(
        "fresh", _compaction_update_event("completed")
    )
    assert len(agent.compaction_events) == 1

    await agent.start(load_existing=False)

    assert agent.compaction_events == ()


@pytest.mark.asyncio
async def test_compaction_callback_exception_is_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    captured: dict[str, AgentClient] = {}
    _install_capturing_start_harness(monkeypatch, conn, captured)
    recorder = TranscriptRecorder("prompt")

    def explode(_event: Any) -> None:
        raise RuntimeError("callback failed")

    agent = ACPAgent(
        project_root=tmp_path,
        silent=True,
        transcript_recorder=recorder,
        on_compaction=explode,
    )
    await agent.start(load_existing=False)

    with caplog.at_level(logging.ERROR, logger="acpterm.acp_agent"):
        await captured["client"].session_update(
            "fresh", _compaction_update_event("completed")
        )

    assert len(agent.compaction_events) == 1
    assert recorder.compactions["compact-1"]["status"] == "completed"
    errors = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert len(errors) == 1
    assert errors[0].exc_info is not None


def _elicitation_mode(kind: str) -> Any:
    if kind == "url":
        return acp_schema.ElicitationUrlRequestMode(
            request_id="req-url",
            elicitation_id="elicit-url",
            url="https://example.com/form",
        )
    return acp_schema.ElicitationFormRequestMode(
        request_id="req-form",
        requested_schema=acp_schema.ElicitationSchema(type="object", properties={}),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enable_elicitation", "expect_advertised"),
    [
        pytest.param(None, True, id="default"),
        pytest.param(True, True, id="enabled"),
        pytest.param(False, False, id="disabled"),
    ],
)
async def test_start_elicitation_capability_advertisement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enable_elicitation: bool | None,
    expect_advertised: bool,
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    kwargs: dict[str, Any] = (
        {} if enable_elicitation is None else {"enable_elicitation": enable_elicitation}
    )
    agent = ACPAgent(project_root=tmp_path, silent=True, **kwargs)

    await agent.start(load_existing=False)

    assert conn.initialize.await_args is not None
    capabilities = conn.initialize.await_args.kwargs["client_capabilities"]
    if expect_advertised:
        assert isinstance(
            capabilities.elicitation.form,
            acp_schema.ElicitationFormCapabilities,
        )
    else:
        assert capabilities.elicitation is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["form", "url"])
async def test_create_elicitation_disabled_declines_without_render(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    monkeypatch.setattr(
        "acpterm.elicitation.render_form",
        lambda **_kwargs: pytest.fail("render_form must not run"),
    )
    client = AgentClient(silent=False, auto_approve=True, enable_elicitation=False)

    response = await client.create_elicitation("Pick a value", _elicitation_mode(kind))

    assert isinstance(response, acp_schema.DeclineElicitationResponse)
    assert response.action == "decline"


@pytest.mark.asyncio
async def test_start_elicitation_disabled_forwards_to_agent_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    captured: dict[str, AgentClient] = {}
    _install_capturing_start_harness(monkeypatch, conn, captured)
    monkeypatch.setattr(
        "acpterm.elicitation.render_form",
        lambda **_kwargs: pytest.fail("render_form must not run"),
    )
    agent = ACPAgent(
        project_root=tmp_path,
        silent=False,
        auto_approve=True,
        enable_elicitation=False,
    )

    await agent.start(load_existing=False)

    response = await captured["client"].create_elicitation(
        "Pick a value", _elicitation_mode("form")
    )
    assert isinstance(response, acp_schema.DeclineElicitationResponse)
    assert response.action == "decline"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enable_elicitation", "expect_unstable"),
    [(True, True), (False, False)],
    ids=["enabled", "disabled"],
)
async def test_start_routes_elicitation_through_real_client_router(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enable_elicitation: bool,
    expect_unstable: bool,
) -> None:
    from acp.client.router import build_client_router

    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    captured: dict[str, Any] = {}

    def capture_connection(
        client: AgentClient, *_args: object, **kwargs: object
    ) -> Any:
        captured["client"] = client
        captured["use_unstable_protocol"] = kwargs.get("use_unstable_protocol", False)
        return conn

    _install_start_harness(monkeypatch, conn)
    monkeypatch.setattr("acpterm.acp_agent.ClientSideConnection", capture_connection)
    monkeypatch.setattr(
        "acpterm.elicitation.render_form",
        lambda **_kwargs: {"api_key": "secret"},
    )
    agent = ACPAgent(
        project_root=tmp_path,
        silent=False,
        auto_approve=True,
        enable_elicitation=enable_elicitation,
    )

    await agent.start(load_existing=False)

    assert captured["use_unstable_protocol"] is expect_unstable

    router = build_client_router(
        captured["client"],
        use_unstable_protocol=captured["use_unstable_protocol"],
    )
    payload = {
        "sessionId": "fresh",
        "mode": "form",
        "message": "Enter API key",
        "requestedSchema": {
            "type": "object",
            "properties": {"api_key": {"type": "string"}},
        },
    }
    if enable_elicitation:
        result = await router("elicitation/create", payload, is_notification=False)
        assert result == {"action": "accept", "content": {"api_key": "secret"}}
        with pytest.raises(RequestError) as exc_info:
            await router(
                "mcp/message",
                {"serverId": "s1", "requestId": "r1", "method": "tools/list"},
                is_notification=False,
            )
        assert exc_info.value.code == -32601
    else:
        with pytest.warns(UserWarning, match="unstable protocol"):
            with pytest.raises(RequestError) as exc_info:
                await router("elicitation/create", payload, is_notification=False)
        assert exc_info.value.code == -32601


_MODE_URI = "https://agentclientprotocol.com/protocol/session-modes#plan"


def _prepare_mode_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    modes: dict[str, Any] | None,
) -> tuple[ACPAgent, _FakeConnection, StringIO, list[Any]]:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    monkeypatch.setattr(
        "acpterm.agent_cache.get_config_options",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "acpterm.agent_cache.get_modes",
        lambda *_args, **_kwargs: modes,
    )
    stream = _capture_agent_console(monkeypatch)
    events: list[Any] = []
    monkeypatch.setattr("acpterm.acp_agent.render_session_event", events.append)
    agent = ACPAgent(project_root=tmp_path, silent=False)
    return agent, conn, stream, events


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ["plan", "PLAN", "Plan"])
async def test_start_resolve_mode_uri_fragment_and_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
) -> None:
    modes = {
        "available_modes": [
            {
                "id": "https://agentclientprotocol.com/protocol/session-modes#autopilot",
                "name": "Autopilot",
            },
            {"id": _MODE_URI, "name": "Plan"},
        ]
    }
    agent, conn, stream, events = _prepare_mode_start(monkeypatch, tmp_path, modes)

    await agent.start(load_existing=False, mode_override=requested)

    conn.set_session_mode.assert_awaited_once_with(
        session_id="fresh", mode_id=_MODE_URI
    )
    current_modes = [
        event.current_mode_id for event in events if isinstance(event, CurrentModeEvent)
    ]
    assert current_modes == [_MODE_URI]
    assert "not recognized" not in stream.getvalue()


@pytest.mark.parametrize(
    ("requested", "available_modes", "expected"),
    [
        pytest.param(
            "plan",
            [
                {"id": "plan", "name": "Other"},
                {"id": _MODE_URI, "name": "Plan"},
            ],
            "plan",
            id="exact_id_before_fragment_and_name",
        ),
        pytest.param(
            "plan",
            [
                {"id": _MODE_URI, "name": "Wrong label"},
                {"id": "other", "name": "plan"},
            ],
            _MODE_URI,
            id="fragment_before_name",
        ),
        pytest.param(
            "PLAN",
            [{"id": _MODE_URI.upper(), "name": "Other"}],
            _MODE_URI.upper(),
            id="case_insensitive_fragment",
        ),
        pytest.param(
            "Plan",
            [{"id": "custom-mode", "name": "Plan"}],
            "custom-mode",
            id="case_insensitive_name",
        ),
        pytest.param(
            "plan",
            [
                {"id": "", "name": "Plan"},
                {"id": 42, "name": "Plan"},
                {"id": "real-mode", "name": "Plan"},
            ],
            "real-mode",
            id="ignores_empty_and_non_string_ids",
        ),
        pytest.param(
            "plan",
            ["malformed", None, {"id": "real-mode", "name": "Plan"}],
            "real-mode",
            id="ignores_non_mapping_entries",
        ),
        pytest.param(
            "plan",
            [
                {"id": "first-mode", "name": "Plan"},
                {"id": "second-mode", "name": "PLAN"},
            ],
            "first-mode",
            id="first_advertised_match",
        ),
        pytest.param(
            "missing",
            [{"id": "build", "name": "Build"}],
            None,
            id="no_match",
        ),
    ],
)
def test_resolve_mode_id_precedence(
    requested: str,
    available_modes: list[Any],
    expected: str | None,
) -> None:
    assert _resolve_mode_id(requested, available_modes) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "available_modes", "expected_fragment"),
    [
        pytest.param(
            "totally-unknown",
            [{"id": _MODE_URI, "name": "Plan"}],
            f"Available modes: {_MODE_URI}",
            id="available_modes",
        ),
        pytest.param(
            "plna",
            [{"id": "plan", "name": "Plan"}],
            "Did you mean 'plan'?",
            id="fuzzy_suggestion",
        ),
    ],
)
async def test_start_mode_override_invalid_fails_without_setting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
    available_modes: list[dict[str, Any]],
    expected_fragment: str,
) -> None:
    agent, conn, stream, _events = _prepare_mode_start(
        monkeypatch, tmp_path, {"available_modes": available_modes}
    )

    with pytest.raises(ValueError) as info:
        await agent.start(load_existing=False, mode_override=requested)

    message = str(info.value)
    conn.set_session_mode.assert_not_awaited()
    assert "Mode '" + requested + "' is not recognized" in message
    assert expected_fragment in message
    assert "Warning" not in message
    assert "Warning" not in stream.getvalue()
    assert agent.session_id is None
    conn.close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_start_default_mode_invalid_warns_and_keeps_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, conn, transport, stream = _prepare_auto_apply_start(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "acpterm.agent_cache.get_modes",
        lambda *_args, **_kwargs: {"available_modes": [{"id": "plan", "name": "Plan"}]},
    )
    monkeypatch.setattr(
        "acpterm.config.Config.load", lambda: _DefaultsConfig(mode="plna")
    )

    await agent.start(load_existing=False)

    text = stream.getvalue()
    assert "Warning: Mode 'plna' is not recognized" in text
    assert "Did you mean 'plan'?" in text
    conn.set_session_mode.assert_not_awaited()
    assert agent.session_id == "fresh"
    conn.close.assert_not_awaited()
    assert transport.exit_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "modes",
    [
        pytest.param(None, id="cache_absent"),
        pytest.param({"available_modes": []}, id="available_modes_empty"),
        pytest.param(
            {"available_modes": [{"id": ""}, {"id": 42}, {}]},
            id="no_valid_ids",
        ),
        pytest.param(
            {"available_modes": ["malformed", None, {"id": ""}]},
            id="non_mapping_entries",
        ),
    ],
)
async def test_start_mode_fallback_passes_through_without_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    modes: dict[str, Any] | None,
) -> None:
    agent, conn, _stream, _events = _prepare_mode_start(monkeypatch, tmp_path, modes)

    await agent.start(load_existing=False, mode_override="any/mode")

    conn.set_session_mode.assert_awaited_once_with(
        session_id="fresh", mode_id="any/mode"
    )


@pytest.mark.asyncio
async def test_mcp_message_stub_raises_method_not_found(tmp_path: Path) -> None:
    client = AgentClient(silent=True, project_root=tmp_path)

    with pytest.raises(RequestError) as info:
        await client.mcp_message(
            server_id="server-1",
            request_id="request-1",
            method="tools/list",
            params=None,
            session_id="session-1",
            tool_call_id="tool-call-1",
        )

    assert info.value.code == -32601
    assert _error_data(info.value) == {"method": "mcp/message"}


@pytest.mark.asyncio
async def test_auth_status_update_stub_is_a_noop(tmp_path: Path) -> None:
    client = AgentClient(silent=True, project_root=tmp_path)

    result = await client.auth_status_update(state="authenticated", accounts=None)

    assert result is None


@pytest.mark.parametrize("stub", ["connect_mcp", "disconnect_mcp", "notify_mcp"])
def test_removed_mcp_stubs_are_absent(stub: str) -> None:
    assert not hasattr(AgentClient, stub)


@pytest.mark.asyncio
async def test_fail_closed_prompt_defaults_to_false_and_denies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    def decline(prompt: str, **kwargs: object) -> bool:
        calls.append((prompt, kwargs))
        return False

    _force_interactive_tty(monkeypatch)
    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", decline)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(silent=False, recorder=recorder, project_root=tmp_path)

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="Edit File src/foo.py"),
        options=[_make_option("allow")],
    )

    assert calls == [("  Allow?", {"default": False})]
    assert resp.outcome.outcome == "cancelled"
    assert recorder.permissions == [
        {
            "title": "Edit File src/foo.py",
            "kind": "edit",
            "outcome": "denied",
            "source": "user",
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("silent", [True, False], ids=["silent", "interactive"])
@pytest.mark.parametrize("kind", ["read", "search", "edit"])
async def test_permission_mode_deny_all_denies_all_requests(
    kind: str, silent: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_prompt(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("deny-all must not prompt")

    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", fail_prompt)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        permission_mode="deny-all",
        silent=silent,
        recorder=recorder,
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call(kind, title=f"Tool {kind}"),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "cancelled"
    assert recorder.permissions == [
        {
            "title": f"Tool {kind}",
            "kind": kind,
            "outcome": "denied",
            "source": "--deny-all",
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "title", "name"),
    [
        ("read", "Read file", None),
        ("search", "Search codebase", None),
        (None, "Read src/app.py", None),
        (None, "grep_search", "grep_search"),
    ],
    ids=["read-kind", "search-kind", "omitted-kind-title", "omitted-kind-name"],
)
async def test_permission_mode_approve_reads_auto_approves_safe_requests(
    kind: str | None,
    title: str | None,
    name: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_prompt(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("approve-reads must not prompt for safe requests")

    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", fail_prompt)
    client = AgentClient(
        permission_mode="approve-reads",
        silent=False,
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call(kind, title=title, name=name),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "allow"


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False], ids=["allow", "deny"])
async def test_permission_mode_approve_reads_prompts_for_non_read(
    approved: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def answer(_prompt: str, **kwargs: object) -> bool:
        calls.append(kwargs)
        return approved

    _force_interactive_tty(monkeypatch)
    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", answer)
    client = AgentClient(
        permission_mode="approve-reads",
        silent=False,
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="Edit README.md"),
        options=[_make_option("allow")],
    )

    assert calls == [{"default": False}]
    if approved:
        assert resp.outcome.outcome == "selected"
        assert resp.outcome.option_id == "allow"
    else:
        assert resp.outcome.outcome == "cancelled"


@pytest.mark.asyncio
async def test_permission_mode_approve_reads_silent_denies_non_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_prompt(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("silent approve-reads must not prompt")

    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", fail_prompt)
    recorder = TranscriptRecorder("prompt")
    client = AgentClient(
        permission_mode="approve-reads",
        silent=True,
        recorder=recorder,
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="Edit README.md"),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "cancelled"
    assert recorder.permissions == [
        {
            "title": "Edit README.md",
            "kind": "edit",
            "outcome": "denied",
            "source": "--approve-reads",
        }
    ]


@pytest.mark.asyncio
async def test_permission_mode_approve_all_auto_approves_and_enables_elicitation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_prompt(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("approve-all must not prompt")

    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", fail_prompt)
    client = AgentClient(
        permission_mode="approve-all",
        silent=False,
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="Edit README.md"),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "allow"
    assert client._auto_approve is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "kind", "hook_code", "expected_outcome"),
    [
        ("deny-all", "edit", 0, "selected"),
        ("deny-all", "edit", 2, "cancelled"),
        ("approve-reads", "edit", 0, "selected"),
        ("approve-reads", "read", 1, "cancelled"),
    ],
    ids=[
        "deny-all-hook-allow",
        "deny-all-hook-fallback",
        "approve-reads-hook-allow",
        "approve-reads-hook-deny",
    ],
)
async def test_permission_mode_runs_hooks_before_mode_policy(
    mode: str,
    kind: str,
    hook_code: int,
    expected_outcome: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def hook(*_args: object, **_kwargs: object) -> PermissionHookResult:
        return PermissionHookResult(code=hook_code, hook_label="policy")

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", hook)
    client = AgentClient(
        permission_mode=cast(Any, mode),
        silent=True,
        permission_hooks=[HookDefinition(name="policy", on="permission")],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call(kind, title=f"Tool {kind}"),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == expected_outcome


def test_constructor_positional_compatibility_with_permission_mode(
    tmp_path: Path,
) -> None:
    client = AgentClient(True, True, False, project_root=tmp_path)
    assert client._auto_approve is True
    assert client._silent is True
    assert client._read_only is False
    assert client._permission_mode == "approve-all"

    agent = ACPAgent(tmp_path, "opencode", "default", True, True, True, True)
    assert agent._auto_approve is True
    assert agent._verbose is True
    assert agent._read_only is True
    assert agent._silent is True
    assert agent._permission_mode is None


def test_read_only_safe_kinds_include_search_kind() -> None:
    assert _READ_ONLY_SAFE_KINDS == frozenset({"read", "search"})


@pytest.mark.asyncio
async def test_read_only_search_kind_auto_approves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_prompt(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("read-only must not prompt for search")

    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", fail_prompt)
    client = AgentClient(read_only=True, silent=False, project_root=tmp_path)

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("search", title="Search codebase"),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "selected"
    assert resp.outcome.option_id == "allow"


@pytest.mark.parametrize(
    ("raw_kind", "title", "name", "expected"),
    [
        (None, "Read src/app.py", None, True),
        (None, "read_file", None, True),
        (None, "read-file", None, True),
        (None, "readFile", None, True),
        (None, "ReadFile", None, True),
        (None, "Search codebase", None, True),
        (None, "grep_search", None, True),
        (None, "glob", None, True),
        (None, "find_files", None, True),
        (None, "list_dir", None, True),
        (None, "inspect_state", None, True),
        (None, "view_file", None, True),
        (None, None, "grep_search", True),
        (None, "Read src/app.py", "read_file", True),
        (None, "README.md", None, False),
        (None, "README", None, False),
        (None, "Truncate log.txt", None, False),
        (None, "Edit README.md", None, False),
        (None, "Delete read_cache.json", None, False),
        (None, "Write search_index.json", None, False),
        (None, "Run grep foo", None, False),
        (None, "reader", None, False),
        (None, "read2", None, False),
        (None, "Read then edit", "edit_file", False),
        (None, "Read then edit", None, False),
        (None, "List then delete all files", None, False),
        (None, "Search and overwrite", None, False),
        (None, "ReadWrite", None, False),
        (None, "", None, False),
        (None, "   ", None, False),
        ("edit", "Read foo", None, False),
        ("unknown", "Read foo", None, False),
        ("read", "Edit foo", None, True),
        ("search", "Edit foo", None, True),
        ("", "Read src/app.py", None, True),
    ],
    ids=[
        "title-read-space",
        "title-read-underscore",
        "title-read-hyphen",
        "title-read-camel",
        "title-read-camel-capital",
        "title-search",
        "title-grep",
        "title-glob",
        "title-find",
        "title-list",
        "title-inspect",
        "title-view",
        "name-only",
        "both-safe",
        "readme-ext",
        "readme",
        "truncate",
        "edit-readme",
        "delete-read-cache",
        "write-search-index",
        "run-grep",
        "reader",
        "read-digit",
        "both-title-safe-name-unsafe",
        "title-safe-trailing-edit",
        "title-safe-trailing-delete",
        "title-safe-trailing-overwrite",
        "title-safe-trailing-camel-write",
        "empty-title",
        "whitespace-title",
        "explicit-edit-kind",
        "explicit-unknown-kind",
        "explicit-read-kind",
        "explicit-search-kind",
        "empty-kind-uses-heuristic",
    ],
)
def test_is_read_only_safe_request_leading_word_heuristic(
    raw_kind: str | None,
    title: str | None,
    name: str | None,
    expected: bool,
) -> None:
    assert _is_read_only_safe_request(raw_kind, title=title, name=name) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "title", "name", "expected_outcome"),
    [
        (None, "Read src/app.py", None, "selected"),
        (None, "grep_search", "grep_search", "selected"),
        (None, "README.md", None, "cancelled"),
        (None, "Truncate log.txt", None, "cancelled"),
        ("edit", "Read foo", None, "cancelled"),
    ],
    ids=[
        "omitted-read-title",
        "omitted-grep-name",
        "readme-substring",
        "truncate",
        "explicit-edit-kind",
    ],
)
async def test_read_only_leading_word_classification_in_request_permission(
    kind: str | None,
    title: str | None,
    name: str | None,
    expected_outcome: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_prompt(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("read-only must not prompt")

    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", fail_prompt)
    client = AgentClient(read_only=True, silent=False, project_root=tmp_path)

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call(kind, title=title, name=name),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == expected_outcome


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("\x00\x1f", r"\x00\x1f"),
        ("\x7f", r"\x7f"),
        ("\x80\x9b\x9f", r"\x80\x9b\x9f"),
        ("\u202e\u2066\u200b", r"\u202e\u2066\u200b"),
        ("\u2028\u2029", r"\u2028\u2029"),
        ("plain [bold] café", "plain [bold] café"),
    ],
    ids=["c0", "del", "c1", "unicode-cf", "unicode-zl-zp", "printable"],
)
def test_sanitize_terminal_text_escapes_control_chars(raw: str, expected: str) -> None:
    assert _sanitize_terminal_text(raw) == expected


@pytest.mark.asyncio
async def test_request_permission_sanitizes_control_chars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    async def capture_hook(
        event: Any, _hooks: Any, *, verbose: bool = False
    ) -> PermissionHookResult:
        captured["event"] = event
        return PermissionHookResult(code=2, hook_label="capture")

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", capture_hook)
    stream = StringIO()
    console = Console(
        file=stream,
        width=200,
        force_terminal=False,
        color_system=None,
        highlight=False,
    )
    monkeypatch.setattr("acpterm.acp_agent._console", console)

    raw_title = "Read \x1b[31m[red]secret[/red]\x9b\x07"
    raw_name = "ba\x1bsh\x9b"
    raw_kind = "read\x07\x1b"
    client = AgentClient(
        silent=False,
        auto_approve=True,
        permission_hooks=[HookDefinition(name="capture", on="permission")],
        project_root=tmp_path,
    )
    tool_call = _make_tool_call(raw_kind, title=raw_title, name=raw_name)

    resp = await client.request_permission(
        session_id="s1", tool_call=tool_call, options=[_make_option("allow")]
    )

    text = stream.getvalue()
    assert r"\x1b[31m" in text
    assert r"\x9b" in text
    assert r"\x07" in text
    assert "[red]secret[/red]" in text
    assert "\x1b" not in text
    assert "\x9b" not in text
    assert "\x07" not in text
    extra = captured["event"].extra
    assert extra["title"] == raw_title
    assert extra["name"] == raw_name
    assert extra["kind"] == raw_kind
    assert resp.outcome.outcome == "selected"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("verbose", "silent", "expected_verbose"),
    [
        pytest.param(False, False, False, id="default"),
        pytest.param(True, False, True, id="verbose"),
        pytest.param(True, True, False, id="silent-overrides-verbose"),
    ],
)
async def test_run_permission_hooks_forwards_verbose_only_when_enabled(
    verbose: bool,
    silent: bool,
    expected_verbose: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, bool] = {}

    async def capture(_event: Any, _hooks: Any, *, verbose: bool = False) -> None:
        captured["verbose"] = verbose

    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", capture)
    client = AgentClient(
        verbose=verbose,
        silent=silent,
        auto_approve=True,
        permission_hooks=[HookDefinition(name="capture", on="permission")],
        project_root=tmp_path,
    )

    await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("execute", title="Run tool"),
        options=[_make_option("allow")],
    )

    assert captured["verbose"] is expected_verbose


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("verbose", "expect_chatter"),
    [
        pytest.param(False, False, id="default"),
        pytest.param(True, True, id="verbose"),
    ],
)
async def test_interactive_permission_prompt_gates_hook_logs_by_verbose(
    verbose: bool,
    expect_chatter: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, _err = _capture_agent_consoles(monkeypatch)
    hook_stream = StringIO()
    monkeypatch.setattr(
        "acpterm.hooks._console",
        Console(
            file=hook_stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    _force_interactive_tty(monkeypatch)
    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", lambda *_a, **_kw: False)
    client = AgentClient(
        verbose=verbose,
        silent=False,
        permission_hooks=[
            HookDefinition(
                name="fallback-hook",
                on="permission",
                run="printf 'needs review' >&2; exit 2",
            )
        ],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call(
            "execute",
            title="Run shell",
            name="bash",
            raw_input={"command": "cat pyproject.toml"},
        ),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "cancelled"
    hooks_output = hook_stream.getvalue()
    prompt_output = out.getvalue()
    assert "── [perm] ──" in prompt_output
    assert "Hook (fallback-hook): needs review" in prompt_output
    if expect_chatter:
        assert "Evaluating permission hook 'fallback-hook'" in hooks_output
        assert (
            "Fallback requested by hook 'fallback-hook': needs review" in hooks_output
        )
    else:
        assert hooks_output == ""


@pytest.mark.asyncio
async def test_interactive_prompt_sanitizes_untrusted_fields_and_fallback_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = StringIO()
    monkeypatch.setattr(
        "acpterm.acp_agent._console",
        Console(
            file=stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    hook_stream = StringIO()
    monkeypatch.setattr(
        "acpterm.hooks._console",
        Console(
            file=hook_stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    _force_interactive_tty(monkeypatch)
    at_prompt: list[str] = []

    def confirm(_prompt: str, **_kwargs: object) -> bool:
        at_prompt.append(stream.getvalue())
        return False

    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", confirm)
    client = AgentClient(
        silent=False,
        permission_hooks=[
            HookDefinition(
                name="safe\x1b[31m[red]hook",
                on="permission",
                run="printf '\\033[31m[blue]blocked\\033[0m\\nneeds review' >&2; exit 2",
            )
        ],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call(
            "exec\x07ute",
            title="Run [red]shell[/red]\x1b",
            name="ba\x1bsh",
            raw_input={
                "command": "cat [bold]pyproject.toml[/bold]\x1b",
                "path": "src/[red]app.py[/red]\x1b",
            },
        ),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "cancelled"
    text = stream.getvalue()
    assert at_prompt == [text]
    assert "── [perm] ──" in text
    assert "Run [red]shell[/red]\\x1b" in text
    assert "[ba\\x1bsh]" in text
    assert "(exec\\x07ute)" in text
    assert "Command: cat [bold]pyproject.toml[/bold]\\x1b" in text
    assert "Path:    src/[red]app.py[/red]\\x1b" in text
    assert "Hook (safe\\x1b[31m[red]hook):" in text
    assert "[blue]blocked needs review" in text
    assert "\x1b" not in text
    assert "\x07" not in text
    assert hook_stream.getvalue() == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("silent", "output_format"),
    [
        pytest.param(True, "text", id="silent"),
        pytest.param(False, "json", id="json"),
        pytest.param(False, "quiet", id="quiet"),
    ],
)
async def test_silent_and_non_text_output_suppress_permission_chrome(
    silent: bool,
    output_format: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out, err = _capture_agent_consoles(monkeypatch)
    hook_stream = StringIO()
    monkeypatch.setattr(
        "acpterm.hooks._console",
        Console(
            file=hook_stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    _force_interactive_tty(monkeypatch)
    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", lambda *_a, **_kw: False)
    client = AgentClient(
        silent=silent,
        output_format=output_format,
        auto_approve=True,
        permission_hooks=[
            HookDefinition(
                name="fallback-hook",
                on="permission",
                run="printf 'needs review' >&2; exit 2",
            )
        ],
        project_root=tmp_path,
    )

    resp = await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call(
            "execute",
            title="Run shell",
            name="bash",
            raw_input={"command": "cat pyproject.toml"},
        ),
        options=[_make_option("allow")],
    )

    assert resp.outcome.outcome == "selected"
    assert out.getvalue() == ""
    assert err.getvalue() == ""
    assert hook_stream.getvalue() == ""


@pytest.mark.asyncio
async def test_request_permission_lock_serializes_concurrent_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    class _RecordingConsole:
        def print(self, message: str, **_kwargs: object) -> None:
            label = "first" if "first" in message else "second"
            events.append(f"print:{label}")

    async def yielding_hook(
        event: Any, _hooks: Any, *, verbose: bool = False
    ) -> PermissionHookResult:
        title = event.extra["title"]
        events.append(f"hook-start:{title}")
        if title == "first":
            await asyncio.sleep(0.02)
        events.append(f"hook-end:{title}")
        return PermissionHookResult(code=2, hook_label="capture")

    def fake_confirm(*_args: object, **_kwargs: object) -> bool:
        events.append("ask")
        return False

    monkeypatch.setattr("acpterm.acp_agent._console", _RecordingConsole())
    monkeypatch.setattr("acpterm.hooks.evaluate_permission_hook", yielding_hook)
    _force_interactive_tty(monkeypatch)
    monkeypatch.setattr("acpterm.acp_agent.Confirm.ask", fake_confirm)
    client = AgentClient(
        silent=False,
        permission_hooks=[HookDefinition(name="capture", on="permission")],
        project_root=tmp_path,
    )

    first = client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="first"),
        options=[_make_option("allow")],
    )
    second = client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("edit", title="second"),
        options=[_make_option("allow")],
    )

    results = await asyncio.gather(first, second)

    assert [result.outcome.outcome for result in results] == [
        "cancelled",
        "cancelled",
    ]
    assert events == [
        "hook-start:first",
        "hook-end:first",
        "print:first",
        "ask",
        "hook-start:second",
        "hook-end:second",
        "print:second",
        "ask",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["read", "write"])
async def test_fs_rejects_fifo_without_blocking(tmp_path: Path, operation: str) -> None:
    os.mkfifo(tmp_path / "pipe")
    client = AgentClient(project_root=tmp_path, silent=True)

    with pytest.raises(RequestError) as info:
        if operation == "read":
            await client.read_text_file(session_id="s", path="pipe")
        else:
            await client.write_text_file(session_id="s", path="pipe", content="data")

    assert info.value.code == -32602
    assert _error_data(info.value) == {
        "path": "pipe",
        "reason": "Special files are not supported",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file_type",
    [stat.S_IFSOCK, stat.S_IFBLK, stat.S_IFCHR],
    ids=["socket", "block-device", "char-device"],
)
@pytest.mark.parametrize("operation", ["read", "write"])
async def test_fs_rejects_mocked_special_file_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_type: int,
    operation: str,
) -> None:
    target = tmp_path / "special"
    target.write_text("data", encoding="utf-8")
    resolved_target = target.resolve()
    real_stat = Path.stat

    def fake_stat(self: Path, *, follow_symlinks: bool = True) -> Any:
        if self in (target, resolved_target):
            return SimpleNamespace(st_mode=file_type, st_nlink=1)
        return real_stat(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", fake_stat)
    client = AgentClient(project_root=tmp_path, silent=True)

    with pytest.raises(RequestError) as info:
        if operation == "read":
            await client.read_text_file(session_id="s", path="special")
        else:
            await client.write_text_file(session_id="s", path="special", content="new")

    assert info.value.code == -32602
    assert _error_data(info.value) == {
        "path": "special",
        "reason": "Special files are not supported",
    }
    assert target.read_text(encoding="utf-8") == "data"


@pytest.mark.asyncio
async def test_fs_rejects_hardlinked_write_and_allows_read(
    tmp_path: Path,
) -> None:
    original = tmp_path / "original.txt"
    original.write_text("original", encoding="utf-8")
    os.link(original, tmp_path / "link.txt")
    client = AgentClient(project_root=tmp_path, silent=True)

    with pytest.raises(RequestError) as info:
        await client.write_text_file(session_id="s", path="link.txt", content="pwned")

    assert info.value.code == -32602
    assert _error_data(info.value) == {
        "path": "link.txt",
        "reason": "Refusing to write to hardlinked file",
    }
    assert original.read_text(encoding="utf-8") == "original"
    assert (tmp_path / "link.txt").read_text(encoding="utf-8") == "original"

    response = await client.read_text_file(session_id="s", path="link.txt")

    assert response.content == "original"


@pytest.mark.asyncio
async def test_agent_start_enable_fs_false_advertises_no_fs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response()
    conn.new_session.return_value = _session_response("fresh")
    conn._conn = SimpleNamespace(send_request=AsyncMock(), add_observer=MagicMock())
    _install_start_harness(monkeypatch, conn)
    captured: dict[str, Any] = {}

    class _RecordingClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("acpterm.acp_agent.AgentClient", _RecordingClient)
    agent = ACPAgent(project_root=tmp_path, silent=True, enable_fs=False)

    await agent.start(load_existing=False)

    initialize_call = conn.initialize.await_args
    assert initialize_call is not None
    capabilities = initialize_call.kwargs["client_capabilities"]
    assert capabilities.fs.read_text_file is False
    assert capabilities.fs.write_text_file is False
    assert captured["enable_fs"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["read", "write"])
@pytest.mark.parametrize("read_only", [False, True], ids=["writable", "read-only"])
async def test_client_enable_fs_false_raises_method_not_found(
    tmp_path: Path, operation: str, read_only: bool
) -> None:
    client = AgentClient(
        project_root=tmp_path,
        silent=True,
        enable_fs=False,
        read_only=read_only,
    )

    with pytest.raises(RequestError) as info:
        if operation == "read":
            await client.read_text_file(session_id="s", path="missing.txt", limit=-1)
        else:
            await client.write_text_file(session_id="s", path="file.txt", content="x")

    assert info.value.code == -32601


@pytest.mark.asyncio
async def test_initialize_response_retained_and_reset_on_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    init_resp = _init_response()
    conn.initialize.return_value = init_resp
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)
    agent = ACPAgent(project_root=tmp_path, silent=True)

    assert agent.initialize_response is None

    await agent.start(load_existing=False)

    assert agent.initialize_response is init_resp

    await agent.stop()

    assert agent.initialize_response is None


@pytest.mark.asyncio
async def test_initialize_response_probe_creates_no_session_or_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = _FakeConnection()
    init_resp = _init_response()
    conn.initialize.return_value = init_resp
    _install_start_harness(monkeypatch, conn)
    get_saved = MagicMock()
    cache_store = MagicMock()
    store_save = MagicMock()
    monkeypatch.setattr("acpterm.acp_agent.get_saved_session", get_saved)
    monkeypatch.setattr("acpterm.agent_cache.store", cache_store)
    monkeypatch.setattr("acpterm.session_store.save", store_save)
    agent = ACPAgent(project_root=tmp_path, silent=True)

    await agent.start(load_existing=False, create_if_missing=False)

    assert agent.initialize_response is init_resp
    assert agent.session_id is None
    conn.new_session.assert_not_awaited()
    conn.load_session.assert_not_awaited()
    conn.resume_session.assert_not_awaited()
    conn.fork_session.assert_not_awaited()
    get_saved.assert_not_called()
    cache_store.assert_not_called()
    store_save.assert_not_called()


def test_acp_agent_print_warning_escapes_rich_markup_and_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = StringIO()
    monkeypatch.setattr(
        "acpterm.acp_agent._console",
        Console(
            file=stream,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    agent = ACPAgent(project_root=tmp_path, silent=False)

    agent._print_warning("Model '[red]evil[/red]\x1b[31m\u202e' not found")

    rendered = stream.getvalue()
    assert "\x1b" not in rendered
    assert "\u202e" not in rendered
    assert "[red]evil[/red]" in rendered
    assert r"\x1b[31m\u202e" in rendered


@pytest.mark.asyncio
async def test_permission_prompt_unavailable_error_sanitizes_title_and_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("acpterm.acp_agent._can_prompt_interactively", lambda: False)
    client = AgentClient(
        silent=False,
        project_root=tmp_path,
        non_interactive_permissions="fail",
    )

    await client.request_permission(
        session_id="s1",
        tool_call=_make_tool_call("exec\x1b[31m", title="run\n\u202ecmd"),
        options=[_make_option("allow")],
    )

    err = client.permission_prompt_error
    assert err is not None
    message = str(err)
    assert "\x1b" not in message
    assert "\u202e" not in message
    assert r"run\x0a\u202ecmd" in message
    assert r"exec\x1b[31m" in message


def test_interactive_permission_prompt_bounds_long_fields_and_sanitizes_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = StringIO()
    monkeypatch.setattr(
        "acpterm.acp_agent._console",
        Console(
            file=stream,
            width=2000,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    client = AgentClient(silent=False, project_root=tmp_path)
    long_command = "a" * 600
    long_path = "/" + "b" * 600

    client._print_interactive_permission_prompt(
        title="shell",
        name="bash",
        kind_str="execute",
        command=long_command,
        target_path=long_path,
        hook_result=PermissionHookResult(
            code=2,
            hook_label="policy",
            reason="needs review\x1b[31m\n[red]tag[/red]\u202e",
        ),
    )

    rendered = stream.getvalue()
    assert "... (truncated, 600 chars total)" in rendered
    assert "... (truncated, 601 chars total)" in rendered
    assert "\x1b" not in rendered
    assert "\u202e" not in rendered
    assert "[red]tag[/red]" in rendered
    assert r"\x1b[31m\x0a[red]tag[/red]\u202e" in rendered


def test_suppressing_json_stream_observer_evicts_terminal_and_caps_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from acp.connection import StreamDirection, StreamEvent

    from acpterm.acp_agent import (
        _MAX_CACHED_TOOL_CALLS,
        _SuppressingJsonStreamObserver,
    )

    emitted: list[dict[str, Any]] = []
    monkeypatch.setattr("acpterm.acp_agent.emit_json_message", emitted.append)
    observer = _SuppressingJsonStreamObserver()

    # Start a read tool call, then complete it — final update must still be
    # redacted, and the entry must be evicted afterward.
    observer(
        StreamEvent(
            direction=StreamDirection.INCOMING,
            message={
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc-1",
                        "kind": "read",
                        "title": "Read file",
                        "status": "in_progress",
                    }
                },
            },
        )
    )
    assert "tc-1" in observer._tool_calls

    observer(
        StreamEvent(
            direction=StreamDirection.INCOMING,
            message={
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "tc-1",
                        "status": "completed",
                        "rawOutput": "secret contents",
                    }
                },
            },
        )
    )
    assert "tc-1" not in observer._tool_calls
    assert "secret contents" not in str(emitted[-1])

    # Cap both _tool_calls and _pending_read_request_ids at _MAX_CACHED_TOOL_CALLS.
    for idx in range(_MAX_CACHED_TOOL_CALLS + 20):
        observer(
            StreamEvent(
                direction=StreamDirection.INCOMING,
                message={
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "update": {
                            "sessionUpdate": "tool_call",
                            "toolCallId": f"open-{idx}",
                            "kind": "read",
                            "status": "in_progress",
                        }
                    },
                },
            )
        )
        observer(
            StreamEvent(
                direction=StreamDirection.INCOMING,
                message={
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "fs/read_text_file",
                    "params": {"path": "x"},
                },
            )
        )

    assert len(observer._tool_calls) == _MAX_CACHED_TOOL_CALLS
    assert "open-0" not in observer._tool_calls
    assert len(observer._pending_read_request_ids) == _MAX_CACHED_TOOL_CALLS
    assert 0 not in observer._pending_read_request_ids


@pytest.mark.asyncio
async def test_start_resolves_saved_session_from_nested_git_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acpterm import session_store

    monkeypatch.setattr(
        "acpterm.session_store.SESSIONS_FILE", tmp_path / "state" / "sessions.json"
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)
    session_store.save("opencode", str(repo), "sid-root", "default")
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(load_session=True)
    conn.load_session.return_value = _session_response("sid-root")
    _install_start_harness(monkeypatch, conn)

    agent = ACPAgent(project_root=nested, silent=True)
    await agent.start(load_existing=True)

    assert agent.session_id == "sid-root"
    conn.load_session.assert_awaited_once()
    conn.new_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_start_removes_stale_session_from_nested_git_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from acpterm import session_store

    monkeypatch.setattr(
        "acpterm.session_store.SESSIONS_FILE", tmp_path / "state" / "sessions.json"
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)
    session_store.save("opencode", str(repo), "sid-stale", "default")
    conn = _FakeConnection()
    conn.initialize.return_value = _init_response(
        resume=acp_schema.SessionResumeCapabilities()
    )
    conn.resume_session.side_effect = RequestError.method_not_found("session/resume")
    conn.new_session.return_value = _session_response("fresh")
    _install_start_harness(monkeypatch, conn)

    agent = ACPAgent(project_root=nested, silent=True)
    await agent.start(load_existing=True)

    assert agent.session_id == "fresh"
    assert session_store.get_entry("opencode", str(repo), "default") is None
    assert session_store.list_sessions(agent_name="opencode", cwd=str(nested)) == []
