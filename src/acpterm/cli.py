from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Iterable
import contextlib
from dataclasses import dataclass
from datetime import datetime, timedelta, UTC
from enum import IntEnum
import json
from pathlib import Path
import signal
import sys
from typing import Annotated, Any, Literal, NoReturn
import warnings

from acp import schema as acp_schema
from acp.exceptions import RequestError
from rich.console import Console
from rich.markup import escape
from rich.table import Table
import typer

from . import (
    agent_cache,
    config as config_module,
    sandbox as sandbox_module,
    session_store,
)
from .acp_agent import (
    _is_method_not_found,
    _sanitize_terminal_text,
    _supports_close_session,
    _supports_delete_session,
    _supports_fork,
    _supports_list_sessions,
    _supports_load_session,
    _supports_resume,
    _supports_session_title,
    ACPAgent,
    AgentClient,
    PermissionPromptUnavailableError,
    PermissionStats,
    validate_config_option_value,
)
from .config import (
    McpServer,
    NonInteractivePermissions,
    OutputFormat,
    parse_mcp_servers,
    PermissionMode,
    resolve_agent_sandbox,
)
from .output import SessionUpdate
from .sandbox import (
    probe_sandbox,
    SandboxBackend,
    SandboxConfig,
    SandboxOverride,
)
from .transcript import TranscriptRecorder


class ExitCode(IntEnum):
    """Stable process exit codes for CLI callers."""

    SUCCESS = 0
    RUNTIME_ERROR = 1
    USAGE_ERROR = 2
    TIMEOUT = 3
    SESSION_NOT_FOUND = 4
    PERMISSION_DENIED = 5
    INTERRUPTED = 130


app = typer.Typer(
    name="acpterm",
    no_args_is_help=True,
    epilog="Permission policy option: --non-interactive-permissions (deny|fail).",
)
_console = Console(highlight=False)
_err_console = Console(stderr=True, highlight=False, soft_wrap=True)

models_app = typer.Typer(help="Model discovery and control")
app.add_typer(models_app, name="models")

modes_app = typer.Typer(help="Session mode discovery and control")
app.add_typer(modes_app, name="modes")

config_app = typer.Typer(help="Configuration management")
app.add_typer(config_app, name="config")

options_app = typer.Typer(help="Session config option discovery and control")
app.add_typer(options_app, name="options")

commands_app = typer.Typer(help="Discover available slash commands")
app.add_typer(commands_app, name="commands")

sessions_app = typer.Typer(help="Session management")
app.add_typer(sessions_app, name="sessions")


def _run_async[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def _emit_error(error: object, *, quiet: bool = False) -> None:
    """Report an error diagnostic, collapsing multiline messages in quiet mode."""
    if quiet:
        message = " ".join(str(error).splitlines())
        _err_console.print(f"error: {message}", markup=False)
    else:
        _console.print(f"[red]\\[error][/red] {escape(str(error))}")


def _emit_json(payload: object) -> None:
    """Write a single formatted JSON document to stdout without Rich rendering."""
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _emit_lines(lines: Iterable[str]) -> None:
    """Write plain lines to stdout without Rich markup or ANSI escapes.

    Preserves literal tab delimiters used by TSV quiet output while escaping
    control, newline, and Unicode format characters within each field.
    """
    for line in lines:
        safe_line = "\t".join(
            _sanitize_terminal_text(part) for part in line.split("\t")
        )
        sys.stdout.write(f"{safe_line}\n")


def _parse_config_overrides(
    config: list[str] | None, *, quiet: bool = False
) -> dict[str, str] | None:
    """Parse repeatable ``--config key=value`` entries into a mapping."""
    if not config:
        return None
    overrides: dict[str, str] = {}
    for raw in config:
        key, separator, value = raw.partition("=")
        key = key.strip()
        if not separator or not key:
            _emit_error(
                f"Invalid --config value '{raw}'. Expected key=value.",
                quiet=quiet,
            )
            raise typer.Exit(code=ExitCode.USAGE_ERROR)
        overrides[key] = value
    return overrides


def _pick_agent(agent: str | None, default_agent: str | None) -> str | None:
    """Return agent or configured default; None if unspecified."""
    return agent or default_agent


def _resolve_agent(agent: str | None) -> str | None:
    """Resolve the effective agent name from flag or config default."""
    from .config import Config

    return _pick_agent(agent, Config.load().default_agent)


def _resolve_permission_mode(
    cli_mode: PermissionMode | None,
    *,
    read_only: bool,
    config_default: PermissionMode | None,
) -> PermissionMode | None:
    """Resolve the effective permission mode from CLI flags and config default.

    ``--read-only`` is a capability boundary that overrides any configured
    permission mode. Otherwise explicit CLI permission flags win over config.
    """
    if read_only:
        return None
    if cli_mode is not None:
        return cli_mode
    return config_default


def _resolve_non_interactive_permissions(
    cli_policy: NonInteractivePermissions | None,
    *,
    config_default: NonInteractivePermissions,
) -> NonInteractivePermissions:
    """Resolve the non-interactive permission policy (CLI overrides config)."""
    if cli_policy is not None:
        return cli_policy
    return config_default


def _resolve_output_format(
    cli_format: OutputFormat | None,
    *,
    config_default: OutputFormat,
) -> OutputFormat:
    """Resolve the effective output format from CLI flag and config default."""
    if cli_format is not None:
        return cli_format
    return config_default


def _resolve_suppress_reads(
    cli_value: bool | None,
    *,
    config_default: bool,
) -> bool:
    """Resolve the effective read-output suppression from CLI flag and config."""
    if cli_value is not None:
        return cli_value
    return config_default


_DEFAULT_RESOLVE_AGENT_SANDBOX = resolve_agent_sandbox
_DEFAULT_PROBE_SANDBOX = probe_sandbox


def _build_sandbox_override(
    sandbox: SandboxBackend | None = None,
    sandbox_image: str | None = None,
    sandbox_ro: list[str] | None = None,
    sandbox_rw: list[str] | None = None,
) -> SandboxOverride | None:
    """Build a sparse CLI sandbox override, omitting unset fields."""
    fields: dict[str, object] = {}
    if sandbox is not None:
        fields["backend"] = sandbox
    if sandbox_image is not None:
        fields["image"] = sandbox_image
    if sandbox_ro:
        fields["extra_ro_paths"] = list(sandbox_ro)
    if sandbox_rw:
        fields["extra_rw_paths"] = list(sandbox_rw)
    if not fields:
        return None
    return SandboxOverride.model_validate(fields)


def _validate_effective_sandbox(effective: SandboxConfig) -> None:
    if effective.image is not None and "\x00" in effective.image:
        msg = "sandbox.image must not contain NUL bytes"
        raise ValueError(msg)
    for field_name in (
        "masked_paths",
        "agent_rw_paths",
        "extra_ro_paths",
        "extra_rw_paths",
    ):
        if any("\x00" in raw for raw in getattr(effective, field_name)):
            msg = f"sandbox.{field_name} entries must not contain NUL bytes"
            raise ValueError(msg)


def _preflight_sandbox(
    agent_binary: str,
    sandbox_override: SandboxOverride | None,
    *,
    quiet: bool = False,
) -> None:
    """Validate effective sandbox settings and probe the backend before spawning."""
    resolver = resolve_agent_sandbox
    if resolver is _DEFAULT_RESOLVE_AGENT_SANDBOX:
        resolver = config_module.resolve_agent_sandbox
    try:
        effective = resolver(agent_binary, override=sandbox_override)
        _validate_effective_sandbox(effective)
    except ValueError as exc:
        _emit_error(exc, quiet=quiet)
        raise typer.Exit(code=ExitCode.USAGE_ERROR) from None
    except RuntimeError as exc:
        _emit_error(exc, quiet=quiet)
        raise typer.Exit(code=ExitCode.RUNTIME_ERROR) from None
    if effective.backend == "none":
        return
    probe_fn = probe_sandbox
    if probe_fn is _DEFAULT_PROBE_SANDBOX:
        probe_fn = sandbox_module.probe_sandbox
    try:
        probe = probe_fn(effective)
    except ValueError as exc:
        _emit_error(exc, quiet=quiet)
        raise typer.Exit(code=ExitCode.USAGE_ERROR) from None
    if not probe.ok:
        message = (
            f"{probe.detail}\n{probe.remediation}"
            if probe.remediation
            else probe.detail
        )
        _emit_error(message, quiet=quiet)
        raise typer.Exit(code=ExitCode.RUNTIME_ERROR)


def _effective_output_format(ctx: typer.Context) -> OutputFormat:
    """Resolve the effective output format for the active CLI invocation."""
    from .config import Config

    return _resolve_output_format(
        ctx.obj.get("format"), config_default=Config.load().format
    )


def _require_agent(ctx: typer.Context) -> str:
    """Return the resolved agent or exit when none was specified."""
    agent_binary = ctx.obj.get("agent")
    if not agent_binary:
        typer.echo(
            "Error: no agent specified. Pass `-a/--agent` or set `default_agent` "
            "in ~/.acpterm/config.json.",
            err=True,
        )
        raise typer.Exit(code=ExitCode.USAGE_ERROR)
    return agent_binary


def _reject_json_constant(value: str) -> NoReturn:
    msg = f"invalid JSON constant {value!r}"
    raise ValueError(msg)


def _load_mcp_config(
    path: Path | None,
    base_dir: Path,
) -> list[McpServer] | None:
    """Parse a JSON MCP config file, resolving relative paths against base_dir.

    Raises:
        ValueError: If the path does not name a readable file, the JSON is
            invalid, or the file contains no valid MCP server definitions.
    """
    if path is None:
        return None
    resolved = path if path.is_absolute() else base_dir / path
    if not resolved.exists():
        msg = f"Path '{resolved}' does not exist."
        raise ValueError(msg)
    if not resolved.is_file():
        msg = f"Path '{resolved}' is not a file."
        raise ValueError(msg)
    try:
        text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"Could not read MCP config file '{resolved}': {exc}"
        raise ValueError(msg) from exc
    try:
        raw = json.loads(text, parse_constant=_reject_json_constant)
    except ValueError as exc:
        msg = f"Invalid JSON in MCP config file '{resolved}': {exc}"
        raise ValueError(msg) from exc
    try:
        servers = parse_mcp_servers(raw)
    except ValueError as exc:
        msg = f"Invalid MCP config file '{resolved}': {exc}"
        raise ValueError(msg) from exc
    if not servers:
        msg = f"MCP config file '{resolved}' contains no valid MCP server entries."
        raise ValueError(msg)
    return servers


def complete_agent(incomplete: str) -> list[str]:
    from .config import Config

    try:
        config = Config.load()
        agents = list(config.agents.keys())
    except Exception:
        agents = ["opencode", "kiro"]
    return [a for a in agents if a.startswith(incomplete)]


def complete_session(ctx: typer.Context, incomplete: str) -> list[str]:
    raw_cwd = ctx.params.get("cwd")
    if raw_cwd is None and ctx.parent is not None:
        raw_cwd = ctx.parent.params.get("cwd")
    cwd = str(Path.cwd().absolute())
    if raw_cwd:
        resolved = Path(raw_cwd).resolve()
        if resolved.is_dir():
            cwd = str(resolved)
    sessions = session_store.list_sessions(cwd=cwd)
    names = list({s.get("name", "") for s in sessions if s.get("name")})
    return [n for n in names if n.startswith(incomplete)]


def _resolve_fork_source(agent_binary: str, cwd: str, source: str) -> str:
    """Resolve ``--fork`` to a session ID, preferring a saved session name."""
    saved_id = session_store.get(agent_binary, cwd, source)
    return saved_id or source


def complete_model(ctx: typer.Context, incomplete: str) -> list[str]:
    agent_binary = _resolve_agent(ctx.params.get("agent"))
    if not agent_binary:
        return []
    co_opts = agent_cache.get_config_options(agent_binary) or []
    models = []
    for opt in co_opts:
        if opt.get("id") == "model":
            models = [o["id"] for o in opt.get("options", []) if o.get("id")]
    if not models:
        from .config import Config

        with contextlib.suppress(Exception):
            config = Config.load()
            models = [m["id"] for m in config.get_agent_models(agent_binary)]
    return [m for m in models if m.startswith(incomplete)]


def complete_mode(ctx: typer.Context, incomplete: str) -> list[str]:
    agent_binary = _resolve_agent(ctx.params.get("agent"))
    if not agent_binary:
        return []
    cached_modes = agent_cache.get_modes(agent_binary)
    modes = []
    if cached_modes and cached_modes.get("available_modes"):
        modes = [m["id"] for m in cached_modes["available_modes"] if m.get("id")]
    return [m for m in modes if m.startswith(incomplete)]


@app.callback()
def callback(
    ctx: typer.Context,
    agent: Annotated[
        str | None,
        typer.Option(
            "-a",
            "--agent",
            help="ACP agent binary name",
            autocompletion=complete_agent,
        ),
    ] = None,
    session: Annotated[
        str | None,
        typer.Option(
            "-s",
            "--session",
            help="Session name",
            autocompletion=complete_session,
        ),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option("-r", "--resume", help="Resume the most recently used session"),
    ] = False,
    auto_yes: Annotated[
        bool,
        typer.Option(
            "-y",
            "--yes",
            "--approve-all",
            help="Auto-approve all permission requests",
        ),
    ] = False,
    approve_reads: Annotated[
        bool,
        typer.Option(
            "--approve-reads",
            help="Auto-approve read and search permission requests",
        ),
    ] = False,
    deny_all: Annotated[
        bool,
        typer.Option("--deny-all", help="Deny all permission requests"),
    ] = False,
    verbose: Annotated[
        bool, typer.Option("-v", "--verbose", help="Show raw agent JSON-RPC responses")
    ] = False,
    cwd: Annotated[
        Path | None,
        typer.Option(
            "-C",
            "--cwd",
            help="Working directory for the agent and session lookup",
            exists=True,
            file_okay=False,
            dir_okay=True,
            resolve_path=True,
        ),
    ] = None,
    add_dir: Annotated[
        list[Path] | None,
        typer.Option(
            "--add-dir",
            help="Additional workspace directory the agent may read (repeatable)",
            exists=True,
            file_okay=False,
            dir_okay=True,
            resolve_path=True,
        ),
    ] = None,
    mcp_config: Annotated[
        Path | None,
        typer.Option(
            "--mcp-config",
            help="Path to a JSON file containing an array of MCP server definitions",
            file_okay=True,
            dir_okay=False,
            resolve_path=False,
        ),
    ] = None,
    read_only: Annotated[
        bool,
        typer.Option(
            "--read-only",
            help="Run agent in read-only mode (disables file modifications)",
        ),
    ] = False,
    no_fs: Annotated[
        bool,
        typer.Option(
            "--no-fs",
            help="Disable client filesystem capabilities (fs/read_text_file and fs/write_text_file)",
        ),
    ] = False,
    model: Annotated[
        str | None,
        typer.Option(
            "-m",
            "--model",
            help="Active model override for the session",
            autocompletion=complete_model,
        ),
    ] = None,
    mode: Annotated[
        str | None,
        typer.Option(
            "--mode",
            help="Active mode override for the session",
            autocompletion=complete_mode,
        ),
    ] = None,
    output_format: Annotated[
        Literal["text", "quiet", "json"] | None,
        typer.Option(
            "--format",
            help="Output format for prompt and list/show commands (text, quiet, or json)",
        ),
    ] = None,
    json_strict: Annotated[
        bool,
        typer.Option(
            "--json-strict",
            help="Suppress non-error informational stderr output (requires json format)",
        ),
    ] = False,
    suppress_reads: Annotated[
        bool | None,
        typer.Option(
            "--suppress-reads/--no-suppress-reads",
            help="Suppress read-like tool output and fs/read_text_file payloads in text and json modes",
        ),
    ] = None,
    non_interactive_permissions: Annotated[
        Literal["deny", "fail"] | None,
        typer.Option(
            "--non-interactive-permissions",
            help="Policy when interactive permission prompting is unavailable (deny or fail)",
        ),
    ] = None,
    sandbox: Annotated[
        Literal["none", "bwrap", "podman"] | None,
        typer.Option(
            "--sandbox",
            help="OS sandbox backend (none, bwrap, or podman); overrides config.json",
        ),
    ] = None,
    sandbox_image: Annotated[
        str | None,
        typer.Option(
            "--sandbox-image",
            help="Container image for the podman backend (overrides sandbox.image)",
        ),
    ] = None,
    sandbox_ro: Annotated[
        list[str] | None,
        typer.Option(
            "--sandbox-ro",
            help="Additional read-only mount path for OS sandboxing (repeatable)",
        ),
    ] = None,
    sandbox_rw: Annotated[
        list[str] | None,
        typer.Option(
            "--sandbox-rw",
            help="Additional read-write mount path for OS sandboxing (repeatable)",
        ),
    ] = None,
) -> None:
    selected_permission_flags = [
        label
        for label, enabled in (
            ("--approve-all", auto_yes),
            ("--approve-reads", approve_reads),
            ("--deny-all", deny_all),
            ("--read-only", read_only),
        )
        if enabled
    ]
    if len(selected_permission_flags) > 1:
        raise typer.BadParameter(
            "Cannot combine permission flags: "
            + " and ".join(selected_permission_flags)
            + "."
        )
    cli_permission_mode: PermissionMode | None = None
    if auto_yes:
        cli_permission_mode = "approve-all"
    elif approve_reads:
        cli_permission_mode = "approve-reads"
    elif deny_all:
        cli_permission_mode = "deny-all"

    from .config import Config

    config = Config.load()
    effective_format = _resolve_output_format(
        output_format, config_default=config.format
    )
    effective_non_interactive_permissions = _resolve_non_interactive_permissions(
        non_interactive_permissions,
        config_default=config.non_interactive_permissions,
    )
    if json_strict and effective_format != "json":
        raise typer.BadParameter(
            '--json-strict requires --format json or config format "json".'
        )

    project_root = cwd.resolve() if cwd is not None else Path.cwd()
    additional_directories = (
        list(dict.fromkeys(add_dir)) if add_dir is not None else None
    )
    try:
        cli_mcp_servers = _load_mcp_config(mcp_config, base_dir=project_root)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="'--mcp-config'") from exc
    mcp_servers = cli_mcp_servers if cli_mcp_servers is not None else config.mcp_servers
    resolved_agent = _resolve_agent(agent)
    resolved_session = session
    if resume and resolved_agent:
        latest = session_store.get_latest(resolved_agent, str(project_root.absolute()))
        if latest:
            resolved_session = latest["name"]
            if verbose and effective_format == "text":
                _console.print(
                    f"[dim]Resuming last session: '{resolved_session}'[/dim]"
                )
        else:
            resolved_session = session or "default"

    ctx.ensure_object(dict)
    ctx.obj["agent"] = resolved_agent
    ctx.obj["session_name"] = resolved_session or "default"
    ctx.obj["resume"] = resume
    ctx.obj["cwd"] = project_root
    ctx.obj["additional_directories"] = additional_directories
    ctx.obj["mcp_servers"] = mcp_servers
    ctx.obj["auto_yes"] = auto_yes
    ctx.obj["approve_reads"] = approve_reads
    ctx.obj["deny_all"] = deny_all
    ctx.obj["permission_mode"] = cli_permission_mode
    ctx.obj["verbose"] = verbose
    ctx.obj["read_only"] = read_only
    ctx.obj["no_fs"] = no_fs
    ctx.obj["model"] = model
    ctx.obj["mode"] = mode
    ctx.obj["format"] = output_format
    ctx.obj["json_strict"] = json_strict
    ctx.obj["suppress_reads"] = suppress_reads
    ctx.obj["non_interactive_permissions"] = effective_non_interactive_permissions
    ctx.obj["sandbox_override"] = _build_sandbox_override(
        sandbox=sandbox,
        sandbox_image=sandbox_image,
        sandbox_ro=sandbox_ro,
        sandbox_rw=sandbox_rw,
    )


def _export_transcript(
    export_path: Path,
    recorder: TranscriptRecorder,
    *,
    announce: bool = True,
    quiet: bool = False,
) -> bool:
    """Write the recorded Markdown transcript to disk."""
    try:
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(recorder.to_markdown(), encoding="utf-8")
        if announce and not quiet:
            _console.print(
                f"\n[green][success][/green] Transcript exported to {export_path}"
            )
        return True
    except Exception as e:
        _emit_error(f"Failed to export transcript: {e}", quiet=quiet)
        return False


def _accumulate_permission_stats(
    total: PermissionStats,
    agent: object,
) -> PermissionStats:
    """Add an agent's per-turn permission stats to the invocation total."""
    stats = getattr(agent, "permission_stats", None)
    if not isinstance(stats, PermissionStats):
        return total
    return PermissionStats(
        approved=total.approved + stats.approved,
        denied=total.denied + stats.denied,
    )


async def _run_prompt(
    agent_binary: str,
    prompt_text: str,
    session_name: str = "default",
    auto_yes: bool = False,
    permission_mode: PermissionMode | None = None,
    target_session_id: str | None = None,
    fork_from: str | None = None,
    persist: bool = False,
    verbose: bool = False,
    read_only: bool = False,
    resources: list[Path] | None = None,
    export: Path | None = None,
    model_override: str | None = None,
    mode_override: str | None = None,
    on_turn_end: str | None = None,
    chain_prompt: str | None = None,
    on_permission: str | None = None,
    project_root: Path | None = None,
    additional_directories: list[Path] | None = None,
    mcp_servers: list[McpServer] | None = None,
    config_overrides: dict[str, str] | None = None,
    enable_fs: bool = True,
    output_format: OutputFormat | None = None,
    json_strict: bool = False,
    suppress_reads: bool | None = None,
    non_interactive_permissions: NonInteractivePermissions | None = None,
    sandbox_override: SandboxOverride | None = None,
) -> None:
    from .config import Config
    from .hooks import HookDefinition, HookEvent, run_hooks

    project_root = project_root or Path.cwd()
    recorder = TranscriptRecorder(prompt_text, resources=resources) if export else None

    # Collect configured and CLI-provided hooks
    config = Config.load()
    effective_format = _resolve_output_format(
        output_format, config_default=config.format
    )
    effective_suppress_reads = _resolve_suppress_reads(
        suppress_reads, config_default=config.suppress_reads
    )
    effective_non_interactive_permissions = _resolve_non_interactive_permissions(
        non_interactive_permissions,
        config_default=config.non_interactive_permissions,
    )
    quiet = effective_format != "text"
    hooks = list(config.hooks)

    if on_turn_end:
        hooks.append(HookDefinition(on="turn_end", run=on_turn_end))
    if chain_prompt:
        hooks.append(HookDefinition(on="turn_end", chain_prompt=chain_prompt))
    if on_permission:
        hooks.append(HookDefinition(on="permission", run=on_permission))

    permission_hooks = [h for h in hooks if h.on == "permission"]
    tool_call_hooks = [h for h in hooks if h.on == "tool_call"]

    cli_permission_mode = (
        permission_mode
        if permission_mode is not None
        else ("approve-all" if auto_yes else None)
    )
    effective_permission_mode = _resolve_permission_mode(
        cli_permission_mode,
        read_only=read_only,
        config_default=config.default_permissions,
    )

    _preflight_sandbox(agent_binary, sandbox_override, quiet=quiet)
    agent = ACPAgent(
        project_root=project_root,
        agent_binary=agent_binary,
        session_name=session_name,
        auto_approve=effective_permission_mode == "approve-all",
        permission_mode=effective_permission_mode,
        non_interactive_permissions=effective_non_interactive_permissions,
        verbose=verbose,
        read_only=read_only,
        transcript_recorder=recorder,
        permission_hooks=permission_hooks,
        additional_directories=additional_directories,
        mcp_servers=mcp_servers,
        tool_call_hooks=tool_call_hooks,
        enable_fs=enable_fs,
        output_format=effective_format,
        json_strict=json_strict,
        suppress_reads=effective_suppress_reads,
        sandbox=sandbox_override,
    )
    sigterm = getattr(signal, "SIGTERM", None)
    sigterm_loop: asyncio.AbstractEventLoop | None = None
    if sigterm is not None:
        try:
            loop = asyncio.get_running_loop()
            current_task = asyncio.current_task()
            if current_task is not None:
                cancellation_requested = False

                def _cancel_on_sigterm() -> None:
                    nonlocal cancellation_requested
                    if not cancellation_requested:
                        cancellation_requested = True
                        current_task.cancel()

                loop.add_signal_handler(sigterm, _cancel_on_sigterm)
                sigterm_loop = loop
        except (NotImplementedError, ValueError, RuntimeError):
            sigterm_loop = None

    try:
        try:
            await agent.start(
                target=target_session_id,
                load_existing=persist,
                fork_from=fork_from,
                model_override=model_override,
                mode_override=mode_override,
                config_overrides=config_overrides,
            )
        except (ValueError, RuntimeError, RequestError, OSError) as e:
            _emit_error(e, quiet=quiet)
            raise typer.Exit(code=ExitCode.RUNTIME_ERROR) from None

        # Persist before the first turn so an interrupted or failed prompt keeps the session.
        if persist and agent.session_id:
            session_store.save(
                agent_binary,
                str(project_root.absolute()),
                agent.session_id,
                session_name,
            )

        import time

        permission_stats = PermissionStats()
        start_time = time.monotonic()
        try:
            stop_reason = await agent.send_prompt(prompt_text, resources=resources)
        except PermissionPromptUnavailableError as e:
            _emit_error(e, quiet=quiet)
            raise typer.Exit(code=ExitCode.PERMISSION_DENIED) from None
        except (ValueError, RuntimeError, RequestError, OSError) as e:
            _emit_error(e, quiet=quiet)
            raise typer.Exit(code=ExitCode.RUNTIME_ERROR) from None
        permission_stats = _accumulate_permission_stats(permission_stats, agent)
        duration_seconds = time.monotonic() - start_time
        if recorder:
            recorder.set_duration(duration_seconds)

        # Write initial transcript before turn_end hooks so hooks can inspect it.
        exported_ok = False
        if export and recorder and hooks:
            exported_ok = _export_transcript(
                export, recorder, announce=False, quiet=quiet
            )

        # Collect turn_end hooks
        if hooks:
            event = HookEvent(
                event_type="turn_end",
                session_id=agent.session_id,
                agent_name=agent_binary,
                stop_reason=stop_reason,
                transcript_path=export,
                prompt_text=prompt_text,
                duration_seconds=duration_seconds,
                cwd=project_root,
            )
            chained = await run_hooks(event, hooks, verbose=verbose)
            for next_prompt in chained:
                if not quiet:
                    _console.print(
                        f"\n[cyan][chain][/cyan] Sending chained prompt: '{next_prompt}'"
                    )
                try:
                    await agent.send_prompt(next_prompt)
                except PermissionPromptUnavailableError as e:
                    _emit_error(e, quiet=quiet)
                    raise typer.Exit(code=ExitCode.PERMISSION_DENIED) from None
                except (ValueError, RuntimeError, RequestError, OSError) as e:
                    _emit_error(e, quiet=quiet)
                    raise typer.Exit(code=ExitCode.RUNTIME_ERROR) from None
                permission_stats = _accumulate_permission_stats(permission_stats, agent)
                if recorder:
                    recorder.set_duration(time.monotonic() - start_time)
                    if export:
                        exported_ok = _export_transcript(
                            export, recorder, announce=False, quiet=quiet
                        )

        if export and recorder:
            if exported_ok:
                if not quiet:
                    _console.print(
                        f"\n[green][success][/green] Transcript exported to {export}"
                    )
            elif not hooks:
                _export_transcript(export, recorder, announce=True, quiet=quiet)

        if permission_stats.all_denied:
            raise typer.Exit(code=ExitCode.PERMISSION_DENIED)
    except (KeyboardInterrupt, asyncio.CancelledError):
        if not quiet:
            _console.print(
                "\n[yellow]Interrupted. Cancelling agent execution gracefully...[/yellow]"
            )
        try:
            await agent.cancel()
            await asyncio.sleep(1.5)
        except Exception as e:
            if quiet:
                _emit_error(f"Failed to send cancel notification: {e}", quiet=True)
            else:
                _console.print(f"[red]Failed to send cancel notification: {e}[/red]")
        raise typer.Exit(code=ExitCode.INTERRUPTED) from None
    finally:
        try:
            if not persist and agent.session_id is not None:
                await agent.delete_session()
            await agent.stop()
        finally:
            if sigterm is not None and sigterm_loop is not None:
                sigterm_loop.remove_signal_handler(sigterm)


async def _fetch_and_cache_agent_info(
    agent_binary: str,
    verbose: bool = False,
    cwd: Path | None = None,
    enable_fs: bool = True,
    output_format: OutputFormat = "text",
    json_strict: bool = False,
) -> None:
    from acp import schema as acp_schema
    from acp.client.connection import ClientSideConnection
    from acp.transports import spawn_stdio_transport

    from .config import resolve_agent_spawn

    commands_received = []

    class CachingClient(AgentClient):
        async def session_update(
            self,
            session_id: str,
            update: SessionUpdate,
            **kwargs: object,
        ) -> None:
            if update.session_update == "available_commands_update":
                cmds = update.available_commands
                if cmds:
                    commands_received.extend(cmds)

    capabilities = acp_schema.ClientCapabilities(
        fs=acp_schema.FileSystemCapabilities(
            read_text_file=enable_fs,
            write_text_file=enable_fs,
        ),
        session=acp_schema.ClientSessionCapabilities(
            config_options=acp_schema.SessionConfigOptionsCapabilities(
                boolean=acp_schema.BooleanConfigOptionCapabilities()
            )
        ),
        terminal=False,
        plan=acp_schema.PlanCapabilities(),
        field_meta={},
    )

    cmd, env = resolve_agent_spawn(agent_binary)
    cwd_str = str((cwd or Path.cwd()).absolute())
    transport_ctx = spawn_stdio_transport(
        cmd[0],
        *cmd[1:],
        env=env,
        cwd=cwd_str,
        stderr=asyncio.subprocess.DEVNULL,
    )
    reader, writer, _process = await transport_ctx.__aenter__()  # type: ignore[func-returns-value]
    conn = ClientSideConnection(
        CachingClient(silent=True, enable_fs=enable_fs), writer, reader
    )
    try:
        init_resp = await conn.initialize(
            protocol_version=1, client_capabilities=capabilities
        )
        resp = await conn.new_session(cwd=cwd_str)
        # Give the agent a moment to emit available commands notifications
        await asyncio.sleep(0.5)
        if (
            verbose
            and output_format != "quiet"
            and (output_format == "text" or not json_strict)
        ):
            dump_console = _console if output_format == "text" else _err_console
            dump_console.print("[dim]--- new_session response ---[/dim]")
            dump_console.print(json.dumps(resp.model_dump(mode="json"), indent=2))
            dump_console.print("[dim]---[/dim]")
        co = resp.config_options
        modes = resp.modes
        agent_cache.store(agent_binary, co, modes, commands_received or None)
        sid = resp.session_id
        if sid and _supports_close_session(init_resp):
            with contextlib.suppress(Exception):
                await conn.close_session(session_id=sid)
    finally:
        await conn.close()
        await transport_ctx.__aexit__(None, None, None)


def _refresh_cache_if_stale(ctx: typer.Context, agent_binary: str) -> None:
    """Refresh cached agent info when stale, exiting cleanly on resolution errors."""
    effective_format = _effective_output_format(ctx)
    try:
        if agent_cache.is_fresh(agent_binary):
            return
        _run_async(
            _fetch_and_cache_agent_info(
                agent_binary,
                verbose=ctx.obj.get("verbose", False),
                cwd=ctx.obj["cwd"],
                enable_fs=not ctx.obj.get("no_fs", False),
                output_format=effective_format,
                json_strict=ctx.obj.get("json_strict", False),
            )
        )
    except (ValueError, FileNotFoundError) as e:
        _emit_error(e, quiet=effective_format != "text")
        raise typer.Exit(code=ExitCode.RUNTIME_ERROR) from None


# ── options ───────────────────────────────────────────────────────────────────


def _format_config_current(value: object) -> str:
    """Format a config option's current value for table display."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _format_config_values(option: dict[str, Any]) -> str:
    """Format the allowed values advertised by a config option."""
    if option.get("type") == "boolean":
        return "true, false"
    raw_options = option.get("options")
    if not isinstance(raw_options, list):
        return ""
    ids = [str(o["id"]) for o in raw_options if isinstance(o, dict) and o.get("id")]
    return ", ".join(ids)


@options_app.command(name="list")
def list_options(
    ctx: typer.Context,
) -> None:
    """List cached session config options advertised by the agent."""
    agent_binary = _require_agent(ctx)
    effective_format = _effective_output_format(ctx)

    _refresh_cache_if_stale(ctx, agent_binary)

    config_options = agent_cache.get_config_options(agent_binary) or []

    if effective_format != "text":
        normalized_options: list[dict[str, Any]] = []
        for opt in config_options:
            if not isinstance(opt, dict):
                continue
            opt_id = str(opt.get("id") or "")
            nested_options: list[dict[str, str]] = []
            if opt.get("type") != "boolean":
                raw_options = opt.get("options")
                if isinstance(raw_options, list):
                    for item in raw_options:
                        if not isinstance(item, dict) or not item.get("id"):
                            continue
                        item_id = str(item["id"])
                        nested_options.append(
                            {
                                "id": item_id,
                                "name": str(item.get("name") or item_id),
                            }
                        )
            category = opt.get("category")
            description = opt.get("description")
            normalized_options.append(
                {
                    "id": opt_id,
                    "name": str(opt.get("name") or opt_id),
                    "type": str(opt.get("type") or ""),
                    "current_value": opt.get("current_value"),
                    "options": nested_options,
                    "category": str(category) if category is not None else None,
                    "description": (
                        str(description) if description is not None else None
                    ),
                }
            )
        if effective_format == "json":
            _emit_json({"agent": agent_binary, "options": normalized_options})
        else:
            _emit_lines(
                f"{option['id']}={_format_config_current(option['current_value'])}"
                for option in normalized_options
            )
        return

    table = Table(title=f"Config Options — {agent_binary}")
    table.add_column("ID", style="bold")
    table.add_column("Name")
    table.add_column("Type")
    table.add_column("Current")
    table.add_column("Values")

    for opt in config_options:
        if not isinstance(opt, dict):
            continue
        table.add_row(
            str(opt.get("id", "")),
            str(opt.get("name") or opt.get("id", "")),
            str(opt.get("type", "")),
            _format_config_current(opt.get("current_value")),
            _format_config_values(opt),
        )

    if not table.row_count:
        _console.print("[dim]No config options information available[/dim]")
        return
    _console.print(table)


@dataclass(frozen=True)
class _SetConfigOptionResult:
    """Outcome of setting a session config option on a reconnected agent."""

    ok: bool
    value: str | bool | None = None


async def _set_config_option_on_agent(
    agent_binary: str,
    cwd: str,
    session_name: str,
    key: str,
    value: str,
    verbose: bool = False,
    additional_directories: list[Path] | None = None,
    mcp_servers: list[McpServer] | None = None,
    sandbox_override: SandboxOverride | None = None,
    quiet: bool = False,
) -> _SetConfigOptionResult | None:
    entry = session_store.get_entry(agent_binary, cwd, session_name)
    if not entry:
        return None
    session_id = entry.get("session_id")
    if not session_id:
        return None
    entry_cwd = entry.get("cwd")
    if not isinstance(entry_cwd, str) or not entry_cwd:
        entry_cwd = cwd

    _preflight_sandbox(agent_binary, sandbox_override, quiet=quiet)
    agent_obj = ACPAgent(
        project_root=Path(cwd),
        agent_binary=agent_binary,
        session_name=session_name,
        verbose=verbose,
        silent=True,
        additional_directories=additional_directories,
        mcp_servers=mcp_servers,
        sandbox=sandbox_override,
    )
    try:
        await agent_obj.start(target=session_id, load_existing=True)
        if agent_obj.session_id and agent_obj.session_id != session_id:
            session_store.save(
                agent_binary, entry_cwd, agent_obj.session_id, session_name
            )
        coerced = validate_config_option_value(
            agent_binary,
            key,
            value,
            agent_cache.get_config_options(agent_binary),
        )
        await agent_obj.set_config_option(key, coerced)
    except ValueError as e:
        typer.echo(_sanitize_terminal_text(str(e)), err=True)
        return _SetConfigOptionResult(ok=False)
    except Exception as e:
        if "session/set_config_option" in str(e) or _is_method_not_found(e):
            typer.echo(
                _sanitize_terminal_text(
                    f"Error: Agent '{agent_binary}' does not support changing"
                    " configuration options via the standard protocol (method"
                    " not found: session/set_config_option)."
                ),
                err=True,
            )
        else:
            typer.echo(
                _sanitize_terminal_text(f"Error setting config option '{key}': {e}"),
                err=True,
            )
        return _SetConfigOptionResult(ok=False)
    finally:
        await agent_obj.stop()
    return _SetConfigOptionResult(ok=True, value=coerced)


@options_app.command(name="set")
def set_option(
    ctx: typer.Context,
    key: Annotated[str, typer.Argument(help="Config option ID to update")],
    value: Annotated[str, typer.Argument(help="New value for the config option")],
) -> None:
    """Update a session config option on the saved session."""
    agent_binary = _require_agent(ctx)
    session_name = ctx.obj["session_name"]
    cwd = str(ctx.obj["cwd"].absolute())
    verbose = ctx.obj.get("verbose", False)
    quiet = _effective_output_format(ctx) != "text"

    result: _SetConfigOptionResult | None = None

    async def run() -> None:
        nonlocal result
        result = await _set_config_option_on_agent(
            agent_binary,
            cwd,
            session_name,
            key,
            value,
            verbose,
            additional_directories=ctx.obj.get("additional_directories"),
            mcp_servers=ctx.obj.get("mcp_servers"),
            sandbox_override=ctx.obj.get("sandbox_override"),
            quiet=quiet,
        )

    _run_async(run())

    if result is None:
        typer.echo(
            _sanitize_terminal_text(
                f"Session '{session_name}' not found for {agent_binary} in {cwd}."
                " Start a session with 'acpterm prompt' first (or pass"
                " '--config key=value' to 'prompt')."
            ),
            err=True,
        )
        raise typer.Exit(code=ExitCode.SESSION_NOT_FOUND)
    if not result.ok or result.value is None:
        raise typer.Exit(code=ExitCode.RUNTIME_ERROR)

    typer.echo(
        _sanitize_terminal_text(
            f"Config option '{key}' set to '{_format_config_current(result.value)}'"
            f" for session '{session_name}'."
        )
    )


# ── models ────────────────────────────────────────────────────────────────────


@models_app.command(name="list")
def list_models(
    ctx: typer.Context,
) -> None:
    """List available models and show the currently selected one."""
    agent_binary = _require_agent(ctx)
    effective_format = _effective_output_format(ctx)

    _refresh_cache_if_stale(ctx, agent_binary)

    config_options = agent_cache.get_config_options(agent_binary) or []

    # Find standard model option in cached config options
    model_opt: dict[str, Any] | None = None
    for opt in config_options:
        if isinstance(opt, dict) and opt.get("id") == "model":
            model_opt = opt
            break

    # If not found in cache, construct fallback list from configuration/defaults
    if not model_opt:
        from .config import Config

        config = Config.load()
        fallback_models = config.get_agent_models(agent_binary)
        if fallback_models:
            model_opt = {
                "id": "model",
                "current_value": "",
                "options": [
                    {"id": m["id"], "name": m["name"]} for m in fallback_models
                ],
            }

    if effective_format != "text":
        current_raw = model_opt.get("current_value", "") if model_opt else ""
        current_model_id = str(current_raw) if current_raw not in (None, "") else None
        normalized_models: list[dict[str, Any]] = []
        raw_models = model_opt.get("options", []) if model_opt else []
        if isinstance(raw_models, list):
            for model in raw_models:
                if not isinstance(model, dict) or not model.get("id"):
                    continue
                model_id = str(model["id"])
                normalized_models.append(
                    {
                        "id": model_id,
                        "name": str(model.get("name") or model_id),
                        "current": model_id == current_model_id,
                    }
                )
        if effective_format == "json":
            _emit_json(
                {
                    "agent": agent_binary,
                    "current_model_id": current_model_id,
                    "models": normalized_models,
                }
            )
        else:
            _emit_lines(model["id"] for model in normalized_models)
        return

    table = Table(title=f"Models — {agent_binary}")
    table.add_column("")
    table.add_column("Name", style="bold")
    table.add_column("ID")

    if model_opt:
        current = model_opt.get("current_value", "")
        opts: list[dict[str, Any]] = model_opt.get("options", [])
        for o in opts:
            star = "★" if o["id"] == current else " "
            table.add_row(star, o["name"], o["id"])

    if not table.row_count:
        _console.print("[dim]No model information available[/dim]")
        return
    _console.print(table)


async def _set_model_on_agent(
    agent_binary: str,
    cwd: str,
    session_name: str,
    model_id: str,
    verbose: bool = False,
    additional_directories: list[Path] | None = None,
    mcp_servers: list[McpServer] | None = None,
    sandbox_override: SandboxOverride | None = None,
    quiet: bool = False,
) -> bool | None:
    entry = session_store.get_entry(agent_binary, cwd, session_name)
    if not entry:
        return None
    session_id = entry.get("session_id")
    if not session_id:
        return None
    entry_cwd = entry.get("cwd")
    if not isinstance(entry_cwd, str) or not entry_cwd:
        entry_cwd = cwd

    _preflight_sandbox(agent_binary, sandbox_override, quiet=quiet)
    agent_obj = ACPAgent(
        project_root=Path(cwd),
        agent_binary=agent_binary,
        session_name=session_name,
        verbose=verbose,
        silent=True,
        additional_directories=additional_directories,
        mcp_servers=mcp_servers,
        sandbox=sandbox_override,
    )
    try:
        await agent_obj.start(target=session_id, load_existing=True)
        if agent_obj.session_id and agent_obj.session_id != session_id:
            session_store.save(
                agent_binary, entry_cwd, agent_obj.session_id, session_name
            )
        await agent_obj.set_model(model_id)
        # Update cache to keep track of current model selection
        agent_cache.update_model(agent_binary, model_id)
    except Exception as e:
        if "session/set_config_option" in str(e):
            typer.echo(
                f"Error: Agent '{agent_binary}' does not support changing configuration options via the standard protocol (method not found: session/set_config_option).",
                err=True,
            )
        else:
            typer.echo(f"Error setting model: {e}", err=True)
        return False
    finally:
        await agent_obj.stop()
    return True


@models_app.command(name="set")
def set_model(
    ctx: typer.Context,
    model_id: Annotated[str, typer.Argument(help="Model ID to select")],
) -> None:
    """Set the active model for the current session."""
    agent_binary = _require_agent(ctx)
    session_name = ctx.obj["session_name"]
    cwd = str(ctx.obj["cwd"].absolute())
    verbose = ctx.obj.get("verbose", False)
    quiet = _effective_output_format(ctx) != "text"

    success: bool | None = None

    async def run() -> None:
        nonlocal success
        success = await _set_model_on_agent(
            agent_binary,
            cwd,
            session_name,
            model_id,
            verbose,
            additional_directories=ctx.obj.get("additional_directories"),
            mcp_servers=ctx.obj.get("mcp_servers"),
            sandbox_override=ctx.obj.get("sandbox_override"),
            quiet=quiet,
        )

    _run_async(run())

    if success is False:
        raise typer.Exit(code=ExitCode.RUNTIME_ERROR)

    # Persist only once the agent accepted the change, or when no session was active.
    from .config import Config

    saved = False
    try:
        config = Config.load()
        config.set_default_model(agent_binary, model_id)
        saved = True
    except Exception as e:
        typer.echo(f"Warning: Failed to save '{model_id}' as default: {e}", err=True)

    if success is None:
        if not saved:
            raise typer.Exit(code=ExitCode.RUNTIME_ERROR)
        typer.echo(
            f"No active session found. Saved '{model_id}' as the default"
            f" model for agent '{agent_binary}' for future sessions."
        )
        raise typer.Exit(code=ExitCode.SUCCESS)
    elif saved:
        typer.echo(
            f"Model set to '{model_id}' for session '{session_name}', and"
            " saved as default for future sessions."
        )
    else:
        typer.echo(
            f"Model set to '{model_id}' for session '{session_name}'"
            " (default not saved)."
        )


# ── modes ─────────────────────────────────────────────────────────────────────


@modes_app.command(name="list")
def list_modes(
    ctx: typer.Context,
) -> None:
    """List available modes and show the currently active one."""
    agent_binary = _require_agent(ctx)
    effective_format = _effective_output_format(ctx)

    _refresh_cache_if_stale(ctx, agent_binary)

    modes = agent_cache.get_modes(agent_binary)

    if effective_format != "text":
        current_raw = modes.get("current_mode_id", "") if modes else ""
        current_mode_id = str(current_raw) if current_raw not in (None, "") else None
        normalized_modes: list[dict[str, Any]] = []
        available_modes = modes.get("available_modes", []) if modes else []
        if isinstance(available_modes, list):
            for mode in available_modes:
                if not isinstance(mode, dict) or not mode.get("id"):
                    continue
                mode_id = str(mode["id"])
                description = mode.get("description")
                normalized_modes.append(
                    {
                        "id": mode_id,
                        "name": str(mode.get("name") or mode_id),
                        "description": (
                            str(description) if description is not None else None
                        ),
                        "current": mode_id == current_mode_id,
                    }
                )
        if effective_format == "json":
            _emit_json(
                {
                    "agent": agent_binary,
                    "current_mode_id": current_mode_id,
                    "modes": normalized_modes,
                }
            )
        else:
            _emit_lines(mode["id"] for mode in normalized_modes)
        return

    table = Table(title=f"Modes — {agent_binary}")
    table.add_column("")
    table.add_column("Name", style="bold")
    table.add_column("ID")
    table.add_column("description", style="dim")

    if modes:
        current = modes.get("current_mode_id", "")
        available: list[dict[str, Any]] = modes.get("available_modes", [])
        for m in available:
            star = "★" if m["id"] == current else " "
            table.add_row(
                star, m.get("name", m["id"]), m["id"], m.get("description") or ""
            )

    if not table.row_count:
        _console.print("[dim]No mode information available[/dim]")
        return
    _console.print(table)


async def _set_mode_on_agent(
    agent_binary: str,
    cwd: str,
    session_name: str,
    mode_id: str,
    verbose: bool = False,
    additional_directories: list[Path] | None = None,
    mcp_servers: list[McpServer] | None = None,
    sandbox_override: SandboxOverride | None = None,
    quiet: bool = False,
) -> bool | None:
    entry = session_store.get_entry(agent_binary, cwd, session_name)
    if not entry:
        return None
    session_id = entry.get("session_id")
    if not session_id:
        return None
    entry_cwd = entry.get("cwd")
    if not isinstance(entry_cwd, str) or not entry_cwd:
        entry_cwd = cwd

    _preflight_sandbox(agent_binary, sandbox_override, quiet=quiet)
    agent_obj = ACPAgent(
        project_root=Path(cwd),
        agent_binary=agent_binary,
        session_name=session_name,
        verbose=verbose,
        silent=True,
        additional_directories=additional_directories,
        mcp_servers=mcp_servers,
        sandbox=sandbox_override,
    )
    try:
        await agent_obj.start(target=session_id, load_existing=True)
        if agent_obj.session_id and agent_obj.session_id != session_id:
            session_store.save(
                agent_binary, entry_cwd, agent_obj.session_id, session_name
            )
        result_mode = await agent_obj.set_mode(mode_id)
        if result_mode:
            agent_cache.update_mode(agent_binary, result_mode)
    except Exception as e:
        if "session/set_mode" in str(e):
            typer.echo(
                f"Error: Agent '{agent_binary}' does not support changing modes via the standard protocol (method not found: session/set_mode).",
                err=True,
            )
        else:
            typer.echo(f"Error setting mode: {e}", err=True)
        return False
    finally:
        await agent_obj.stop()
    return True


@modes_app.command(name="set")
def set_mode(
    ctx: typer.Context,
    mode_id: Annotated[str, typer.Argument(help="Mode ID to activate")],
) -> None:
    """Set the active mode for the current session."""
    agent_binary = _require_agent(ctx)
    session_name = ctx.obj["session_name"]
    cwd = str(ctx.obj["cwd"].absolute())
    verbose = ctx.obj.get("verbose", False)
    quiet = _effective_output_format(ctx) != "text"

    success: bool | None = None

    async def run() -> None:
        nonlocal success
        success = await _set_mode_on_agent(
            agent_binary,
            cwd,
            session_name,
            mode_id,
            verbose,
            additional_directories=ctx.obj.get("additional_directories"),
            mcp_servers=ctx.obj.get("mcp_servers"),
            sandbox_override=ctx.obj.get("sandbox_override"),
            quiet=quiet,
        )

    _run_async(run())

    if success is False:
        raise typer.Exit(code=ExitCode.RUNTIME_ERROR)

    # Persist only once the agent accepted the change, or when no session was active.
    from .config import Config

    saved = False
    try:
        config = Config.load()
        config.set_default_mode(agent_binary, mode_id)
        saved = True
    except Exception as e:
        typer.echo(f"Warning: Failed to save '{mode_id}' as default: {e}", err=True)

    if success is None:
        if not saved:
            raise typer.Exit(code=ExitCode.RUNTIME_ERROR)
        typer.echo(
            f"No active session found. Saved '{mode_id}' as the default"
            f" mode for agent '{agent_binary}' for future sessions."
        )
        raise typer.Exit(code=ExitCode.SUCCESS)
    elif saved:
        typer.echo(
            f"Mode set to '{mode_id}' for session '{session_name}', and"
            " saved as default for future sessions."
        )
    else:
        typer.echo(
            f"Mode set to '{mode_id}' for session '{session_name}' (default not saved)."
        )


# ── commands ──────────────────────────────────────────────────────────────────


@commands_app.command(name="list")
def list_commands(
    ctx: typer.Context,
) -> None:
    """List available slash commands from the agent cache."""
    agent_binary = _require_agent(ctx)
    effective_format = _effective_output_format(ctx)

    _refresh_cache_if_stale(ctx, agent_binary)

    commands = agent_cache.get_commands(agent_binary)

    if effective_format != "text":
        normalized_commands: list[dict[str, str]] = []
        if commands:
            for cmd in commands:
                if not isinstance(cmd, dict) or not cmd.get("name"):
                    continue
                name = str(cmd["name"])
                trigger = name if name.startswith("/") else f"/{name}"
                normalized_commands.append(
                    {
                        "name": name,
                        "command": trigger,
                        "description": str(cmd.get("description") or ""),
                    }
                )
        if effective_format == "json":
            _emit_json({"agent": agent_binary, "commands": normalized_commands})
        else:
            _emit_lines(cmd["command"] for cmd in normalized_commands)
        return

    table = Table(title=f"Slash Commands — {agent_binary}")
    table.add_column("Command", style="bold cyan")
    table.add_column("Description")

    if commands:
        for cmd in commands:
            name = cmd["name"]
            trigger = name if name.startswith("/") else f"/{name}"
            table.add_row(trigger, cmd["description"])

    if not table.row_count:
        _console.print("[dim]No available commands information[/dim]")
        return
    _console.print(table)


# ── config ────────────────────────────────────────────────────────────────────


@config_app.command(name="show")
def show_config() -> None:
    """Show the current configuration file."""
    from rich.syntax import Syntax

    from .config import CONFIG_FILE

    if not CONFIG_FILE.exists():
        _console.print(
            f"[yellow]Configuration file does not exist at:[/yellow] {CONFIG_FILE}"
        )
        _console.print("Run [bold]acpterm config init[/bold] to create one.")
        return

    try:
        content = CONFIG_FILE.read_text(encoding="utf-8")
        syntax = Syntax(content, "json", theme="monokai", line_numbers=True)
        _console.print(f"[bold]Configuration file:[/bold] {CONFIG_FILE}\n")
        _console.print(syntax)
    except Exception as e:
        typer.echo(f"Error reading configuration file: {e}", err=True)
        raise typer.Exit(code=ExitCode.RUNTIME_ERROR) from e


@config_app.command(name="init")
def init_config(
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            "-o",
            help="Overwrite existing configuration file without prompting",
        ),
    ] = False,
) -> None:
    """Initialize a default configuration file."""
    from .config import Config, CONFIG_FILE

    if CONFIG_FILE.exists() and not overwrite:
        if not typer.confirm(
            f"Configuration file already exists at {CONFIG_FILE}. Overwrite?"
        ):
            _console.print("[yellow]Aborted.[/yellow]")
            return

    # Create a nice template config
    config = Config(
        agents={
            "opencode": "opencode",
            "kiro": "kiro",
        },
        default_agent="opencode",
        agent_models={
            "opencode": [
                {"id": "gemini-2.5-pro", "name": "Gemini 2.5 Pro"},
                {"id": "gemini-2.5-flash", "name": "Gemini 2.5 Flash"},
                {"id": "claude-3-5-sonnet", "name": "Claude 3.5 Sonnet"},
                {"id": "gpt-4o", "name": "GPT 4o"},
            ],
            "kiro": [
                {"id": "kiro-large", "name": "Kiro Large"},
                {"id": "kiro-medium", "name": "Kiro Medium"},
            ],
        },
        max_prompt_chars=100000,
    )

    try:
        config.save()
        _console.print(
            f"[green][success][/green] Initialized default configuration at"
            f" {CONFIG_FILE}"
        )
    except Exception as e:
        typer.echo(f"Error initializing configuration file: {e}", err=True)
        raise typer.Exit(code=ExitCode.RUNTIME_ERROR) from e


# ── sessions ──────────────────────────────────────────────────────────────────


def _render_local_sessions(
    agent_binary: str,
    cwd: str,
    output_format: OutputFormat = "text",
) -> None:
    """Render locally saved sessions for ``agent_binary`` in ``cwd``."""
    sessions = session_store.list_sessions(agent_name=agent_binary, cwd=cwd)

    if output_format == "json":
        _emit_json(
            {
                "agent": agent_binary,
                "source": "local",
                "cwd": cwd,
                "sessions": [
                    {
                        "name": s.get("name"),
                        "session_id": s.get("session_id"),
                        "agent_name": s.get("agent_name"),
                        "cwd": s.get("cwd"),
                        "created_at": s.get("created_at"),
                        "last_used_at": s.get("last_used_at"),
                    }
                    for s in sessions
                ],
            }
        )
        return
    if output_format == "quiet":
        _emit_lines(
            f"{s.get('name') or ''}\t{s.get('session_id') or ''}" for s in sessions
        )
        return

    table = Table(title=f"Sessions — {agent_binary}")
    table.add_column("Name", style="bold")
    table.add_column("Created")
    table.add_column("Session ID")

    for s in sessions:
        table.add_row(
            s.get("name", "—"),
            s.get("created_at", "—")[:19],
            s.get("session_id", "—")[:16] + "...",
        )

    if not table.row_count:
        _console.print("[dim]No sessions found[/dim]")
        return
    _console.print(table)


def _render_agent_sessions(
    agent_binary: str,
    response: acp_schema.ListSessionsResponse,
    output_format: OutputFormat = "text",
) -> None:
    """Render agent-side sessions and a pagination hint when present."""
    if output_format == "json":
        _emit_json(
            {
                "agent": agent_binary,
                "source": "agent",
                "sessions": [
                    {
                        "session_id": session.session_id,
                        "title": session.title,
                        "cwd": session.cwd,
                        "updated_at": session.updated_at,
                    }
                    for session in response.sessions
                ],
                "next_cursor": response.next_cursor,
            }
        )
        return
    if output_format == "quiet":
        _emit_lines(session.session_id for session in response.sessions)
        return

    table = Table(title=f"Sessions — {agent_binary}")
    table.add_column("Session ID", style="bold")
    table.add_column("Title")
    table.add_column("CWD")
    table.add_column("Updated")

    for session in response.sessions:
        table.add_row(
            session.session_id,
            session.title or "—",
            session.cwd,
            session.updated_at[:19] if session.updated_at else "—",
        )

    if table.row_count:
        _console.print(table)
    else:
        _console.print("[dim]No sessions found[/dim]")
    if response.next_cursor:
        _console.print(f"[dim]Next cursor: {response.next_cursor}[/dim]")


async def _list_sessions_on_agent(
    agent_binary: str,
    project_root: Path,
    *,
    filter_cwd: str | None,
    cursor: str | None,
    sandbox_override: SandboxOverride | None = None,
    quiet: bool = False,
) -> acp_schema.ListSessionsResponse | None:
    """Query agent-side sessions, returning ``None`` when unsupported."""
    _preflight_sandbox(agent_binary, sandbox_override, quiet=quiet)
    agent_obj = ACPAgent(
        project_root=project_root,
        agent_binary=agent_binary,
        silent=True,
        sandbox=sandbox_override,
    )
    try:
        await agent_obj.start(load_existing=False, create_if_missing=False)
        if not agent_obj.supports_list_sessions:
            return None
        return await agent_obj.list_sessions(cwd=filter_cwd, cursor=cursor)
    finally:
        await agent_obj.stop()


@sessions_app.command(name="list")
def list_sessions(
    ctx: typer.Context,
    local: Annotated[
        bool,
        typer.Option(
            "--local",
            help="List local saved sessions without querying the agent",
        ),
    ] = False,
    filter_cwd: Annotated[
        Path | None,
        typer.Option(
            "--filter-cwd",
            help="Filter agent-side sessions by directory (relative to --cwd)",
        ),
    ] = None,
    cursor: Annotated[
        str | None,
        typer.Option(
            "--cursor",
            help="Opaque pagination cursor from a previous session/list response",
        ),
    ] = None,
) -> None:
    """List sessions from the agent, falling back to local saved sessions."""
    if local and (filter_cwd is not None or cursor is not None):
        raise typer.BadParameter(
            "Cannot combine --local with --filter-cwd or --cursor."
        )
    if cursor is not None and not cursor.strip():
        raise typer.BadParameter("--cursor must not be blank.")

    agent_binary = _require_agent(ctx)
    effective_format = _effective_output_format(ctx)
    effective_cwd: Path = ctx.obj["cwd"]
    cwd = str(effective_cwd.absolute())

    if local:
        _render_local_sessions(agent_binary, cwd, effective_format)
        return

    resolved_filter_cwd: str | None = None
    if filter_cwd is not None:
        expanded = filter_cwd.expanduser()
        if not expanded.is_absolute():
            expanded = effective_cwd / expanded
        resolved_filter_cwd = str(expanded.resolve(strict=False))

    try:
        response = _run_async(
            _list_sessions_on_agent(
                agent_binary,
                effective_cwd,
                filter_cwd=resolved_filter_cwd,
                cursor=cursor,
                sandbox_override=ctx.obj.get("sandbox_override"),
                quiet=effective_format != "text",
            )
        )
    except typer.Exit:
        raise
    except (RequestError, RuntimeError, OSError) as exc:
        _emit_error(exc, quiet=effective_format != "text")
        raise typer.Exit(code=ExitCode.RUNTIME_ERROR) from exc

    if response is not None:
        _render_agent_sessions(agent_binary, response, effective_format)
        return

    fallback_notice = (
        f"Agent '{agent_binary}' does not support session/list; showing local sessions."
    )
    if effective_format == "text":
        _console.print(f"[dim]{fallback_notice}[/dim]")
    elif effective_format == "json" and not ctx.obj.get("json_strict", False):
        _err_console.print(fallback_notice, markup=False)
    _render_local_sessions(agent_binary, cwd, effective_format)


@sessions_app.command(name="show")
def show_session(
    ctx: typer.Context,
    name: Annotated[
        str | None, typer.Argument(help="Session name (defaults to current)")
    ] = None,
) -> None:
    """Show metadata for a saved session."""
    agent_binary = _require_agent(ctx)
    effective_format = _effective_output_format(ctx)
    session_name = name or ctx.obj["session_name"]
    cwd = str(ctx.obj["cwd"].absolute())
    entry = session_store.get_entry(agent_binary, cwd, session_name)
    if not entry:
        message = f"Session '{session_name}' not found for {agent_binary} in {cwd}"
        if effective_format == "text":
            typer.echo(message)
        else:
            _emit_error(message, quiet=True)
        raise typer.Exit(code=ExitCode.SESSION_NOT_FOUND)

    if effective_format == "json":
        _emit_json(
            {
                "name": entry.get("name"),
                "agent_name": entry.get("agent_name"),
                "cwd": entry.get("cwd"),
                "session_id": entry.get("session_id"),
                "created_at": entry.get("created_at"),
                "last_used_at": entry.get("last_used_at"),
            }
        )
        return
    if effective_format == "quiet":
        session_id = entry.get("session_id")
        _emit_lines([str(session_id) if session_id else ""])
        return

    _console.print(f"[bold]Session:[/bold] {entry['name']}")
    _console.print(f"  Agent:     {entry.get('agent_name')}")
    _console.print(f"  Directory: {entry.get('cwd')}")
    _console.print(f"  Created:   {entry.get('created_at', '—')[:19]}")
    _console.print(f"  ID:        {entry.get('session_id')}")


async def _close_session_on_agent(
    agent_binary: str,
    cwd: str,
    session_name: str,
    verbose: bool = False,
    additional_directories: list[Path] | None = None,
    mcp_servers: list[McpServer] | None = None,
    delete: bool = False,
    sandbox_override: SandboxOverride | None = None,
) -> Literal["deleted", "closed", "local_only", "stale", "missing"]:
    entry = session_store.get_entry(agent_binary, cwd, session_name)
    if not entry:
        return "missing"
    session_id = entry.get("session_id")
    entry_cwd = entry.get("cwd")
    if not isinstance(entry_cwd, str) or not entry_cwd:
        entry_cwd = cwd
    restored_on_agent = False
    closed_on_agent = False
    deleted_on_agent = False
    if session_id:
        agent_obj = ACPAgent(
            project_root=Path(cwd),
            agent_binary=agent_binary,
            session_name=session_name,
            verbose=verbose,
            silent=True,
            additional_directories=additional_directories,
            mcp_servers=mcp_servers,
            sandbox=sandbox_override,
        )
        try:
            with contextlib.suppress(Exception):
                # Never let close spawn a replacement session; the entry may
                # already be dead on the agent side.
                await agent_obj.start(
                    target=session_id,
                    load_existing=True,
                    create_if_missing=False,
                )
                restored_on_agent = agent_obj.session_id is not None
                if restored_on_agent:
                    closed_on_agent = await agent_obj.close_session()
            if delete:
                # session/delete only needs the stored id, so it can still
                # clean up when the agent cannot restore the session.
                deleted_on_agent = await agent_obj.delete_session(session_id)
        finally:
            await agent_obj.stop()
    session_store.remove(agent_binary, entry_cwd, session_name)
    if deleted_on_agent:
        return "deleted"
    if closed_on_agent:
        return "closed"
    if restored_on_agent:
        return "local_only"
    return "stale"


@sessions_app.command(name="close")
def close_session(
    ctx: typer.Context,
    name: Annotated[
        str | None, typer.Argument(help="Session name (defaults to current)")
    ] = None,
    delete: Annotated[
        bool,
        typer.Option(
            "--delete",
            help="Also delete the session on the agent if supported",
        ),
    ] = False,
) -> None:
    """Close a session (notifies the agent and removes local metadata)."""
    agent_binary = _require_agent(ctx)
    session_name = name or ctx.obj["session_name"]
    cwd = str(ctx.obj["cwd"].absolute())
    verbose = ctx.obj.get("verbose", False)

    status: Literal["deleted", "closed", "local_only", "stale", "missing"] = "missing"

    async def run() -> None:
        nonlocal status
        status = await _close_session_on_agent(
            agent_binary,
            cwd,
            session_name,
            verbose,
            additional_directories=ctx.obj.get("additional_directories"),
            mcp_servers=ctx.obj.get("mcp_servers"),
            delete=delete,
            sandbox_override=ctx.obj.get("sandbox_override"),
        )

    _run_async(run())

    if status == "deleted":
        typer.echo(f"Session '{session_name}' deleted and removed.")
    elif status == "closed":
        if delete:
            typer.echo(
                f"Session '{session_name}' closed and removed "
                "(server-side delete not supported or failed)."
            )
        else:
            typer.echo(f"Session '{session_name}' closed and removed.")
    elif status == "local_only":
        if delete:
            typer.echo(
                f"Session '{session_name}' local entry removed "
                "(server-side close and delete not supported or failed)."
            )
        else:
            typer.echo(
                f"Session '{session_name}' local entry removed "
                "(server-side close not supported or failed)."
            )
    elif status == "stale":
        typer.echo(f"Session '{session_name}' stale entry removed.")
    else:
        typer.echo(f"Session '{session_name}' not found for {agent_binary} in {cwd}")
        raise typer.Exit(code=ExitCode.SESSION_NOT_FOUND)


def _render_pruned_sessions(
    agent_binary: str,
    cwd: str,
    cutoff: datetime,
    pruned: list[dict[str, Any]],
    *,
    dry_run: bool,
    output_format: OutputFormat = "text",
) -> None:
    """Render pruned or previewed local session entries."""
    if output_format == "json":
        _emit_json(
            {
                "agent": agent_binary,
                "cwd": cwd,
                "dry_run": dry_run,
                "cutoff": cutoff.isoformat(),
                "count": len(pruned),
                "pruned": [
                    {
                        "name": s.get("name"),
                        "session_id": s.get("session_id"),
                        "agent_name": s.get("agent_name"),
                        "cwd": s.get("cwd"),
                        "created_at": s.get("created_at"),
                        "last_used_at": s.get("last_used_at"),
                    }
                    for s in pruned
                ],
            }
        )
        return
    if output_format == "quiet":
        _emit_lines(
            f"{s.get('name') or ''}\t{s.get('session_id') or ''}" for s in pruned
        )
        return

    if not pruned:
        if dry_run:
            _console.print("[dim]No sessions would be pruned.[/dim]")
        else:
            _console.print("[dim]No sessions pruned.[/dim]")
        return

    title = (
        f"Sessions to Prune (dry run) — {agent_binary}"
        if dry_run
        else f"Pruned Sessions — {agent_binary}"
    )
    table = Table(title=title)
    table.add_column("Name", style="bold")
    table.add_column("Last Used")
    table.add_column("Session ID")

    for s in pruned:
        raw_last = s.get("last_used_at") or s.get("created_at")
        last_used = raw_last[:19] if isinstance(raw_last, str) and raw_last else "—"
        raw_id = s.get("session_id")
        session_id = raw_id if isinstance(raw_id, str) else ""
        short_id = f"{session_id[:16]}..." if session_id else "—"
        table.add_row(str(s.get("name") or "—"), last_used, short_id)

    _console.print(table)
    if dry_run:
        _console.print(
            f"Would prune {len(pruned)} session(s) (dry run; no changes made)."
        )
    else:
        _console.print(f"Pruned {len(pruned)} session(s).")


@sessions_app.command(name="prune")
def prune_sessions(
    ctx: typer.Context,
    older_than: Annotated[
        int | None,
        typer.Option(
            "--older-than",
            help="Prune sessions last used more than this many days ago",
        ),
    ] = None,
    before: Annotated[
        str | None,
        typer.Option(
            "--before",
            help="Prune sessions last used before this date or ISO-8601 timestamp",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview matching sessions without removing them",
        ),
    ] = False,
) -> None:
    """Prune stale local session entries by age or cutoff timestamp."""
    effective_format = _effective_output_format(ctx)
    quiet = effective_format != "text"

    if older_than is not None and before is not None:
        _emit_error("Cannot combine --older-than and --before.", quiet=quiet)
        raise typer.Exit(code=ExitCode.USAGE_ERROR)
    if older_than is not None:
        if older_than < 0:
            _emit_error("--older-than must be greater than or equal to 0.", quiet=quiet)
            raise typer.Exit(code=ExitCode.USAGE_ERROR)
        cutoff = datetime.now(UTC) - timedelta(days=older_than)
    elif before is not None:
        try:
            cutoff = session_store.parse_timestamp(before)
        except ValueError as exc:
            _emit_error(f"Invalid --before value '{before}': {exc}", quiet=quiet)
            raise typer.Exit(code=ExitCode.USAGE_ERROR) from None
    else:
        _emit_error("Specify either --older-than or --before.", quiet=quiet)
        raise typer.Exit(code=ExitCode.USAGE_ERROR)

    agent_binary = _require_agent(ctx)
    cwd = str(ctx.obj["cwd"].absolute())
    pruned = session_store.prune(
        before=cutoff,
        agent_name=agent_binary,
        cwd=cwd,
        dry_run=dry_run,
    )
    _render_pruned_sessions(
        agent_binary,
        cwd,
        cutoff,
        pruned,
        dry_run=dry_run,
        output_format=effective_format,
    )


# ── top-level commands ────────────────────────────────────────────────────────

_SESSION_CAPABILITY_ORDER = (
    "list",
    "resume",
    "load",
    "fork",
    "delete",
    "close",
    "title",
)
_PROMPT_CAPABILITY_ORDER = ("image", "audio", "embeddedContext")
_MCP_CAPABILITY_ORDER = ("http", "sse", "acp")


async def _probe_agent_handshake(
    agent_binary: str,
    project_root: Path,
    *,
    verbose: bool = False,
    output_format: OutputFormat = "text",
    json_strict: bool = False,
    sandbox_override: SandboxOverride | None = None,
) -> acp_schema.InitializeResponse:
    """Start an agent read-only and return its ``initialize`` handshake."""
    _preflight_sandbox(agent_binary, sandbox_override, quiet=output_format != "text")
    agent_obj = ACPAgent(
        project_root=project_root,
        agent_binary=agent_binary,
        enable_fs=False,
        read_only=True,
        permission_mode="deny-all",
        enable_elicitation=False,
        silent=True,
        verbose=verbose,
        output_format=output_format,
        json_strict=json_strict,
        sandbox=sandbox_override,
    )
    try:
        await agent_obj.start(load_existing=False, create_if_missing=False)
        init_resp = agent_obj.initialize_response
        if init_resp is None:
            raise RuntimeError(
                f"Agent '{agent_binary}' did not return an initialize response."
            )
        return init_resp
    finally:
        await agent_obj.stop()


def _build_doctor_snapshot(
    agent_binary: str,
    init_resp: acp_schema.InitializeResponse,
) -> dict[str, Any]:
    """Normalize an ``initialize`` response into a stable doctor snapshot."""
    agent_info = init_resp.agent_info
    agent_caps = init_resp.agent_capabilities
    prompt_caps = agent_caps.prompt_capabilities if agent_caps is not None else None
    mcp_caps = agent_caps.mcp_capabilities if agent_caps is not None else None
    return {
        "agent": agent_binary,
        "protocolVersion": init_resp.protocol_version,
        "agentInfo": (
            {
                "name": agent_info.name,
                "title": agent_info.title,
                "version": agent_info.version,
            }
            if agent_info is not None
            else None
        ),
        "agentCapabilities": {
            "session": {
                "list": _supports_list_sessions(init_resp),
                "resume": _supports_resume(init_resp),
                "load": _supports_load_session(init_resp),
                "fork": _supports_fork(init_resp),
                "delete": _supports_delete_session(init_resp),
                "close": _supports_close_session(init_resp),
                "title": _supports_session_title(init_resp),
            },
            "prompt": {
                "image": bool(prompt_caps and prompt_caps.image),
                "audio": bool(prompt_caps and prompt_caps.audio),
                "embeddedContext": bool(prompt_caps and prompt_caps.embedded_context),
            },
            "mcp": {
                "http": bool(mcp_caps and mcp_caps.http),
                "sse": bool(mcp_caps and mcp_caps.sse),
                "acp": bool(mcp_caps and mcp_caps.acp),
            },
        },
        "authMethods": [
            {
                "id": method.id,
                "name": method.name,
                "description": method.description,
            }
            for method in (init_resp.auth_methods or [])
        ],
    }


def _enabled_capability_names(values: dict[str, bool], order: tuple[str, ...]) -> str:
    """Render enabled capability names in a fixed order, or ``none``."""
    enabled = [name for name in order if values[name]]
    return ",".join(enabled) if enabled else "none"


def _render_doctor_snapshot(
    snapshot: dict[str, Any],
    output_format: OutputFormat,
) -> None:
    """Render the doctor snapshot in text, quiet, or json format."""
    if output_format == "json":
        _emit_json(snapshot)
        return

    agent = str(snapshot["agent"])
    protocol_version = str(snapshot["protocolVersion"])
    agent_info = snapshot["agentInfo"] or {}
    caps = snapshot["agentCapabilities"]
    auth_methods = snapshot["authMethods"]

    if output_format == "quiet":
        _emit_lines(
            [
                f"agent={_sanitize_terminal_text(agent)}",
                f"protocol_version={_sanitize_terminal_text(protocol_version)}",
                f"agent_name={_sanitize_terminal_text(str(agent_info.get('name') or ''))}",
                f"agent_title={_sanitize_terminal_text(str(agent_info.get('title') or ''))}",
                f"agent_version={_sanitize_terminal_text(str(agent_info.get('version') or ''))}",
                "session_capabilities="
                + _enabled_capability_names(caps["session"], _SESSION_CAPABILITY_ORDER),
                "prompt_capabilities="
                + _enabled_capability_names(caps["prompt"], _PROMPT_CAPABILITY_ORDER),
                "mcp_capabilities="
                + _enabled_capability_names(caps["mcp"], _MCP_CAPABILITY_ORDER),
                "auth_methods="
                + (
                    ",".join(
                        _sanitize_terminal_text(str(method["id"]))
                        for method in auth_methods
                    )
                    if auth_methods
                    else "none"
                ),
            ]
        )
        return

    def _safe_cell(value: str) -> str:
        return escape(_sanitize_terminal_text(value))

    table = Table(title=f"Agent Doctor — {_safe_cell(agent)}")
    table.add_column("Field", style="bold", no_wrap=True)
    table.add_column("Value")
    table.add_row("agent", _safe_cell(agent))
    table.add_row("protocolVersion", _safe_cell(protocol_version))
    table.add_row(
        "agentInfo.name",
        _safe_cell(str(agent_info["name"])) if agent_info.get("name") else "—",
    )
    table.add_row(
        "agentInfo.title",
        _safe_cell(str(agent_info["title"])) if agent_info.get("title") else "—",
    )
    table.add_row(
        "agentInfo.version",
        _safe_cell(str(agent_info["version"])) if agent_info.get("version") else "—",
    )
    for section, order in (
        ("session", _SESSION_CAPABILITY_ORDER),
        ("prompt", _PROMPT_CAPABILITY_ORDER),
        ("mcp", _MCP_CAPABILITY_ORDER),
    ):
        for name in order:
            table.add_row(
                f"agentCapabilities.{section}.{name}",
                "true" if caps[section][name] else "false",
            )
    if auth_methods:
        for method in auth_methods:
            method_id = _safe_cell(str(method["id"]))
            table.add_row(
                f"authMethods.{method_id}",
                _safe_cell(str(method["name"])),
            )
            if method["description"]:
                table.add_row(
                    f"authMethods.{method_id}.description",
                    _safe_cell(str(method["description"])),
                )
    else:
        table.add_row("authMethods", "none")
    _console.print(table)


@app.command(name="doctor")
def doctor(ctx: typer.Context) -> None:
    """Probe an agent's initialize handshake read-only without creating a session."""
    agent_binary = _require_agent(ctx)
    effective_format = _effective_output_format(ctx)
    quiet = effective_format != "text"
    project_root: Path = ctx.obj["cwd"]
    try:
        init_resp = asyncio.run(
            _probe_agent_handshake(
                agent_binary,
                project_root,
                verbose=ctx.obj.get("verbose", False),
                output_format=effective_format,
                json_strict=ctx.obj.get("json_strict", False),
                sandbox_override=ctx.obj.get("sandbox_override"),
            )
        )
    except typer.Exit:
        raise
    except (RequestError, RuntimeError, OSError, ValueError) as exc:
        _emit_error(
            f"Failed to initialize agent '{agent_binary}': {exc}",
            quiet=quiet,
        )
        raise typer.Exit(code=ExitCode.RUNTIME_ERROR) from None
    _render_doctor_snapshot(
        _build_doctor_snapshot(agent_binary, init_resp), effective_format
    )


def _resolve_prompt_text(prompt: list[str] | None, file: Path | None) -> str:
    import sys

    parts: list[str] = []

    # 1. Read from file/stdin if --file is specified
    if file is not None:
        if str(file) == "-":
            parts.append(sys.stdin.read())
        else:
            if not file.exists():
                raise typer.BadParameter(f"File not found: {file}")
            if file.is_dir():
                raise typer.BadParameter(f"Path is a directory: {file}")
            parts.append(file.read_text(encoding="utf-8"))
    # 2. Otherwise combine piped stdin with any positional prompt arguments
    elif not sys.stdin.isatty():
        stdin_text = sys.stdin.read()
        if stdin_text.strip():
            parts.append(stdin_text.rstrip())

    # 3. Append positional prompt arguments if any
    if prompt:
        parts.append(" ".join(prompt))

    # 4. If we have nothing resolved, raise error
    resolved = "\n".join(parts).strip()
    if not resolved:
        raise typer.BadParameter(
            "Error: Missing prompt text. Please provide a prompt argument, use --file, or pipe input."
        )

    # 5. Configurable prompt size guardrail
    from .config import Config

    config = Config.load()
    limit = config.max_prompt_chars

    if len(resolved) > limit:
        msg = f"Warning: The prompt size ({len(resolved):,} characters) exceeds the limit of {limit:,} characters."
        if sys.stdin.isatty():
            if not typer.confirm(f"{msg} Do you want to send it anyway?"):
                raise typer.Abort()
        else:
            raise typer.BadParameter(
                f"{msg}\nTo allow larger prompts, increase 'max_prompt_chars' in your ~/.acpterm/config.json."
            )

    return resolved


@app.command()
def prompt(
    ctx: typer.Context,
    prompt: Annotated[
        list[str] | None, typer.Argument(help="Prompt text to send to the agent")
    ] = None,
    file: Annotated[
        Path | None,
        typer.Option("--file", "-f", help="Read prompt from file (use '-' for stdin)"),
    ] = None,
    resource: Annotated[
        list[Path] | None,
        typer.Option(
            "--resource",
            "-r",
            help="Attach resource files (supports tab-completion)",
            exists=True,
            file_okay=True,
            dir_okay=False,
            resolve_path=True,
        ),
    ] = None,
    export: Annotated[
        Path | None,
        typer.Option(
            "--export",
            "-e",
            help="Export session run transcript to a Markdown file",
            file_okay=True,
            dir_okay=False,
            writable=True,
            resolve_path=True,
        ),
    ] = None,
    on_turn_end: Annotated[
        str | None,
        typer.Option(
            "--on-turn-end",
            "-k",
            help="Shell command or script to execute when turn completes",
        ),
    ] = None,
    chain_prompt: Annotated[
        str | None,
        typer.Option(
            "--chain-prompt",
            help="Follow-up prompt to send automatically when turn completes",
        ),
    ] = None,
    ephemeral: Annotated[
        bool,
        typer.Option(
            "--ephemeral",
            "-E",
            help="Run one-shot without persisting session state",
        ),
    ] = False,
    session: Annotated[
        str | None,
        typer.Option(
            "-s",
            "--session",
            help="Session name (overrides global -s)",
            autocompletion=complete_session,
        ),
    ] = None,
    fork: Annotated[
        str | None,
        typer.Option(
            "--fork",
            help="Fork from a saved session name or raw session ID",
            autocompletion=complete_session,
        ),
    ] = None,
    on_permission: Annotated[
        str | None,
        typer.Option(
            "--on-permission",
            "-p",
            help="Policy hook command to evaluate permission requests (exit 0=allow, 1=deny, 2=fallback)",
        ),
    ] = None,
    config: Annotated[
        list[str] | None,
        typer.Option(
            "--config",
            metavar="KEY=VALUE",
            help="Set a session config option (repeatable), e.g. --config thought_level=medium",
        ),
    ] = None,
) -> None:
    """Send a prompt to the agent (saves session for subsequent prompts unless --ephemeral is used)."""
    agent_binary = _require_agent(ctx)
    prompt_text = _resolve_prompt_text(prompt, file)
    from .config import Config

    cli_format: OutputFormat | None = ctx.obj.get("format")
    effective_format = _resolve_output_format(
        cli_format, config_default=Config.load().format
    )
    quiet = effective_format != "text"
    config_overrides = _parse_config_overrides(config, quiet=quiet)
    session_name = session or ctx.obj["session_name"]
    fork_from = fork
    if fork_from is not None:
        if ctx.obj.get("resume"):
            _emit_error("Cannot combine --resume with --fork.", quiet=quiet)
            raise typer.Exit(code=ExitCode.USAGE_ERROR)
        if not fork_from.strip():
            _emit_error(
                "--fork requires a session name or raw session ID.", quiet=quiet
            )
            raise typer.Exit(code=ExitCode.USAGE_ERROR)
        if not ephemeral and session_name == fork_from:
            _emit_error(
                f"Cannot fork '{fork_from}' into the same session name. "
                "Pass -s <new-name> or -E/--ephemeral.",
                quiet=quiet,
            )
            raise typer.Exit(code=ExitCode.USAGE_ERROR)
        fork_from = _resolve_fork_source(
            agent_binary,
            str(Path(ctx.obj["cwd"]).absolute()),
            fork_from,
        )
    _run_async(
        _run_prompt(
            agent_binary=agent_binary,
            prompt_text=prompt_text,
            session_name=session_name,
            auto_yes=ctx.obj["auto_yes"],
            permission_mode=ctx.obj.get("permission_mode"),
            persist=not ephemeral,
            fork_from=fork_from,
            verbose=ctx.obj.get("verbose", False),
            read_only=ctx.obj.get("read_only", False),
            resources=resource,
            export=export,
            model_override=ctx.obj.get("model"),
            mode_override=ctx.obj.get("mode"),
            on_turn_end=on_turn_end,
            chain_prompt=chain_prompt,
            on_permission=on_permission,
            project_root=ctx.obj["cwd"],
            additional_directories=ctx.obj.get("additional_directories"),
            mcp_servers=ctx.obj.get("mcp_servers"),
            config_overrides=config_overrides,
            enable_fs=not ctx.obj.get("no_fs", False),
            output_format=cli_format,
            json_strict=ctx.obj.get("json_strict", False),
            suppress_reads=ctx.obj.get("suppress_reads"),
            non_interactive_permissions=ctx.obj.get("non_interactive_permissions"),
            sandbox_override=ctx.obj.get("sandbox_override"),
        )
    )


def main() -> None:
    # Silence Pydantic serialization warnings for experimental ACP extension
    # fields (e.g. auth) in the CLI without mutating library-wide filters.
    warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
    app()
