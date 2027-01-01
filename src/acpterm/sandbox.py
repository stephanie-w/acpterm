"""Language-agnostic OS sandbox configuration, mount planning, and wrapping."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


type SandboxBackend = Literal["none", "bwrap", "podman"]
type SandboxNetwork = Literal["host", "none"]

STANDARD_SYSTEM_RO_DIRS: tuple[Path, ...] = (
    Path("/usr"),
    Path("/bin"),
    Path("/lib"),
    Path("/lib64"),
    Path("/sbin"),
    Path("/etc"),
)

RESOLV_CONF_PATH = Path("/etc/resolv.conf")
PODMAN_TLS_CERT_DIRS: tuple[Path, ...] = (
    Path("/etc/pki/tls/certs"),
    Path("/etc/ssl/certs"),
)
_TMP_ROOT = Path("/tmp")  # noqa: S108 - fixed host mount point inside sandbox

_CA_BUNDLE_ENV_VARS: tuple[str, ...] = (
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    "CURL_CA_BUNDLE",
)

_UNSAFE_AGENT_RW_DIRS: tuple[Path, ...] = (
    Path("/usr"),
    Path("/bin"),
    Path("/lib"),
    Path("/lib64"),
    Path("/sbin"),
    Path("/etc"),
    Path("/dev"),
    Path("/proc"),
    Path("/sys"),
    Path("/run"),
    Path("/var"),
    _TMP_ROOT,
    Path("/boot"),
    Path("/root"),
)

_DEFAULT_AGENT_RW_PATHS: dict[str, tuple[str, ...]] = {
    "kiro": ("~/.kiro", "~/.local/share/kiro-cli", "~/.aws/sso/cache"),
    "opencode": (
        "~/.local/share/opencode",
        "~/.config/opencode",
        "~/.cache/opencode",
    ),
    "agy": ("~/.gemini",),
}

_ENV_VAR_RE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


class SandboxConfig(BaseModel):
    """Validated configuration for OS-level process sandboxing."""

    model_config = ConfigDict(extra="forbid")

    backend: SandboxBackend = "none"
    image: str | None = None
    network: SandboxNetwork = "host"
    mask_env_file: bool = True
    masked_paths: list[str] = Field(default_factory=list)
    use_default_agent_paths: bool = True
    agent_rw_paths: list[str] = Field(default_factory=list)
    extra_ro_paths: list[str] = Field(default_factory=list)
    extra_rw_paths: list[str] = Field(default_factory=list)
    bwrap_binary: str = "bwrap"
    podman_binary: str = "podman"

    @field_validator("bwrap_binary", "podman_binary")
    @classmethod
    def _validate_binary(cls, value: str) -> str:
        if not value.strip():
            msg = "Sandbox binary must not be empty or whitespace-only"
            raise ValueError(msg)
        if "\x00" in value:
            msg = "Sandbox binary must not contain NUL bytes"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_podman_image(self) -> SandboxConfig:
        if self.backend == "podman" and (self.image is None or not self.image.strip()):
            msg = (
                "sandbox.image is required and must be non-blank when backend='podman'"
            )
            raise ValueError(msg)
        return self


class SandboxOverride(BaseModel):
    """Partial sandbox configuration used for per-agent or CLI overrides."""

    model_config = ConfigDict(extra="forbid")

    backend: SandboxBackend | None = None
    image: str | None = None
    network: SandboxNetwork | None = None
    mask_env_file: bool | None = None
    masked_paths: list[str] | None = None
    use_default_agent_paths: bool | None = None
    agent_rw_paths: list[str] | None = None
    extra_ro_paths: list[str] | None = None
    extra_rw_paths: list[str] | None = None
    bwrap_binary: str | None = None
    podman_binary: str | None = None

    @field_validator("bwrap_binary", "podman_binary")
    @classmethod
    def _validate_binary(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            msg = "Sandbox binary must not be empty or whitespace-only"
            raise ValueError(msg)
        if "\x00" in value:
            msg = "Sandbox binary must not contain NUL bytes"
            raise ValueError(msg)
        return value


@dataclass(frozen=True)
class SandboxContext:
    """Per-spawn host context used to plan sandbox mounts."""

    workspace: Path
    read_only_workspace: bool = False
    additional_directories: Sequence[Path] = ()
    agent_name: str | None = None
    env: Mapping[str, str] | None = None
    home_dir: Path | None = None
    git_common_dir: Path | None = None


@dataclass(frozen=True)
class WrappedCommand:
    """Result of wrapping a command with an OS sandbox backend."""

    command: list[str]
    extra_env: dict[str, str] = field(default_factory=dict)
    cleanup_paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class SandboxProbeResult:
    """Result of a zero-token sandbox backend preflight probe."""

    backend: SandboxBackend
    ok: bool
    detail: str
    remediation: str | None = None


def _resolve_home(home_dir: Path | None) -> Path:
    return (Path.home() if home_dir is None else home_dir).resolve()


def _expand_path(
    raw: str | Path,
    home: Path,
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Expand leading ``~`` and ``$VAR`` references against the sandbox context."""
    text = str(raw).strip()
    if not text:
        return None
    if "\x00" in text:
        msg = "Sandbox path must not contain NUL bytes"
        raise ValueError(msg)
    if env is not None:

        def _replace(match: re.Match[str]) -> str:
            name = match.group(1) or match.group(2) or ""
            if name in env:
                return env[name]
            return os.environ.get(name, "")

        text = _ENV_VAR_RE.sub(_replace, text).strip()
        if not text:
            return None
    if text == "~":
        return home
    if text.startswith("~/"):
        return home / text[2:]
    return Path(text)


def _standard_system_roots() -> tuple[Path, ...]:
    roots: set[Path] = set()
    for raw in STANDARD_SYSTEM_RO_DIRS:
        roots.add(raw)
        roots.add(raw.resolve(strict=False))
    return tuple(sorted(roots, key=str))


def _is_under_any(path: Path, roots: Sequence[Path]) -> bool:
    return any(path == root or path.is_relative_to(root) for root in roots)


def _is_covered_by_standard_system_dirs(path: Path) -> bool:
    roots = _standard_system_roots()
    return _is_under_any(path, roots) or _is_under_any(
        path.resolve(strict=False), roots
    )


def resolve_dns_ro_paths(
    config: SandboxConfig | SandboxNetwork,
    *,
    resolv_conf: Path | None = None,
) -> list[Path]:
    """Return extra RO targets needed for ``/etc/resolv.conf`` symlinks.

    WSL2 and ``systemd-resolved`` hosts point ``/etc/resolv.conf`` at paths
    outside the standard system RO mounts, leaving a dangling symlink inside
    the sandbox unless the resolved target is mounted as well.
    """
    network = config.network if isinstance(config, SandboxConfig) else config
    if network == "none":
        return []
    path = RESOLV_CONF_PATH if resolv_conf is None else resolv_conf
    try:
        target = path.resolve(strict=True)
    except OSError:
        return []
    if not target.exists() or not target.is_file():
        return []
    if _is_covered_by_standard_system_dirs(target):
        return []
    return [target]


def resolve_ca_bundle_ro_paths(
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> list[Path]:
    """Return existing corporate TLS CA bundle files referenced by the env."""
    effective_env: Mapping[str, str] = os.environ if env is None else env
    home = _resolve_home(home_dir)
    paths: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        if path not in seen:
            seen.add(path)
            paths.append(path)

    for var in _CA_BUNDLE_ENV_VARS:
        raw = effective_env.get(var)
        if raw is None or not raw.strip():
            continue
        expanded = _expand_path(raw, home, effective_env)
        if expanded is None or not expanded.exists() or not expanded.is_file():
            continue
        absolute = Path(os.path.abspath(expanded))
        _add(absolute)
        if absolute.is_symlink():
            try:
                target = absolute.resolve(strict=True)
            except OSError:
                continue
            if target.is_file() and not _is_covered_by_standard_system_dirs(target):
                _add(target)
    return paths


def detect_linked_git_common_dir(
    workspace: Path,
    git_common_dir: Path | None = None,
) -> Path | None:
    """Return ``<main-repo>/.git`` when ``workspace`` is a linked git worktree."""
    ws = workspace.resolve()
    if git_common_dir is not None and git_common_dir.exists():
        resolved = git_common_dir.resolve()
        if resolved == ws or resolved.is_relative_to(ws):
            return None
        return resolved

    dot_git = ws / ".git"
    if not dot_git.is_file():
        return None
    try:
        contents = dot_git.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    gitdir_raw: str | None = None
    for line in contents.splitlines():
        stripped = line.strip()
        if stripped.startswith("gitdir:"):
            gitdir_raw = stripped[len("gitdir:") :].strip()
            break
    if not gitdir_raw:
        return None

    gitdir = Path(gitdir_raw)
    if not gitdir.is_absolute():
        gitdir = ws / gitdir
    gitdir = gitdir.resolve(strict=False)

    common: Path | None = None
    commondir_file = gitdir / "commondir"
    if commondir_file.is_file():
        try:
            common_raw = commondir_file.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            common_raw = ""
        if common_raw:
            common_path = Path(common_raw)
            if not common_path.is_absolute():
                common_path = gitdir / common_path
            common = common_path.resolve(strict=False)
    if common is None and gitdir.parent.name == "worktrees":
        common = gitdir.parent.parent.resolve(strict=False)
    if common is None or not common.exists():
        return None
    common_resolved = common.resolve()
    if common_resolved == ws or common_resolved.is_relative_to(ws):
        return None
    return common_resolved


def _resolve_command_executable(command: Sequence[str]) -> str | None:
    """Return the executable token, unwrapping leading ``env KEY=VALUE`` prefixes."""
    if not command:
        return None
    idx = 0
    if Path(command[0]).name == "env":
        idx = 1
        while idx < len(command):
            arg = command[idx]
            if arg == "--":
                idx += 1
                break
            if arg in ("-u", "--unset", "-C", "--chdir"):
                idx += 2 if idx + 1 < len(command) else 1
                continue
            if arg.startswith("-") or "=" in arg:
                idx += 1
                continue
            break
    if idx >= len(command):
        return None
    return command[idx]


def resolve_home_binary_ro_paths(
    command: Sequence[str],
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> list[Path]:
    """Return RO host binary directories under ``$HOME`` for ``command``."""
    effective_env: Mapping[str, str] = os.environ if env is None else env
    home = _resolve_home(home_dir)
    paths: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        if path not in seen:
            seen.add(path)
            paths.append(path)

    local_bin = home / ".local" / "bin"
    if local_bin.exists():
        _add(local_bin.resolve())

    raw_bin = _resolve_command_executable(command)
    if raw_bin is None:
        return paths
    expanded = _expand_path(raw_bin, home)
    if expanded is None:
        return paths

    candidate: Path | None
    if expanded.is_absolute() or os.sep in raw_bin:
        candidate = expanded if expanded.is_absolute() else Path.cwd() / expanded
    else:
        found = shutil.which(raw_bin, path=effective_env.get("PATH"))
        candidate = Path(found) if found else None
    if candidate is None:
        return paths
    try:
        resolved_exe = candidate.resolve()
    except (OSError, RuntimeError):
        return paths
    if resolved_exe == home or not resolved_exe.is_relative_to(home):
        return paths
    parent = resolved_exe.parent
    if parent == home or not parent.is_relative_to(home):
        return paths
    if parent.exists():
        _add(parent.resolve())
    return paths


def _copilot_config_dir_arg(command: Sequence[str]) -> str | None:
    config_dir: str | None = None
    idx = 0
    while idx < len(command):
        arg = command[idx]
        if arg == "--config-dir":
            if idx + 1 < len(command):
                value = command[idx + 1].strip()
                if value:
                    config_dir = value
            idx += 2
            continue
        if arg.startswith("--config-dir="):
            value = arg.split("=", 1)[1].strip()
            if value:
                config_dir = value
        idx += 1
    return config_dir


def _leading_env_copilot_home(command: Sequence[str]) -> str | None:
    if not command or Path(command[0]).name != "env":
        return None
    inline: str | None = None
    idx = 1
    while idx < len(command):
        arg = command[idx]
        if arg == "--":
            break
        if arg in ("-u", "--unset", "-C", "--chdir"):
            idx += 2 if idx + 1 < len(command) else 1
            continue
        if arg.startswith("-"):
            idx += 1
            continue
        if "=" in arg:
            name, value = arg.split("=", 1)
            if name == "COPILOT_HOME" and value.strip():
                inline = value.strip()
            idx += 1
            continue
        break
    return inline


def _validate_safe_agent_rw_path(path: Path, home: Path) -> None:
    resolved = path.resolve(strict=False)
    if resolved == Path("/"):
        msg = f"Refusing unsafe sandbox RW mount {str(resolved)!r}: filesystem root"
        raise ValueError(msg)
    if resolved == home or home.is_relative_to(resolved):
        msg = (
            f"Refusing unsafe sandbox RW mount {str(resolved)!r}: $HOME or its ancestor"
        )
        raise ValueError(msg)
    for root in _UNSAFE_AGENT_RW_DIRS:
        candidates = {root, root.resolve(strict=False)}
        for candidate in candidates:
            if resolved == candidate:
                msg = f"Refusing unsafe sandbox RW mount {str(resolved)!r}: system directory"
                raise ValueError(msg)
            # /tmp is commonly used as a test directory root; only reject the
            # directory itself, while still failing closed for nested system paths.
            if candidate != _TMP_ROOT and resolved.is_relative_to(candidate):
                msg = (
                    f"Refusing unsafe sandbox RW mount {str(resolved)!r}: "
                    "inside system directory"
                )
                raise ValueError(msg)


def resolve_agent_rw_paths(
    agent_name: str | None,
    command: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> list[Path]:
    """Resolve existing built-in RW state directories for ``agent_name``."""
    normalized = (agent_name or "").strip().lower()
    if not normalized:
        return []
    effective_env: Mapping[str, str] = os.environ if env is None else env
    home = _resolve_home(home_dir)

    if normalized == "copilot":
        config_dir = _copilot_config_dir_arg(command)
        inline_home = _leading_env_copilot_home(command)
        env_home = (effective_env.get("COPILOT_HOME") or "").strip()
        if config_dir:
            raw_paths: tuple[str, ...] = (config_dir,)
        elif inline_home:
            raw_paths = (inline_home,)
        elif env_home:
            raw_paths = (env_home,)
        else:
            raw_paths = ("~/.copilot",)
    else:
        raw_paths = _DEFAULT_AGENT_RW_PATHS.get(normalized, ())

    resolved_paths: list[Path] = []
    for raw in raw_paths:
        expanded = _expand_path(raw, home, effective_env)
        if expanded is None:
            continue
        resolved = expanded.resolve(strict=False)
        _validate_safe_agent_rw_path(resolved, home)
        if resolved.exists() and resolved not in resolved_paths:
            resolved_paths.append(resolved)
    return resolved_paths


def plan_mounts(
    command: Sequence[str],
    config: SandboxConfig,
    context: SandboxContext,
) -> tuple[list[Path], list[Path]]:
    """Plan deduplicated existing ``(ro_mounts, rw_mounts)`` for ``context``."""
    home = _resolve_home(context.home_dir)
    env: Mapping[str, str] = os.environ if context.env is None else context.env
    ro_mounts: list[Path] = []
    rw_mounts: list[Path] = []
    seen_ro: set[Path] = set()
    seen_rw: set[Path] = set()

    def _add_ro(path: Path | None) -> None:
        if path is None:
            return
        try:
            exists = path.exists()
        except OSError:
            return
        if not exists or path in seen_ro or path in seen_rw:
            return
        seen_ro.add(path)
        ro_mounts.append(path)

    def _add_rw(path: Path | None) -> None:
        if path is None:
            return
        try:
            exists = path.exists()
        except OSError:
            return
        if not exists or path in seen_rw:
            return
        if path in seen_ro:
            seen_ro.remove(path)
            ro_mounts.remove(path)
        seen_rw.add(path)
        rw_mounts.append(path)

    for path in resolve_dns_ro_paths(config):
        _add_ro(path)
    for path in resolve_ca_bundle_ro_paths(env, home):
        _add_ro(path)
    for path in resolve_home_binary_ro_paths(command, env, home):
        _add_ro(path)

    for raw in context.additional_directories:
        expanded = _expand_path(raw, home, env)
        if expanded is not None:
            _add_ro(expanded.resolve(strict=False))

    for raw in config.extra_ro_paths:
        expanded = _expand_path(raw, home, env)
        if expanded is not None:
            _add_ro(expanded.resolve(strict=False))

    if config.use_default_agent_paths:
        for path in resolve_agent_rw_paths(context.agent_name, command, env, home):
            _add_rw(path)
    for raw in config.agent_rw_paths:
        expanded = _expand_path(raw, home, env)
        if expanded is not None:
            _add_rw(expanded.resolve(strict=False))
    for raw in config.extra_rw_paths:
        expanded = _expand_path(raw, home, env)
        if expanded is not None:
            _add_rw(expanded.resolve(strict=False))

    return ro_mounts, rw_mounts


def _masked_path(path: Path) -> Path | None:
    if path.exists() and not path.is_dir():
        return Path(os.path.normpath(path))
    return None


def resolve_effective_masked_paths(
    config: SandboxConfig,
    workspace: Path,
    *,
    home_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> list[Path]:
    """Return normalized paths to mask, including non-existent workspace ``.env``.

    Unlike container bind-mount planning, this does not require targets to exist
    so host-side filesystem operations can also reject writes to masked paths.
    """
    home = _resolve_home(home_dir)
    effective_env: Mapping[str, str] = os.environ if env is None else env
    masked: list[Path] = []
    if config.mask_env_file:
        masked.append(Path(os.path.normpath(workspace / ".env")))
    for raw in config.masked_paths:
        expanded = _expand_path(raw, home, effective_env)
        if expanded is None:
            continue
        candidate = expanded if expanded.is_absolute() else workspace / expanded
        normalized = Path(os.path.normpath(candidate))
        if normalized not in masked:
            masked.append(normalized)
    return masked


def _resolve_masked_paths(
    config: SandboxConfig,
    workspace: Path,
    home: Path,
    effective_env: Mapping[str, str],
) -> list[Path]:
    """Return existing non-directory paths whose contents must be masked."""
    masked: list[Path] = []
    for candidate in resolve_effective_masked_paths(
        config, workspace, home_dir=home, env=effective_env
    ):
        mask_path = _masked_path(candidate)
        if mask_path is not None and mask_path not in masked:
            masked.append(mask_path)
    return masked


def _write_podman_env_file(env: Mapping[str, str]) -> Path:
    """Write environment entries to a mode-0600 temporary file for Podman."""
    path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="acpterm-podman-env-",
            suffix=".env",
            delete=False,
        ) as handle:
            path = Path(handle.name)
            os.chmod(path, 0o600)
            for key in sorted(env):
                value = env[key]
                if not key or "\x00" in key or "\n" in key or "\r" in key:
                    continue
                if "\n" in value or "\r" in value:
                    continue
                handle.write(f"{key}={value}\n")
        return path
    except BaseException:
        if path is not None:
            path.unlink(missing_ok=True)
        raise


def _collect_home_tmpfs_dirs(
    home: Path,
    mounted_dirs: Sequence[Path],
    bind_targets: Sequence[Path],
) -> list[Path]:
    """Return ``$HOME`` and unmounted intermediate parents needing tmpfs."""

    def _covered(path: Path) -> bool:
        return any(path == d or path.is_relative_to(d) for d in mounted_dirs)

    tmpfs_dirs: set[Path] = set()
    if not _covered(home):
        tmpfs_dirs.add(home)
    for target in bind_targets:
        if target == home or not target.is_relative_to(home):
            continue
        for ancestor in target.parents:
            if ancestor == home or not ancestor.is_relative_to(home):
                break
            if not _covered(ancestor):
                tmpfs_dirs.add(ancestor)
    return sorted(tmpfs_dirs, key=lambda p: (len(p.parts), str(p)))


def _wrap_podman(
    command: Sequence[str],
    config: SandboxConfig,
    context: SandboxContext,
) -> WrappedCommand:
    """Wrap ``command`` with the rootless Podman backend."""
    if config.image is None or not config.image.strip():
        msg = "sandbox.image is required and must be non-blank when backend='podman'"
        raise ValueError(msg)
    image = config.image.strip()

    home = _resolve_home(context.home_dir)
    workspace = context.workspace.resolve()
    effective_env: Mapping[str, str] = (
        os.environ if context.env is None else context.env
    )
    ro_mounts, rw_mounts = plan_mounts(command, config, context)
    env_file_path = _write_podman_env_file(effective_env)

    try:
        emitted_ro: set[Path] = set()
        ro_paths: list[Path] = []
        rw_set = set(rw_mounts)
        for path in (*PODMAN_TLS_CERT_DIRS, *ro_mounts):
            if (not path.exists()) or path in emitted_ro or path in rw_set:
                continue
            emitted_ro.add(path)
            ro_paths.append(path)

        rw_paths: list[Path] = []
        for path in rw_mounts:
            if not path.exists() or path in rw_paths:
                continue
            rw_paths.append(path)

        ws_mode = "ro" if context.read_only_workspace else "rw"
        git_common_dir = detect_linked_git_common_dir(workspace, context.git_common_dir)
        if git_common_dir is not None and not git_common_dir.exists():
            git_common_dir = None
        masked_paths = _resolve_masked_paths(config, workspace, home, effective_env)

        bind_targets = [
            *ro_paths,
            *rw_paths,
            workspace,
            *([git_common_dir] if git_common_dir is not None else []),
            *masked_paths,
        ]
        mounted_dirs: list[Path] = []
        for path in (
            *ro_paths,
            *rw_paths,
            workspace,
            *([git_common_dir] if git_common_dir is not None else []),
        ):
            if path.is_dir() and path not in mounted_dirs:
                mounted_dirs.append(path)
        tmpfs_dirs = _collect_home_tmpfs_dirs(home, mounted_dirs, bind_targets)

        argv: list[str] = [
            config.podman_binary,
            "run",
            "--rm",
            "-i",
            "--userns=keep-id",
            f"--network={config.network}",
            "--tmpfs",
            str(_TMP_ROOT),
            "--env-file",
            str(env_file_path),
        ]
        for dir_path in tmpfs_dirs:
            argv.extend(["--tmpfs", f"{dir_path}:U"])
        for path in ro_paths:
            argv.extend(["-v", f"{path}:{path}:ro"])
        for path in rw_paths:
            argv.extend(["-v", f"{path}:{path}:rw"])
        argv.extend(["-v", f"{workspace}:{workspace}:{ws_mode}"])
        if git_common_dir is not None:
            argv.extend(["-v", f"{git_common_dir}:{git_common_dir}:{ws_mode}"])
        for mask_path in masked_paths:
            argv.extend(["-v", f"/dev/null:{mask_path}:ro"])
        argv.extend(["-w", str(workspace), image, *command])
        return WrappedCommand(command=argv, cleanup_paths=(env_file_path,))
    except BaseException:
        env_file_path.unlink(missing_ok=True)
        raise


def wrap_command(
    command: Sequence[str],
    config: SandboxConfig,
    context: SandboxContext,
) -> WrappedCommand:
    """Wrap ``command`` for ``config.backend`` using host mounts from ``context``."""
    if not command:
        msg = "Sandbox command must not be empty"
        raise ValueError(msg)
    if config.backend == "none":
        return WrappedCommand(command=list(command))
    if config.backend == "podman":
        return _wrap_podman(command, config, context)
    if config.backend != "bwrap":
        msg = f"Unsupported sandbox backend: {config.backend!r}"
        raise ValueError(msg)

    home = _resolve_home(context.home_dir)
    workspace = context.workspace.resolve()
    ro_mounts, rw_mounts = plan_mounts(command, config, context)

    argv: list[str] = [
        config.bwrap_binary,
        "--die-with-parent",
        "--unshare-pid",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
    ]
    if config.network == "none":
        argv.append("--unshare-net")

    for sys_dir in STANDARD_SYSTEM_RO_DIRS:
        if sys_dir.is_dir():
            argv.extend(["--ro-bind", str(sys_dir), str(sys_dir)])

    argv.extend(["--tmpfs", "/tmp"])  # noqa: S108 - private tmpfs inside sandbox
    argv.extend(["--tmpfs", str(home)])

    emitted_ro: set[Path] = set()
    for path in ro_mounts:
        if _is_covered_by_standard_system_dirs(path):
            continue
        if path in emitted_ro:
            continue
        if not path.exists():
            continue
        emitted_ro.add(path)
        argv.extend(["--ro-bind", str(path), str(path)])

    emitted_rw: set[Path] = set()
    for path in rw_mounts:
        if path in emitted_rw or not path.exists():
            continue
        emitted_rw.add(path)
        argv.extend(["--bind", str(path), str(path)])

    ws_flag = "--ro-bind" if context.read_only_workspace else "--bind"
    argv.extend([ws_flag, str(workspace), str(workspace)])

    git_common_dir = detect_linked_git_common_dir(workspace, context.git_common_dir)
    if git_common_dir is not None and git_common_dir.exists():
        argv.extend([ws_flag, str(git_common_dir), str(git_common_dir)])

    effective_env: Mapping[str, str] = (
        os.environ if context.env is None else context.env
    )
    for mask_path in _resolve_masked_paths(config, workspace, home, effective_env):
        argv.extend(["--ro-bind", "/dev/null", str(mask_path)])

    argv.extend(["--chdir", str(workspace), "--", *command])
    return WrappedCommand(command=argv)


def _probe_podman(
    config: SandboxConfig,
    *,
    timeout: float,
) -> SandboxProbeResult:
    """Verify the Podman binary and local image availability."""
    if config.image is None or not config.image.strip():
        return SandboxProbeResult(
            backend="podman",
            ok=False,
            detail=(
                "sandbox.image is required and must be non-blank for the "
                "podman backend."
            ),
            remediation=(
                "Set sandbox.image to a local Podman image reference (for "
                "example 'localhost/agent:latest') and build or pull it."
            ),
        )
    image = config.image.strip()
    binary = shutil.which(config.podman_binary)
    if binary is None:
        return SandboxProbeResult(
            backend="podman",
            ok=False,
            detail=f"Podman binary {config.podman_binary!r} not found on PATH.",
            remediation=(
                "Install Podman (for example 'sudo dnf install podman' or "
                "'sudo apt install podman') or set sandbox.podman_binary to "
                "the podman executable path."
            ),
        )

    probe_command = [binary, "image", "exists", image]
    try:
        proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
            probe_command,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return SandboxProbeResult(
            backend="podman",
            ok=False,
            detail=f"podman image exists probe timed out after {timeout}s.",
            remediation=(
                "Check for a hung Podman daemon or storage lock, verify "
                f"'podman image exists {image}' completes manually, or "
                "switch sandbox.backend to 'bwrap' or 'none'."
            ),
        )
    except OSError as exc:
        return SandboxProbeResult(
            backend="podman",
            ok=False,
            detail=f"podman image exists probe failed to execute: {exc}",
            remediation=(
                "Verify the podman binary is executable and runnable by the "
                "current user, or set sandbox.podman_binary to a valid path."
            ),
        )

    if proc.returncode != 0:
        output = (proc.stderr or proc.stdout or "").strip()
        detail = (
            f"podman image exists failed (exit code {proc.returncode}): {output}"
            if output
            else (
                f"podman local image {image!r} is missing "
                f"(exit code {proc.returncode})."
            )
        )
        return SandboxProbeResult(
            backend="podman",
            ok=False,
            detail=detail,
            remediation=(
                f"Pull or build the image (for example 'podman pull {image}') "
                "or update sandbox.image / sandbox.backend."
            ),
        )
    return SandboxProbeResult(
        backend="podman",
        ok=True,
        detail=f"podman operational ({binary}, image {image!r})",
    )


def probe_sandbox(
    config: SandboxConfig,
    *,
    timeout: float = 5.0,
) -> SandboxProbeResult:
    """Run a zero-token preflight check for the configured sandbox backend."""
    if config.backend == "none":
        return SandboxProbeResult(
            backend="none",
            ok=True,
            detail="OS sandbox disabled (backend = 'none')",
        )
    if config.backend == "podman":
        return _probe_podman(config, timeout=timeout)
    if config.backend != "bwrap":
        return SandboxProbeResult(
            backend=config.backend,
            ok=False,
            detail=f"Unknown sandbox backend: {config.backend!r}",
            remediation="Set sandbox.backend to 'none', 'bwrap', or 'podman'.",
        )

    binary = shutil.which(config.bwrap_binary)
    if binary is None:
        return SandboxProbeResult(
            backend="bwrap",
            ok=False,
            detail=f"Bubblewrap binary {config.bwrap_binary!r} not found on PATH.",
            remediation=(
                "Install bubblewrap (for example 'sudo apt install bubblewrap') "
                "or set sandbox.bwrap_binary to the bwrap executable path."
            ),
        )

    probe_command = [
        binary,
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--unshare-pid",
        "--",
        "true",
    ]
    try:
        proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
            probe_command,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return SandboxProbeResult(
            backend="bwrap",
            ok=False,
            detail=f"bwrap smoke probe timed out after {timeout}s.",
            remediation=(
                "Check for a hung or blocked user namespace setup and verify "
                "unprivileged user namespaces / AppArmor allow bwrap, or "
                "switch sandbox.backend to 'none' or 'podman'."
            ),
        )
    except OSError as exc:
        return SandboxProbeResult(
            backend="bwrap",
            ok=False,
            detail=f"bwrap smoke probe failed to execute: {exc}",
            remediation=(
                "Verify the bwrap binary is executable and unprivileged user "
                "namespaces are allowed by the kernel and AppArmor."
            ),
        )

    if proc.returncode != 0:
        output = (proc.stderr or proc.stdout or "").strip()
        detail = (
            f"bwrap smoke probe failed (exit code {proc.returncode}): {output}"
            if output
            else f"bwrap smoke probe failed with exit code {proc.returncode}"
        )
        return SandboxProbeResult(
            backend="bwrap",
            ok=False,
            detail=detail,
            remediation=(
                "Verify unprivileged user namespaces are enabled and not "
                "blocked by AppArmor (for example check "
                "'kernel.unprivileged_userns_clone' and "
                "'apparmor_restrict_unprivileged_userns'), or switch "
                "sandbox.backend to 'none' or 'podman'."
            ),
        )
    return SandboxProbeResult(
        backend="bwrap",
        ok=True,
        detail=f"bwrap operational ({binary})",
    )
