"""Unit tests for the OS sandbox models, mount planner, wrapper, and probe."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

from pydantic import ValidationError
import pytest

from acpterm import sandbox as sb


def _make_tree(root: Path, *relative: str) -> list[Path]:
    paths: list[Path] = []
    for item in relative:
        path = root / item
        path.mkdir(parents=True, exist_ok=True)
        paths.append(path)
    return paths


def _isolate_tempdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    temp_dir = tmp_path / "tmpdir"
    temp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))
    return temp_dir


def _mount_values(argv: list[str], flag: str) -> list[str]:
    return [argv[index + 1] for index, token in enumerate(argv) if token == flag]


def test_config_defaults() -> None:
    config = sb.SandboxConfig()

    assert config.backend == "none"
    assert config.image is None
    assert config.network == "host"
    assert config.mask_env_file is True
    assert config.masked_paths == []
    assert config.use_default_agent_paths is True
    assert config.agent_rw_paths == []
    assert config.extra_ro_paths == []
    assert config.extra_rw_paths == []
    assert config.bwrap_binary == "bwrap"
    assert config.podman_binary == "podman"


def test_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        sb.SandboxConfig.model_validate({"unknown": True})


@pytest.mark.parametrize(
    "backend", ["none", "bwrap", "podman"], ids=lambda value: str(value)
)
def test_config_accepts_valid_backends(backend: str) -> None:
    payload: dict[str, object] = {"backend": backend}
    if backend == "podman":
        payload["image"] = "localhost/agent:latest"
    assert sb.SandboxConfig.model_validate(payload).backend == backend


@pytest.mark.parametrize("network", ["host", "none"])
def test_config_accepts_valid_networks(network: str) -> None:
    assert sb.SandboxConfig.model_validate({"network": network}).network == network


@pytest.mark.parametrize("image", [None, "", "   ", "\t\n"])
def test_config_podman_requires_non_blank_image(image: str | None) -> None:
    with pytest.raises(ValidationError):
        sb.SandboxConfig(backend="podman", image=image)


@pytest.mark.parametrize("binary", ["", "   ", "bwrap\x00"])
def test_config_rejects_invalid_binaries(binary: str) -> None:
    with pytest.raises(ValidationError):
        sb.SandboxConfig(bwrap_binary=binary)
    with pytest.raises(ValidationError):
        sb.SandboxConfig(podman_binary=binary)


def test_config_allows_blank_image_for_non_podman() -> None:
    assert sb.SandboxConfig(backend="bwrap", image="  ").image == "  "


def test_override_defaults_all_none() -> None:
    override = sb.SandboxOverride()

    assert override.model_dump() == {
        "backend": None,
        "image": None,
        "network": None,
        "mask_env_file": None,
        "masked_paths": None,
        "use_default_agent_paths": None,
        "agent_rw_paths": None,
        "extra_ro_paths": None,
        "extra_rw_paths": None,
        "bwrap_binary": None,
        "podman_binary": None,
    }


def test_override_accepts_partial_fields() -> None:
    override = sb.SandboxOverride(backend="none", extra_ro_paths=["/opt/x"])

    assert override.backend == "none"
    assert override.image is None
    assert override.extra_ro_paths == ["/opt/x"]


@pytest.mark.parametrize(
    "payload",
    [{"backnd": "bwrap"}, {"backend": "docker"}, {"network": "bridge"}],
    ids=["unknown_key", "unknown_backend", "unknown_network"],
)
def test_override_rejects_unknown_keys_and_invalid_enums(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        sb.SandboxOverride.model_validate(payload)


@pytest.mark.parametrize("binary", ["", "   ", "bwrap\x00"])
def test_override_rejects_invalid_binaries(binary: str) -> None:
    with pytest.raises(ValidationError):
        sb.SandboxOverride(bwrap_binary=binary)
    with pytest.raises(ValidationError):
        sb.SandboxOverride(podman_binary=binary)


def test_resolve_effective_masked_paths_includes_nonexistent_env(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()

    paths = sb.resolve_effective_masked_paths(
        sb.SandboxConfig(mask_env_file=True), workspace
    )

    assert paths == [workspace / ".env"]
    assert not (workspace / ".env").exists()


def test_resolve_effective_masked_paths_skips_env_when_disabled(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / ".env").write_text("SECRET=1", encoding="utf-8")

    paths = sb.resolve_effective_masked_paths(
        sb.SandboxConfig(mask_env_file=False), workspace
    )

    assert paths == []


def test_resolve_effective_masked_paths_expands_and_dedupes(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "ws"
    workspace.mkdir()
    env = {"SECRET_DIR": str(tmp_path / "from-env")}
    config = sb.SandboxConfig(
        mask_env_file=True,
        masked_paths=[
            "sub/../secret.txt",
            str(workspace / "secret.txt"),
            "~/token",
            "$SECRET_DIR/key",
            "${SECRET_DIR}/key",
            "   ",
            ".env",
        ],
    )

    paths = sb.resolve_effective_masked_paths(config, workspace, home_dir=home, env=env)

    assert paths == [
        workspace / ".env",
        workspace / "secret.txt",
        home / "token",
        tmp_path / "from-env" / "key",
    ]


def test_resolve_effective_masked_paths_rejects_nul(tmp_path: Path) -> None:
    config = sb.SandboxConfig(masked_paths=["bad\x00path"])

    with pytest.raises(ValueError, match="NUL"):
        sb.resolve_effective_masked_paths(config, tmp_path)


def test_dns_symlink_outside_system_dirs_is_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "mnt" / "wsl" / "resolv.conf"
    target.parent.mkdir(parents=True)
    target.write_text("nameserver 1.1.1.1\n", encoding="utf-8")
    resolv = tmp_path / "etc" / "resolv.conf"
    resolv.parent.mkdir(parents=True)
    resolv.symlink_to(target)
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", resolv)

    assert sb.resolve_dns_ro_paths(sb.SandboxConfig(network="host")) == [
        target.resolve()
    ]
    assert sb.resolve_dns_ro_paths(sb.SandboxConfig(network="none")) == []


def test_dns_target_inside_system_dirs_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    system_root = tmp_path / "usr"
    target = system_root / "share" / "resolv.conf"
    target.parent.mkdir(parents=True)
    target.write_text("nameserver 1.1.1.1\n", encoding="utf-8")
    resolv = target
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", resolv)
    monkeypatch.setattr(sb, "STANDARD_SYSTEM_RO_DIRS", (system_root,))

    assert sb.resolve_dns_ro_paths(sb.SandboxConfig(network="host")) == []


def test_dns_regular_file_under_etc_needs_no_extra_mount(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolv = Path("/etc/hosts")
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", resolv)
    assert sb.resolve_dns_ro_paths(sb.SandboxConfig(network="host")) == []


def test_ca_bundle_existing_files_are_mounted(tmp_path: Path) -> None:
    cert = tmp_path / "corp-ca.pem"
    cert.write_text("cert", encoding="utf-8")
    missing = tmp_path / "missing.pem"
    env = {
        "SSL_CERT_FILE": str(cert),
        "REQUESTS_CA_BUNDLE": "",
        "NODE_EXTRA_CA_CERTS": str(missing),
        "CURL_CA_BUNDLE": str(cert),
    }

    assert sb.resolve_ca_bundle_ro_paths(env) == [cert.resolve()]


def test_ca_bundle_symlink_target_outside_system_is_mounted(tmp_path: Path) -> None:
    target = tmp_path / "shared" / "ca.pem"
    target.parent.mkdir(parents=True)
    target.write_text("cert", encoding="utf-8")
    link = tmp_path / "ca-link.pem"
    link.symlink_to(target)
    env = {"SSL_CERT_FILE": str(link), "PATH": ""}

    paths = sb.resolve_ca_bundle_ro_paths(env)

    assert link in paths
    assert target.resolve() in paths


def test_ca_bundle_uses_os_environ_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cert = tmp_path / "ca.pem"
    cert.write_text("cert", encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("NODE_EXTRA_CA_CERTS", raising=False)
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)

    assert sb.resolve_ca_bundle_ro_paths(None) == [cert.resolve()]


def test_ca_bundle_directory_is_ignored(tmp_path: Path) -> None:
    directory = tmp_path / "certs"
    directory.mkdir()
    env = {"SSL_CERT_FILE": str(directory)}
    assert sb.resolve_ca_bundle_ro_paths(env) == []


def test_ca_bundle_expands_home_relative_path(tmp_path: Path) -> None:
    home = tmp_path / "home"
    cert = home / "certs" / "ca.pem"
    cert.parent.mkdir(parents=True)
    cert.write_text("cert", encoding="utf-8")

    assert sb.resolve_ca_bundle_ro_paths(
        {"SSL_CERT_FILE": "~/certs/ca.pem"}, home_dir=home
    ) == [cert.resolve()]


def test_detect_linked_git_worktree_with_commondir(tmp_path: Path) -> None:
    main = tmp_path / "main"
    git_dir = main / ".git"
    worktree_git = git_dir / "worktrees" / "issue"
    worktree_git.mkdir(parents=True)
    (worktree_git / "commondir").write_text("../..\n", encoding="utf-8")
    workspace = tmp_path / "worktree"
    workspace.mkdir()
    (workspace / ".git").write_text(f"gitdir: {worktree_git}\n", encoding="utf-8")

    assert sb.detect_linked_git_common_dir(workspace) == git_dir.resolve()


def test_detect_linked_git_worktree_fallback_parent_parent(tmp_path: Path) -> None:
    main = tmp_path / "main"
    worktree_git = main / ".git" / "worktrees" / "issue"
    worktree_git.mkdir(parents=True)
    workspace = tmp_path / "worktree"
    workspace.mkdir()
    (workspace / ".git").write_text(f"gitdir: {worktree_git}\n", encoding="utf-8")

    assert sb.detect_linked_git_common_dir(workspace) == (main / ".git").resolve()


def test_detect_git_commondir_skips_main_checkout(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    (workspace / ".git").mkdir(parents=True)
    assert sb.detect_linked_git_common_dir(workspace) is None


def test_detect_git_commondir_uses_context_override(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    common = tmp_path / "main" / ".git"
    common.mkdir(parents=True)

    assert (
        sb.detect_linked_git_common_dir(workspace, git_common_dir=common)
        == common.resolve()
    )


def test_detect_git_commondir_rejects_target_inside_workspace(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    nested = workspace / "nested"
    nested.mkdir(parents=True)
    (workspace / ".git").write_text("not a gitdir line\n", encoding="utf-8")

    assert sb.detect_linked_git_common_dir(workspace, git_common_dir=nested) is None


def test_home_binary_includes_local_bin_and_unwrapped_executable(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    local_bin = home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    tool_dir = home / "tools" / "bin"
    tool_dir.mkdir(parents=True)
    executable = tool_dir / "agent"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)

    paths = sb.resolve_home_binary_ro_paths(
        ["/usr/bin/env", "FOO=bar", "--", str(executable)],
        env={"PATH": ""},
        home_dir=home,
    )

    assert paths == [local_bin.resolve(), tool_dir.resolve()]


def test_home_binary_resolves_via_path(tmp_path: Path) -> None:
    home = tmp_path / "home"
    bin_dir = home / "custom-bin"
    bin_dir.mkdir(parents=True)
    executable = bin_dir / "my-agent"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)

    paths = sb.resolve_home_binary_ro_paths(
        ["env", "A=1", "my-agent", "--flag"],
        env={"PATH": str(bin_dir)},
        home_dir=home,
    )

    assert bin_dir.resolve() in paths


def test_home_binary_skips_executable_directly_in_home(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    executable = home / "agent"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)

    assert (
        sb.resolve_home_binary_ro_paths(
            [str(executable)], env={"PATH": ""}, home_dir=home
        )
        == []
    )


def test_home_binary_skips_executable_outside_home(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    outside = tmp_path / "opt" / "agent"
    outside.parent.mkdir()
    outside.write_text("#!/bin/sh\n", encoding="utf-8")
    outside.chmod(0o755)

    assert (
        sb.resolve_home_binary_ro_paths([str(outside)], env={"PATH": ""}, home_dir=home)
        == []
    )


def test_home_binary_empty_command_returns_no_paths(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    assert sb.resolve_home_binary_ro_paths([], env={}, home_dir=home) == []


@pytest.mark.parametrize(
    ("agent_name", "relative_paths"),
    [
        ("kiro", [".kiro", ".local/share/kiro-cli", ".aws/sso/cache"]),
        (
            "opencode",
            [".local/share/opencode", ".config/opencode", ".cache/opencode"],
        ),
        ("agy", [".gemini"]),
    ],
)
def test_agent_rw_defaults(
    tmp_path: Path, agent_name: str, relative_paths: list[str]
) -> None:
    home = tmp_path / "home"
    expected = _make_tree(home, *relative_paths)

    paths = sb.resolve_agent_rw_paths(
        agent_name, command=[agent_name], env={}, home_dir=home
    )

    assert paths == [path.resolve() for path in expected]


def test_agent_rw_only_existing_paths_are_returned(tmp_path: Path) -> None:
    home = tmp_path / "home"
    kiro = home / ".kiro"
    kiro.mkdir(parents=True)

    paths = sb.resolve_agent_rw_paths("kiro", command=[], env={}, home_dir=home)

    assert paths == [kiro.resolve()]


def test_agent_rw_unknown_or_none_returns_empty(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _make_tree(home, ".kiro", ".copilot")
    assert sb.resolve_agent_rw_paths("unknown", command=[], env={}, home_dir=home) == []
    assert sb.resolve_agent_rw_paths(None, command=[], env={}, home_dir=home) == []


def test_agent_rw_copilot_default(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (copilot := home / ".copilot").mkdir(parents=True)

    assert sb.resolve_agent_rw_paths(
        "copilot", command=["copilot"], env={}, home_dir=home
    ) == [copilot.resolve()]


def test_agent_rw_copilot_env_var(tmp_path: Path) -> None:
    home = tmp_path / "home"
    custom = tmp_path / "custom-copilot"
    custom.mkdir()

    assert sb.resolve_agent_rw_paths(
        "copilot",
        command=["copilot"],
        env={"COPILOT_HOME": str(custom)},
        home_dir=home,
    ) == [custom.resolve()]


def test_agent_rw_copilot_inline_env_beats_env_var(tmp_path: Path) -> None:
    home = tmp_path / "home"
    inline = tmp_path / "inline-copilot"
    inline.mkdir()
    outer = tmp_path / "outer-copilot"
    outer.mkdir()

    assert sb.resolve_agent_rw_paths(
        "copilot",
        command=["env", f"COPILOT_HOME={inline}", "copilot"],
        env={"COPILOT_HOME": str(outer)},
        home_dir=home,
    ) == [inline.resolve()]


def test_agent_rw_copilot_config_dir_beats_inline_env(tmp_path: Path) -> None:
    home = tmp_path / "home"
    config_dir = tmp_path / "config-dir"
    config_dir.mkdir()
    inline = tmp_path / "inline-copilot"
    inline.mkdir()

    assert sb.resolve_agent_rw_paths(
        "copilot",
        command=[
            "env",
            f"COPILOT_HOME={inline}",
            "copilot",
            "--config-dir",
            str(config_dir),
        ],
        env={},
        home_dir=home,
    ) == [config_dir.resolve()]


def test_agent_rw_copilot_config_dir_equals_form(tmp_path: Path) -> None:
    home = tmp_path / "home"
    config_dir = tmp_path / "config-dir"
    config_dir.mkdir()

    assert sb.resolve_agent_rw_paths(
        "copilot",
        command=["copilot", f"--config-dir={config_dir}"],
        env={},
        home_dir=home,
    ) == [config_dir.resolve()]


@pytest.mark.parametrize(
    "unsafe_path",
    ["/", "/etc", "/usr/bin", "/var", "/tmp"],
    ids=["root", "etc", "usr", "var", "tmp"],
)
def test_agent_rw_unsafe_system_roots_raise(tmp_path: Path, unsafe_path: str) -> None:
    home = tmp_path / "home"
    home.mkdir()
    with pytest.raises(ValueError):
        sb.resolve_agent_rw_paths(
            "copilot",
            command=["copilot", "--config-dir", unsafe_path],
            env={},
            home_dir=home,
        )


def test_agent_rw_unsafe_home_and_ancestor_raise(tmp_path: Path) -> None:
    home = tmp_path / "parent" / "home"
    home.mkdir(parents=True)
    with pytest.raises(ValueError):
        sb.resolve_agent_rw_paths(
            "copilot",
            command=["copilot", "--config-dir", str(home)],
            env={},
            home_dir=home,
        )
    with pytest.raises(ValueError):
        sb.resolve_agent_rw_paths(
            "copilot",
            command=["copilot", "--config-dir", str(home.parent)],
            env={},
            home_dir=home,
        )


def test_additional_directories_are_planned_as_ro(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    extra = tmp_path / "shared-docs"
    extra.mkdir()
    missing = tmp_path / "missing"
    context = sb.SandboxContext(
        workspace=tmp_path,
        additional_directories=[extra, missing],
        home_dir=home,
        env={},
    )

    ro_mounts, rw_mounts = sb.plan_mounts([], sb.SandboxConfig(), context)

    assert extra.resolve() in ro_mounts
    assert missing not in ro_mounts
    assert rw_mounts == []


def test_plan_mounts_skips_default_agent_paths_when_disabled(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    kiro = home / ".kiro"
    kiro.mkdir(parents=True)
    context = sb.SandboxContext(
        workspace=tmp_path, agent_name="kiro", home_dir=home, env={}
    )

    _, rw_mounts = sb.plan_mounts(
        ["kiro"], sb.SandboxConfig(use_default_agent_paths=False), context
    )

    assert kiro.resolve() not in rw_mounts


def test_plan_mounts_includes_explicit_ro_and_rw_paths(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ro_dir = tmp_path / "ro-data"
    rw_dir = tmp_path / "rw-data"
    ro_dir.mkdir()
    rw_dir.mkdir()
    config = sb.SandboxConfig(
        extra_ro_paths=[str(ro_dir)],
        extra_rw_paths=[str(rw_dir)],
    )
    context = sb.SandboxContext(workspace=tmp_path, home_dir=home, env={})

    ro_mounts, rw_mounts = sb.plan_mounts([], config, context)

    assert ro_dir.resolve() in ro_mounts
    assert rw_dir.resolve() in rw_mounts


def test_wrap_command_none_passes_through() -> None:
    command = ["agent", "--flag"]
    result = sb.wrap_command(
        command,
        sb.SandboxConfig(backend="none"),
        sb.SandboxContext(workspace=Path("/workspace")),
    )

    assert result == sb.WrappedCommand(command=["agent", "--flag"])


@pytest.mark.parametrize("backend", ["none", "bwrap", "podman"])
def test_wrap_command_rejects_empty_command(backend: str) -> None:
    payload: dict[str, object] = {"backend": backend}
    if backend == "podman":
        payload["image"] = "image"
    config = sb.SandboxConfig.model_validate(payload)
    with pytest.raises(ValueError):
        sb.wrap_command([], config, sb.SandboxContext(workspace=Path("/workspace")))


@pytest.mark.parametrize("image", [None, "", "   \t\n"])
def test_wrap_command_podman_rejects_mutated_invalid_image_without_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    image: str | None,
) -> None:
    temp_dir = _isolate_tempdir(tmp_path, monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = sb.SandboxConfig(backend="podman", image="localhost/agent:latest")
    config.image = image
    context = sb.SandboxContext(workspace=workspace, home_dir=home, env={"PATH": ""})

    with pytest.raises(ValueError, match=r"sandbox\.image"):
        sb.wrap_command(["agent"], config, context)

    assert list(temp_dir.iterdir()) == []


@pytest.mark.parametrize("image", [None, "   "])
def test_wrap_command_podman_rejects_model_constructed_invalid_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    image: str | None,
) -> None:
    temp_dir = _isolate_tempdir(tmp_path, monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = sb.SandboxConfig.model_construct(backend="podman", image=image)
    context = sb.SandboxContext(workspace=workspace, home_dir=home, env={"PATH": ""})

    with pytest.raises(ValueError, match=r"sandbox\.image"):
        sb.wrap_command(["agent"], config, context)

    assert list(temp_dir.iterdir()) == []


@pytest.mark.parametrize("network", ["host", "none"])
def test_wrap_command_podman_emits_base_flags_and_volume_mirrors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    network: sb.SandboxNetwork,
) -> None:
    _isolate_tempdir(tmp_path, monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    rw_dir = tmp_path / "rw"
    rw_dir.mkdir()
    tls_present = tmp_path / "tls-present"
    tls_present.mkdir()
    tls_missing = tmp_path / "tls-missing"
    monkeypatch.setattr(sb, "PODMAN_TLS_CERT_DIRS", (tls_present, tls_missing))
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")
    config = sb.SandboxConfig(
        backend="podman",
        image="  localhost/agent:latest  ",
        network=network,
        extra_ro_paths=[str(ro_dir)],
        extra_rw_paths=[str(rw_dir)],
        mask_env_file=False,
    )
    context = sb.SandboxContext(workspace=workspace, home_dir=home, env={"PATH": ""})

    result = sb.wrap_command(["agent", "--acp"], config, context)

    argv = result.command
    ws = str(workspace.resolve())
    env_path = Path(argv[argv.index("--env-file") + 1])
    assert argv[:10] == [
        "podman",
        "run",
        "--rm",
        "-i",
        "--userns=keep-id",
        f"--network={network}",
        "--tmpfs",
        "/tmp",
        "--env-file",
        str(env_path),
    ]
    assert argv[-5:] == [
        "-w",
        ws,
        "localhost/agent:latest",
        "agent",
        "--acp",
    ]
    values = _mount_values(argv, "-v")
    assert f"{tls_present}:{tls_present}:ro" in values
    assert not any(str(tls_missing) in value for value in values)
    assert f"{ro_dir.resolve()}:{ro_dir.resolve()}:ro" in values
    assert f"{rw_dir.resolve()}:{rw_dir.resolve()}:rw" in values
    assert f"{ws}:{ws}:rw" in values
    assert result.cleanup_paths == (env_path,)
    assert env_path.exists()


def test_wrap_command_podman_read_only_workspace_and_linked_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tempdir(tmp_path, monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    main = tmp_path / "main"
    git_dir = main / ".git"
    worktree_git = git_dir / "worktrees" / "issue"
    worktree_git.mkdir(parents=True)
    (worktree_git / "commondir").write_text("../..\n", encoding="utf-8")
    workspace = tmp_path / "worktree"
    workspace.mkdir()
    (workspace / ".git").write_text(f"gitdir: {worktree_git}\n", encoding="utf-8")
    monkeypatch.setattr(sb, "PODMAN_TLS_CERT_DIRS", ())
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")
    context = sb.SandboxContext(
        workspace=workspace,
        read_only_workspace=True,
        home_dir=home,
        env={"PATH": ""},
    )

    result = sb.wrap_command(
        ["agent"],
        sb.SandboxConfig(backend="podman", image="img", mask_env_file=False),
        context,
    )

    argv = result.command
    ws = str(workspace.resolve())
    common = str(git_dir.resolve())
    values = _mount_values(argv, "-v")
    assert f"{ws}:{ws}:ro" in values
    assert f"{common}:{common}:ro" in values
    assert values.index(f"{ws}:{ws}:ro") < values.index(f"{common}:{common}:ro")
    assert not any(value.endswith(":rw") for value in values)
    assert f"{main.resolve()}" not in argv


def test_wrap_command_podman_tmpfs_mounts_unmounted_home_parents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tempdir(tmp_path, monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    agent_data = home / ".local" / "share" / "opencode"
    agent_data.mkdir(parents=True)
    monkeypatch.setattr(sb, "PODMAN_TLS_CERT_DIRS", ())
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")
    config = sb.SandboxConfig(
        backend="podman",
        image="img",
        extra_rw_paths=[str(agent_data)],
        mask_env_file=False,
    )
    context = sb.SandboxContext(workspace=workspace, home_dir=home, env={"PATH": ""})

    argv = sb.wrap_command(["agent"], config, context).command

    home_resolved = home.resolve()
    tmpfs_values = [
        value.removesuffix(":U")
        for value in _mount_values(argv, "--tmpfs")
        if value.endswith(":U")
    ]
    assert tmpfs_values == [
        str(home_resolved),
        str(home_resolved / ".local"),
        str(home_resolved / ".local" / "share"),
    ]
    tmpfs_positions = [index for index, token in enumerate(argv) if token == "--tmpfs"]
    assert max(tmpfs_positions) < argv.index("-v")


def test_wrap_command_podman_tmpfs_skips_ancestors_covered_by_bind_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tempdir(tmp_path, monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    workspace = home / "project"
    workspace.mkdir()
    nested = workspace / "sub"
    nested.mkdir()
    nested_env = nested / ".env"
    nested_env.write_text("SECRET=1\n", encoding="utf-8")
    monkeypatch.setattr(sb, "PODMAN_TLS_CERT_DIRS", ())
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")
    config = sb.SandboxConfig(
        backend="podman",
        image="img",
        mask_env_file=False,
        masked_paths=["sub/.env"],
    )
    context = sb.SandboxContext(workspace=workspace, home_dir=home, env={"PATH": ""})

    argv = sb.wrap_command(["agent"], config, context).command

    home_resolved = home.resolve()
    tmpfs_values = [
        value.removesuffix(":U")
        for value in _mount_values(argv, "--tmpfs")
        if value.endswith(":U")
    ]
    assert tmpfs_values == [str(home_resolved)]
    assert f"{workspace.resolve()}:{workspace.resolve()}:rw" in _mount_values(
        argv, "-v"
    )
    assert f"/dev/null:{nested_env}:ro" in _mount_values(argv, "-v")


def test_wrap_command_podman_masks_env_file_and_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tempdir(tmp_path, monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env_file = workspace / ".env"
    env_file.write_text("SECRET=1\n", encoding="utf-8")
    masked_relative = workspace / "secret.txt"
    masked_relative.write_text("secret", encoding="utf-8")
    masked_abs = tmp_path / "private.key"
    masked_abs.write_text("key", encoding="utf-8")
    masked_dir = workspace / "secrets-dir"
    masked_dir.mkdir()
    monkeypatch.setattr(sb, "PODMAN_TLS_CERT_DIRS", ())
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")
    config = sb.SandboxConfig(
        backend="podman",
        image="img",
        masked_paths=[
            "secret.txt",
            str(masked_abs),
            "missing.txt",
            "secrets-dir",
        ],
    )
    context = sb.SandboxContext(workspace=workspace, home_dir=home, env={"PATH": ""})

    argv = sb.wrap_command(["agent"], config, context).command

    ws = str(workspace.resolve())
    values = _mount_values(argv, "-v")
    assert f"{ws}:{ws}:rw" in values
    expected_masks = [
        f"/dev/null:{env_file}:ro",
        f"/dev/null:{masked_relative}:ro",
        f"/dev/null:{masked_abs}:ro",
    ]
    for expected in expected_masks:
        assert expected in values
    assert not any("missing.txt" in value for value in values)
    assert not any("secrets-dir" in value for value in values)
    assert values.index(f"{ws}:{ws}:rw") < values.index(expected_masks[0])
    assert values.index(expected_masks[0]) < values.index(expected_masks[1])
    assert values.index(expected_masks[1]) < values.index(expected_masks[2])


def test_wrap_command_podman_env_file_mode_and_filtering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tempdir(tmp_path, monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(sb, "PODMAN_TLS_CERT_DIRS", ())
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")
    config = sb.SandboxConfig(backend="podman", image="img", mask_env_file=False)
    context = sb.SandboxContext(
        workspace=workspace,
        home_dir=home,
        env={
            "ZED": "last",
            "ALPHA": "first",
            "PATH": "",
            "BAD_NEWLINE": "one\ntwo",
            "BAD_CR": "one\rtwo",
            "BAD\nKEY": "x",
            "BAD\rKEY": "y",
            "": "empty",
            "NUL\x00KEY": "x",
        },
    )

    result = sb.wrap_command(["agent"], config, context)

    env_path = result.cleanup_paths[0]
    assert result.command[result.command.index("--env-file") + 1] == str(env_path)
    assert env_path.stat().st_mode & 0o777 == 0o600
    assert env_path.read_text(encoding="utf-8") == ("ALPHA=first\nPATH=\nZED=last\n")


def test_wrap_command_podman_env_file_defaults_to_process_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_tempdir(tmp_path, monkeypatch)
    monkeypatch.setattr(os, "environ", {"PODMAN_ONLY_VAR": "from-os"})
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(sb, "PODMAN_TLS_CERT_DIRS", ())
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")
    config = sb.SandboxConfig(backend="podman", image="img", mask_env_file=False)
    context = sb.SandboxContext(workspace=workspace, home_dir=home, env=None)

    result = sb.wrap_command(["definitely-missing-agent-cmd"], config, context)

    env_path = result.cleanup_paths[0]
    assert env_path.read_text(encoding="utf-8") == "PODMAN_ONLY_VAR=from-os\n"


def test_wrap_command_podman_cleans_env_file_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_dir = _isolate_tempdir(tmp_path, monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(sb, "PODMAN_TLS_CERT_DIRS", ())
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")

    def _boom(*_args: object, **_kwargs: object) -> Path | None:
        raise RuntimeError("boom")

    monkeypatch.setattr(sb, "detect_linked_git_common_dir", _boom)
    config = sb.SandboxConfig(backend="podman", image="img", mask_env_file=False)
    context = sb.SandboxContext(workspace=workspace, home_dir=home, env={"PATH": ""})

    with pytest.raises(RuntimeError, match="boom"):
        sb.wrap_command(["agent"], config, context)

    assert list(temp_dir.iterdir()) == []


def test_wrap_command_bwrap_emits_exact_flag_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env_file = workspace / ".env"
    env_file.write_text("SECRET=1\n", encoding="utf-8")
    masked_relative = workspace / "secret.txt"
    masked_relative.write_text("secret", encoding="utf-8")
    masked_abs = tmp_path / "private.key"
    masked_abs.write_text("key", encoding="utf-8")
    masked_dir = workspace / "secrets-dir"
    masked_dir.mkdir()
    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    rw_dir = tmp_path / "rw"
    rw_dir.mkdir()
    covered = tmp_path / "sys-covered"
    covered.mkdir()
    sys_dir = tmp_path / "sys"
    sys_dir.mkdir()
    monkeypatch.setattr(sb, "STANDARD_SYSTEM_RO_DIRS", (sys_dir, covered))
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")
    config = sb.SandboxConfig(
        backend="bwrap",
        network="none",
        extra_ro_paths=[str(ro_dir), str(covered)],
        extra_rw_paths=[str(rw_dir)],
        masked_paths=[
            "secret.txt",
            str(masked_abs),
            "missing.txt",
            "secrets-dir",
        ],
    )
    context = sb.SandboxContext(workspace=workspace, home_dir=home, env={})

    result = sb.wrap_command(["agent", "--acp"], config, context)

    ws = workspace.resolve()
    expected = [
        "bwrap",
        "--die-with-parent",
        "--unshare-pid",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--unshare-net",
        "--ro-bind",
        str(sys_dir),
        str(sys_dir),
        "--ro-bind",
        str(covered),
        str(covered),
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        str(home.resolve()),
        "--ro-bind",
        str(ro_dir.resolve()),
        str(ro_dir.resolve()),
        "--bind",
        str(rw_dir.resolve()),
        str(rw_dir.resolve()),
        "--bind",
        str(ws),
        str(ws),
        "--ro-bind",
        "/dev/null",
        str(env_file),
        "--ro-bind",
        "/dev/null",
        str(masked_relative),
        "--ro-bind",
        "/dev/null",
        str(masked_abs),
        "--chdir",
        str(ws),
        "--",
        "agent",
        "--acp",
    ]
    assert result.command == expected
    assert result.extra_env == {}
    assert result.cleanup_paths == ()


def test_wrap_command_bwrap_network_host_omits_unshare_net(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sys_dir = tmp_path / "sys"
    sys_dir.mkdir()
    monkeypatch.setattr(sb, "STANDARD_SYSTEM_RO_DIRS", (sys_dir,))
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")
    context = sb.SandboxContext(workspace=workspace, home_dir=home, env={})

    result = sb.wrap_command(
        ["agent"], sb.SandboxConfig(backend="bwrap", network="host"), context
    )

    assert "--unshare-net" not in result.command


def test_wrap_command_bwrap_read_only_workspace_and_linked_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    main = tmp_path / "main"
    git_dir = main / ".git"
    worktree_git = git_dir / "worktrees" / "issue"
    worktree_git.mkdir(parents=True)
    (worktree_git / "commondir").write_text("../..\n", encoding="utf-8")
    workspace = tmp_path / "worktree"
    workspace.mkdir()
    (workspace / ".git").write_text(f"gitdir: {worktree_git}\n", encoding="utf-8")
    sys_dir = tmp_path / "sys"
    sys_dir.mkdir()
    monkeypatch.setattr(sb, "STANDARD_SYSTEM_RO_DIRS", (sys_dir,))
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")
    context = sb.SandboxContext(
        workspace=workspace, read_only_workspace=True, home_dir=home, env={}
    )

    result = sb.wrap_command(
        ["agent"],
        sb.SandboxConfig(backend="bwrap", mask_env_file=False),
        context,
    )

    argv = result.command
    ws = str(workspace.resolve())
    common = str(git_dir.resolve())
    ws_mount = argv.index(ws)
    assert argv[ws_mount - 1] == "--ro-bind"
    common_mount = argv.index(common)
    assert argv[common_mount - 1] == "--ro-bind"
    assert common_mount > ws_mount
    assert str(main.resolve()) not in argv
    assert "--bind" not in argv


def test_wrap_command_bwrap_mounts_dns_ca_home_binary_and_additional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    local_bin = home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    tool_dir = home / "tools"
    tool_dir.mkdir()
    executable = tool_dir / "agent"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    additional = tmp_path / "additional"
    additional.mkdir()
    cert = tmp_path / "ca.pem"
    cert.write_text("cert", encoding="utf-8")
    dns_target = tmp_path / "dns" / "resolv.conf"
    dns_target.parent.mkdir()
    dns_target.write_text("nameserver 1.1.1.1\n", encoding="utf-8")
    resolv = tmp_path / "etc-resolv.conf"
    resolv.symlink_to(dns_target)
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", resolv)
    sys_dir = tmp_path / "sys"
    sys_dir.mkdir()
    monkeypatch.setattr(sb, "STANDARD_SYSTEM_RO_DIRS", (sys_dir,))
    config = sb.SandboxConfig(backend="bwrap")
    context = sb.SandboxContext(
        workspace=workspace,
        additional_directories=[additional],
        home_dir=home,
        env={"SSL_CERT_FILE": str(cert), "PATH": ""},
    )

    argv = sb.wrap_command([str(executable)], config, context).command

    for path in (
        dns_target.resolve(),
        cert.resolve(),
        local_bin.resolve(),
        tool_dir.resolve(),
        additional.resolve(),
    ):
        flag_index = argv.index(str(path))
        assert argv[flag_index - 1] == "--ro-bind"
        assert argv[flag_index + 1] == str(path)


def test_wrap_command_bwrap_omits_python_and_uv_specific_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sys_dir = tmp_path / "sys"
    sys_dir.mkdir()
    monkeypatch.setattr(sb, "STANDARD_SYSTEM_RO_DIRS", (sys_dir,))
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")
    uv_dir = home / ".local" / "share" / "uv"
    uv_dir.mkdir(parents=True)
    context = sb.SandboxContext(workspace=workspace, home_dir=home, env={})

    result = sb.wrap_command(["agent"], sb.SandboxConfig(backend="bwrap"), context)

    assert "UV_OFFLINE" not in result.extra_env
    assert str(uv_dir) not in result.command
    assert "UV_OFFLINE=1" not in result.command


def test_wrap_command_bwrap_read_write_workspace_and_masked_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sys_dir = tmp_path / "sys"
    sys_dir.mkdir()
    monkeypatch.setattr(sb, "STANDARD_SYSTEM_RO_DIRS", (sys_dir,))
    monkeypatch.setattr(sb, "RESOLV_CONF_PATH", tmp_path / "no-resolv")
    context = sb.SandboxContext(workspace=workspace, home_dir=home, env={})

    result = sb.wrap_command(
        ["agent"], sb.SandboxConfig(backend="bwrap", mask_env_file=True), context
    )

    ws = str(workspace.resolve())
    index = result.command.index(ws)
    assert result.command[index - 1] == "--bind"


def test_probe_sandbox_none_ok() -> None:
    result = sb.probe_sandbox(sb.SandboxConfig(backend="none"))
    assert result.backend == "none"
    assert result.ok is True
    assert result.remediation is None
    assert result.detail


def test_probe_sandbox_podman_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, "true\n", "")

    monkeypatch.setattr(shutil, "which", lambda name: f"/resolved/{name}")
    monkeypatch.setattr(subprocess, "run", fake_run)

    result = sb.probe_sandbox(
        sb.SandboxConfig(backend="podman", image="  localhost/agent:latest  "),
        timeout=1.5,
    )

    assert result.backend == "podman"
    assert result.ok is True
    assert result.remediation is None
    assert "podman operational" in result.detail
    assert captured["cmd"] == [
        "/resolved/podman",
        "image",
        "exists",
        "localhost/agent:latest",
    ]
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    assert kwargs["check"] is False
    assert kwargs["timeout"] == 1.5


def test_probe_sandbox_podman_missing_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queried: list[str] = []

    def fake_which(name: str) -> str | None:
        queried.append(name)
        return None

    monkeypatch.setattr(shutil, "which", fake_which)
    result = sb.probe_sandbox(
        sb.SandboxConfig(
            backend="podman",
            image="localhost/agent:latest",
            podman_binary="podman-custom",
        )
    )

    assert queried == ["podman-custom"]
    assert result.backend == "podman"
    assert result.ok is False
    assert "podman-custom" in result.detail
    assert result.remediation
    assert "podman_binary" in result.remediation


def test_probe_sandbox_podman_invalid_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def fake_which(_name: str) -> str | None:
        nonlocal called
        called = True
        return "/resolved/podman"

    monkeypatch.setattr(shutil, "which", fake_which)
    result = sb.probe_sandbox(
        sb.SandboxConfig.model_construct(backend="podman", image="   ")
    )

    assert called is False
    assert result.backend == "podman"
    assert result.ok is False
    assert "sandbox.image" in result.detail
    assert result.remediation


@pytest.mark.parametrize(
    ("stdout", "stderr"),
    [
        ("", "Error: image not known\n"),
        ("", ""),
    ],
    ids=["stderr", "silent"],
)
def test_probe_sandbox_podman_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
    stdout: str,
    stderr: str,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: f"/resolved/{name}")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 125, stdout, stderr),
    )

    result = sb.probe_sandbox(
        sb.SandboxConfig(backend="podman", image="localhost/agent:latest")
    )

    assert result.backend == "podman"
    assert result.ok is False
    assert "125" in result.detail
    if stderr.strip():
        assert "image not known" in result.detail
    else:
        assert "localhost/agent:latest" in result.detail
    assert result.remediation
    assert "podman pull localhost/agent:latest" in result.remediation


def test_probe_sandbox_podman_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: f"/resolved/{name}")

    def fake_run(cmd: list[str], **_kwargs: object) -> object:
        raise subprocess.TimeoutExpired(cmd, 5)

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = sb.probe_sandbox(
        sb.SandboxConfig(backend="podman", image="localhost/agent:latest")
    )

    assert result.backend == "podman"
    assert result.ok is False
    assert "timed out" in result.detail.lower()
    assert result.remediation


def test_probe_sandbox_podman_oserror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: f"/resolved/{name}")

    def fake_run(cmd: list[str], **_kwargs: object) -> object:
        raise OSError("permission denied")

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = sb.probe_sandbox(
        sb.SandboxConfig(backend="podman", image="localhost/agent:latest")
    )

    assert result.backend == "podman"
    assert result.ok is False
    assert "permission denied" in result.detail
    assert result.remediation


def test_probe_sandbox_bwrap_missing_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    result = sb.probe_sandbox(sb.SandboxConfig(backend="bwrap"))
    assert result.backend == "bwrap"
    assert result.ok is False
    assert "not found" in result.detail.lower()
    assert result.remediation


def test_probe_sandbox_bwrap_smoke_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(shutil, "which", lambda name: f"/resolved/{name}")
    monkeypatch.setattr(subprocess, "run", fake_run)

    result = sb.probe_sandbox(sb.SandboxConfig(backend="bwrap"), timeout=1.5)

    assert result.backend == "bwrap"
    assert result.ok is True
    assert result.remediation is None
    assert captured["cmd"] == [
        "/resolved/bwrap",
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
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    assert kwargs["check"] is False
    assert kwargs["timeout"] == 1.5


def test_probe_sandbox_bwrap_smoke_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: f"/resolved/{name}")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd, 1, "", "bwrap: Operation not permitted\n"
        ),
    )

    result = sb.probe_sandbox(sb.SandboxConfig(backend="bwrap"))

    assert result.ok is False
    assert "Operation not permitted" in result.detail
    assert result.remediation
    assert "namespace" in result.remediation.lower()
    assert "apparmor" in result.remediation.lower()


def test_probe_sandbox_bwrap_smoke_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: f"/resolved/{name}")

    def fake_run(cmd: list[str], **_kwargs: object) -> object:
        raise subprocess.TimeoutExpired(cmd, 5)

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = sb.probe_sandbox(sb.SandboxConfig(backend="bwrap"))

    assert result.ok is False
    assert "timed out" in result.detail.lower()
    assert result.remediation


def test_probe_sandbox_bwrap_smoke_oserror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: f"/resolved/{name}")

    def fake_run(cmd: list[str], **_kwargs: object) -> object:
        raise OSError("exec format error")

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = sb.probe_sandbox(sb.SandboxConfig(backend="bwrap"))

    assert result.ok is False
    assert "exec format error" in result.detail
    assert result.remediation


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
def test_probe_sandbox_bwrap_live_host() -> None:
    result = sb.probe_sandbox(sb.SandboxConfig(backend="bwrap"))
    assert isinstance(result, sb.SandboxProbeResult)
    if not result.ok:
        pytest.skip(f"bwrap unavailable in this environment: {result.detail}")


def test_runtime_models_are_frozen() -> None:
    context = sb.SandboxContext(workspace=Path("/workspace"))
    wrapped = sb.WrappedCommand(command=["agent"])
    probe = sb.SandboxProbeResult(backend="none", ok=True, detail="ok")
    for instance in (context, wrapped, probe):
        with pytest.raises((AttributeError, TypeError)):
            instance.__setattr__("unexpected", SimpleNamespace())
