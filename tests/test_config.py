from __future__ import annotations

from pathlib import Path

from acp import schema as acp_schema
from pydantic import ValidationError
import pytest
from typer.testing import CliRunner

from acpterm.cli import _pick_agent, _resolve_agent, app
from acpterm.config import (
    AgentDefinition,
    Config,
    resolve_agent_sandbox,
    resolve_agent_spawn,
    resolve_sandbox_config,
)
from acpterm.sandbox import SandboxConfig, SandboxOverride


def test_default_agent_field_defaults_to_none() -> None:
    assert Config().default_agent is None


def test_default_permissions_defaults_to_none() -> None:
    assert Config().default_permissions is None


@pytest.mark.parametrize(
    "mode", ["approve-all", "approve-reads", "deny-all"], ids=lambda m: m
)
def test_default_permissions_accepts_valid_modes(mode: str) -> None:
    config = Config.model_validate_json(f'{{"default_permissions": "{mode}"}}')
    assert config.default_permissions == mode


@pytest.mark.parametrize(
    "invalid",
    ["", "approve", "read-only", "APPROVE-ALL", 1],
    ids=["empty", "unknown", "read-only", "uppercase", "int"],
)
def test_default_permissions_rejects_invalid_values(invalid: object) -> None:
    import json

    payload = json.dumps({"default_permissions": invalid})
    with pytest.raises(ValidationError):
        Config.model_validate_json(payload)


def test_default_permissions_accepts_explicit_null() -> None:
    config = Config.model_validate_json('{"default_permissions": null}')
    assert config.default_permissions is None


def test_default_permissions_load_falls_back_on_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text('{"default_permissions": "read-only"}', encoding="utf-8")
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)

    config = Config.load()

    assert config.default_permissions is None
    assert config._load_failed is True


def test_non_interactive_permissions_defaults_to_deny() -> None:
    assert Config().non_interactive_permissions == "deny"
    assert Config.model_validate_json("{}").non_interactive_permissions == "deny"


@pytest.mark.parametrize("policy", ["deny", "fail"])
def test_non_interactive_permissions_accepts_valid_values(policy: str) -> None:
    config = Config.model_validate_json(
        f'{{"non_interactive_permissions": "{policy}"}}'
    )
    assert config.non_interactive_permissions == policy


@pytest.mark.parametrize(
    "invalid",
    ["", "allow", "prompt", "DENY", 1, True, None],
    ids=["empty", "allow", "prompt", "uppercase", "int", "bool", "null"],
)
def test_non_interactive_permissions_rejects_invalid_values(invalid: object) -> None:
    import json

    payload = json.dumps({"non_interactive_permissions": invalid})
    with pytest.raises(ValidationError):
        Config.model_validate_json(payload)


def test_non_interactive_permissions_load_falls_back_on_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text('{"non_interactive_permissions": "allow"}', encoding="utf-8")
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)

    config = Config.load()

    assert config.non_interactive_permissions == "deny"
    assert config._load_failed is True
    assert "Warning" in capsys.readouterr().err


def test_default_agent_parsed_from_json() -> None:
    config = Config.model_validate_json('{"default_agent": "kiro"}')
    assert config.default_agent == "kiro"


def test_mcp_servers_defaults_to_empty_list() -> None:
    assert Config().mcp_servers == []
    assert Config.model_validate_json("{}").mcp_servers == []


def test_mcp_servers_parses_stdio_entry_from_json() -> None:
    config = Config.model_validate_json(
        '{"mcp_servers": [{"type": "stdio", "name": "x", "command": "/bin/x", '
        '"args": [], "env": [{"name": "DEBUG", "value": "1"}]}]}'
    )

    assert len(config.mcp_servers) == 1
    server = config.mcp_servers[0]
    assert isinstance(server, acp_schema.McpServerStdio)
    assert server.name == "x"
    assert server.command == "/bin/x"
    assert server.env == [acp_schema.EnvVariable(name="DEBUG", value="1")]


def test_mcp_servers_round_trips_http_headers_literally() -> None:
    config = Config.model_validate_json(
        '{"mcp_servers": [{"type": "http", "name": "remote", '
        '"url": "https://example.com/mcp", '
        '"headers": [{"name": "Authorization", "value": "Bearer literal"}]}]}'
    )

    assert isinstance(config.mcp_servers[0], acp_schema.HttpMcpServer)
    reloaded = Config.model_validate_json(config.model_dump_json())
    assert reloaded.mcp_servers == config.mcp_servers
    server = reloaded.mcp_servers[0]
    assert isinstance(server, acp_schema.HttpMcpServer)
    assert server.headers == [
        acp_schema.HttpHeader(name="Authorization", value="Bearer literal")
    ]


def test_mcp_servers_skips_unknown_type_entries() -> None:
    config = Config.model_validate_json(
        '{"mcp_servers": ['
        '{"type": "unknown", "name": "skip", "command": "/bin/skip", '
        '"args": [], "env": []}, '
        '{"type": "stdio", "name": "keep", "command": "/bin/keep", '
        '"args": [], "env": []}'
        "]}"
    )

    assert [server.name for server in config.mcp_servers] == ["keep"]
    assert isinstance(config.mcp_servers[0], acp_schema.McpServerStdio)


@pytest.mark.parametrize("value", [None, "stdio", 1, {"name": "x"}])
def test_mcp_servers_rejects_non_list_values(value: object) -> None:
    import json

    with pytest.raises(ValidationError):
        Config.model_validate_json(json.dumps({"mcp_servers": value}))


def test_format_defaults_to_text() -> None:
    assert Config().format == "text"
    assert Config.model_validate_json("{}").format == "text"


def test_suppress_reads_defaults_to_false() -> None:
    assert Config().suppress_reads is False
    assert Config.model_validate_json("{}").suppress_reads is False


def test_suppress_reads_parses_from_json() -> None:
    import json

    config = Config.model_validate_json(json.dumps({"suppress_reads": True}))
    assert config.suppress_reads is True


@pytest.mark.parametrize("fmt", ["text", "quiet", "json"])
def test_format_accepts_valid_values(fmt: str) -> None:
    config = Config.model_validate_json(f'{{"format": "{fmt}"}}')
    assert config.format == fmt


@pytest.mark.parametrize(
    "invalid",
    ["", "yaml", "QUIET", 1, True, None],
    ids=["empty", "unknown", "uppercase", "int", "bool", "null"],
)
def test_format_rejects_invalid_values(invalid: object) -> None:
    import json

    payload = json.dumps({"format": invalid})
    with pytest.raises(ValidationError):
        Config.model_validate_json(payload)


def test_format_load_falls_back_on_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text('{"format": "yaml"}', encoding="utf-8")
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)

    config = Config.load()

    assert config.format == "text"
    assert config._load_failed is True
    assert "Warning" in capsys.readouterr().err


def test_pick_agent_prefers_flag() -> None:
    assert _pick_agent("opencode", "kiro") == "opencode"


def test_pick_agent_uses_config_default() -> None:
    assert _pick_agent(None, "kiro") == "kiro"


def test_pick_agent_returns_none_when_unspecified() -> None:
    assert _pick_agent(None, None) is None


def _write_config(path: Path, default_agent: str | None) -> None:
    path.write_text(
        Config(default_agent=default_agent).model_dump_json(), encoding="utf-8"
    )


def test_resolve_agent_prefers_flag_over_config_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(tmp_path / "config.json", "kiro")
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", tmp_path / "config.json")

    assert _resolve_agent("opencode") == "opencode"


def test_resolve_agent_uses_config_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(tmp_path / "config.json", "kiro")
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", tmp_path / "config.json")

    assert _resolve_agent(None) == "kiro"


def test_resolve_agent_returns_none_without_flag_or_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", tmp_path / "missing.json")

    assert _resolve_agent(None) is None


def test_prompt_exits_2_when_no_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", tmp_path / "missing.json")
    runner = CliRunner()

    result = runner.invoke(app, ["prompt", "hello"])

    assert result.exit_code == 2
    assert "no agent specified" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["prompt", "--help"],
        ["models", "list", "--help"],
        ["modes", "list", "--help"],
        ["sessions", "list", "--help"],
    ],
)
def test_subcommand_help_exits_0_without_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", tmp_path / "missing.json")
    runner = CliRunner()

    result = runner.invoke(app, args)

    assert result.exit_code == 0


def test_callback_allows_config_subcommand_without_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", tmp_path / "config.json")
    runner = CliRunner()

    show_result = runner.invoke(app, ["config", "show"])
    init_result = runner.invoke(app, ["config", "init"])

    assert show_result.exit_code == 0
    assert init_result.exit_code == 0


def test_config_init_writes_default_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)
    runner = CliRunner()

    result = runner.invoke(app, ["config", "init"])

    assert result.exit_code == 0
    assert (
        Config.model_validate_json(config_file.read_text()).default_agent == "opencode"
    )


@pytest.mark.parametrize(
    "corrupt_content",
    [
        "{not valid json",
        '{"agents": {"opencode": "opencode"}, "max_prompt_chars": "not-an-int"}',
    ],
)
def test_corrupt_config_refuses_save_and_preserves_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt_content: str
) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text(corrupt_content, encoding="utf-8")
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)

    config = Config.load()

    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        config.save()
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        config.set_default_model("opencode", "gpt-4o")
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        config.set_default_mode("opencode", "code")

    assert config_file.read_text(encoding="utf-8") == corrupt_content
    assert config.default_models == {}
    assert config.default_modes == {}


def test_missing_config_can_save_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)

    config = Config.load()
    config.set_default_model("opencode", "gpt-4o")
    config.set_default_mode("opencode", "code")

    reloaded = Config.load()
    assert reloaded.get_default_model("opencode") == "gpt-4o"
    assert reloaded.get_default_mode("opencode") == "code"


@pytest.mark.parametrize(
    ("subcommand", "helper_attr", "value"),
    [
        ("models", "_set_model_on_agent", "gpt-4o"),
        ("modes", "_set_mode_on_agent", "code"),
    ],
)
def test_cli_set_preserves_corrupt_config_when_no_active_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subcommand: str,
    helper_attr: str,
    value: str,
) -> None:
    corrupt_content = '{"agents": {"opencode": "opencode"}, broken}'
    config_file = tmp_path / "config.json"
    config_file.write_text(corrupt_content, encoding="utf-8")
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)

    async def fake_set(*args: object, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(f"acpterm.cli.{helper_attr}", fake_set)
    runner = CliRunner()

    result = runner.invoke(app, ["-a", "opencode", subcommand, "set", value])

    assert result.exit_code == 1
    assert "Refusing to overwrite" in result.output
    assert "Saved" not in result.output
    assert config_file.read_text(encoding="utf-8") == corrupt_content


@pytest.mark.parametrize(
    ("subcommand", "helper_attr", "value"),
    [
        ("models", "_set_model_on_agent", "gpt-4o"),
        ("modes", "_set_mode_on_agent", "code"),
    ],
)
def test_cli_set_preserves_corrupt_config_when_session_updated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subcommand: str,
    helper_attr: str,
    value: str,
) -> None:
    corrupt_content = '{"agents": {"opencode": "opencode"}, broken}'
    config_file = tmp_path / "config.json"
    config_file.write_text(corrupt_content, encoding="utf-8")
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)

    async def fake_set(*args: object, **kwargs: object) -> bool:
        return True

    monkeypatch.setattr(f"acpterm.cli.{helper_attr}", fake_set)
    runner = CliRunner()

    result = runner.invoke(app, ["-a", "opencode", subcommand, "set", value])

    assert result.exit_code == 0
    assert "Refusing to overwrite" in result.output
    assert "default not saved" in result.output
    assert config_file.read_text(encoding="utf-8") == corrupt_content


@pytest.mark.parametrize(
    "command",
    ["", "   ", "\t\n"],
    ids=["empty", "spaces", "whitespace"],
)
def test_empty_command_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    config_file = tmp_path / "config.json"
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)
    config = Config(agents={"empty-agent": command})

    with pytest.raises(ValueError) as exc_info:
        config.get_agent_command("empty-agent")

    message = str(exc_info.value)
    assert "empty-agent" in message
    assert "config.json" in message


def test_legacy_string_agent_splits_with_shlex_and_inherits_env() -> None:
    config = Config(agents={"legacy": 'legacy-bin --flag "two words"'})
    base = {"PATH": "/bin", "SECRET_TOKEN": "keep", "CUSTOM": "yes"}

    assert config.get_agent_command("legacy") == [
        "legacy-bin",
        "--flag",
        "two words",
    ]
    assert config.get_agent_env("legacy", base_env=base) == base


def test_structured_argv_preserves_exact_argument_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text(
        '{"agents": {"safe": {"argv": ["opencode", "acp", "a b", "\\"q\\"", ""]}}}',
        encoding="utf-8",
    )
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)

    expected = ["opencode", "acp", "a b", '"q"', ""]
    config = Config.load()
    assert isinstance(config.agents["safe"], AgentDefinition)
    assert config.get_agent_command("safe") == expected

    cmd, env = resolve_agent_spawn("safe", base_env={"PATH": "/bin", "EXTRA": "1"})
    assert cmd == expected
    assert env == {"PATH": "/bin", "EXTRA": "1"}


def test_resolve_agent_spawn_fails_closed_on_invalid_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text(
        '{"agents": {"opencode": {"argv": ["opencode"], "env_alow": ["SECRET"]}}}',
        encoding="utf-8",
    )
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)

    with pytest.raises(RuntimeError, match="could not be parsed"):
        resolve_agent_spawn("opencode", base_env={"PATH": "/bin", "SECRET": "x"})
    capsys.readouterr()


def test_unconfigured_agent_inherits_full_base_env() -> None:
    config = Config(agents={})
    base = {"PATH": "/bin", "SECRET": "x"}

    assert config.get_agent_env("unknown", base_env=base) == base


def test_env_allow_none_inherits_full_base_env() -> None:
    config = Config(
        agents={"a": {"argv": ["a"], "env_block": [], "env": {}}},
    )
    base = {"PATH": "/bin", "SECRET": "x", "OTHER": "y"}

    assert config.get_agent_env("a", base_env=base) == base


def test_env_allow_empty_keeps_only_present_essentials() -> None:
    config = Config(agents={"a": {"argv": ["a"], "env_allow": []}})
    base = {
        "PATH": "/bin",
        "HOME": "/fake-home/user",
        "LANG": "en_US.UTF-8",
        "SECRET": "x",
    }

    env = config.get_agent_env("a", base_env=base)

    assert env == {
        "PATH": "/bin",
        "HOME": "/fake-home/user",
        "LANG": "en_US.UTF-8",
    }
    assert "SECRET" not in env


def test_env_allow_preserves_tz_language_and_lc_xdg_prefixes() -> None:
    config = Config(agents={"a": {"argv": ["a"], "env_allow": []}})
    base = {
        "PATH": "/bin",
        "TZ": "UTC",
        "LANGUAGE": "en_US:en",
        "LC_MESSAGES": "C",
        "LC_TIME": "en_GB.UTF-8",
        "XDG_SESSION_TYPE": "wayland",
        "XDG": "not-a-prefix",
        "LC": "not-a-prefix",
        "SECRET": "x",
    }

    env = config.get_agent_env("a", base_env=base)

    assert env == {
        "PATH": "/bin",
        "TZ": "UTC",
        "LANGUAGE": "en_US:en",
        "LC_MESSAGES": "C",
        "LC_TIME": "en_GB.UTF-8",
        "XDG_SESSION_TYPE": "wayland",
    }
    assert "XDG" not in env
    assert "LC" not in env
    assert "SECRET" not in env


def test_env_allow_lists_names_and_does_not_fabricate_missing() -> None:
    config = Config(
        agents={
            "a": {
                "argv": ["a"],
                "env_allow": ["OPENAI_API_KEY", "MISSING"],
            }
        }
    )
    base = {
        "PATH": "/bin",
        "OPENAI_API_KEY": "ok",
        "AWS_SECRET_ACCESS_KEY": "no",
    }

    env = config.get_agent_env("a", base_env=base)

    assert env == {"PATH": "/bin", "OPENAI_API_KEY": "ok"}
    assert "MISSING" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env


def test_env_block_removes_essentials_and_allowed_names() -> None:
    config = Config(
        agents={
            "a": {
                "argv": ["a"],
                "env_allow": ["OPENAI_API_KEY"],
                "env_block": ["PATH", "OPENAI_API_KEY", "ABSENT"],
            }
        }
    )
    base = {
        "PATH": "/bin",
        "HOME": "/fake-home/user",
        "OPENAI_API_KEY": "ok",
    }

    env = config.get_agent_env("a", base_env=base)

    assert env == {"HOME": "/fake-home/user"}


def test_env_precedence_explicit_env_overrides_all_layers() -> None:
    config = Config(
        agents={
            "a": {
                "argv": ["a"],
                "env_allow": ["ALLOWED"],
                "env_block": ["BLOCKED", "ALLOWED", "PATH"],
                "env": {
                    "PATH": "/override",
                    "BLOCKED": "from-env",
                    "ALLOWED": "from-env",
                    "NEW": "value",
                },
            }
        }
    )
    base = {"PATH": "/bin", "ALLOWED": "old", "BLOCKED": "old", "SECRET": "no"}

    env = config.get_agent_env("a", base_env=base)

    assert env == {
        "PATH": "/override",
        "BLOCKED": "from-env",
        "ALLOWED": "from-env",
        "NEW": "value",
    }


@pytest.mark.parametrize(
    "agent",
    [
        {"argv": []},
        {"argv": ["   "]},
        {"argv": ["ok", "bad\x00arg"]},
        {"argv": ["a"], "env_allow": [""]},
        {"argv": ["a"], "env_block": ["A=B"]},
        {"argv": ["a"], "env": {"": "v"}},
        {"argv": ["a"], "env": {"A=B": "v"}},
        {"argv": ["a"], "env": {"A\x00B": "v"}},
        {"argv": ["a"], "env": {"NAME": "bad\x00value"}},
        {"argv": ["a"], "env_alow": ["TYPO"]},
    ],
    ids=[
        "empty_argv",
        "whitespace_argv0",
        "nul_argv",
        "empty_allow_name",
        "equals_block_name",
        "empty_env_name",
        "equals_env_name",
        "nul_env_name",
        "nul_env_value",
        "unknown_field",
    ],
)
def test_agent_definition_rejects_invalid_config(agent: dict[str, object]) -> None:
    import json

    with pytest.raises(ValidationError):
        Config.model_validate_json(json.dumps({"agents": {"a": agent}}))


@pytest.mark.parametrize(
    "agent",
    [
        {"argv": ["a"], "env": {"SECRET_NAME": "super-secret-value\x00"}},
        {"argv": ["a"], "env": {"SECRET_NAME": {"nested": "super-secret-value"}}},
        {"argv": ["a"], "env": {"SECRET_NAME": ["super-secret-value"]}},
    ],
    ids=["nul_value", "dict_value", "list_value"],
)
def test_validation_errors_and_load_warning_do_not_leak_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    agent: dict[str, object],
) -> None:
    import json

    payload = json.dumps({"agents": {"a": agent}})
    with pytest.raises(ValidationError) as exc_info:
        Config.model_validate_json(payload)
    assert "super-secret-value" not in str(exc_info.value)

    config_file = tmp_path / "config.json"
    config_file.write_text(payload, encoding="utf-8")
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)

    config = Config.load()

    assert config._load_failed is True
    captured = capsys.readouterr()
    assert "super-secret-value" not in captured.err
    assert "super-secret-value" not in captured.out


def test_sandbox_defaults_to_none_backend() -> None:
    assert Config().sandbox.backend == "none"
    assert Config.model_validate_json("{}").sandbox.backend == "none"


def test_agent_definition_sandbox_defaults() -> None:
    agent = AgentDefinition(argv=["agent"])

    assert agent.sandbox is None
    assert agent.sandbox_rw_paths == []


def test_config_parses_sandbox_and_agent_overrides() -> None:
    config = Config.model_validate(
        {
            "sandbox": {
                "backend": "bwrap",
                "network": "none",
                "extra_ro_paths": ["/opt/shared"],
            },
            "agents": {
                "kiro": {
                    "argv": ["kiro-cli", "acp"],
                    "sandbox_rw_paths": ["~/.kiro-extra"],
                    "sandbox": {"network": "host"},
                },
                "native": {
                    "argv": ["claude", "--sandbox"],
                    "sandbox": {"backend": "none"},
                },
            },
        }
    )

    assert config.sandbox.backend == "bwrap"
    assert config.sandbox.network == "none"
    kiro = config.agents["kiro"]
    assert isinstance(kiro, AgentDefinition)
    assert kiro.sandbox is not None
    assert kiro.sandbox.network == "host"
    assert kiro.sandbox_rw_paths == ["~/.kiro-extra"]
    native = config.agents["native"]
    assert isinstance(native, AgentDefinition)
    assert native.sandbox is not None
    assert native.sandbox.backend == "none"


@pytest.mark.parametrize(
    "payload",
    [
        {"sandbox": {"backnd": "bwrap"}},
        {"sandbox": {"backend": "docker"}},
        {"sandbox": {"network": "bridge"}},
        {"sandbox": {"bwrap_binary": "  "}},
        {"sandbox": {"podman_binary": "podman\x00"}},
        {"sandbox": {"backend": "podman"}},
        {"sandbox": {"backend": "podman", "image": "   "}},
        {"agents": {"a": {"argv": ["a"], "sandbox": {"backnd": "none"}}}},
        {"agents": {"a": {"argv": ["a"], "sandbox": {"backend": "docker"}}}},
        {"agents": {"a": {"argv": ["a"], "sandbox": {"backend": "podman"}}}},
        {
            "sandbox": {"backend": "bwrap"},
            "agents": {"a": {"argv": ["a"], "sandbox": {"backend": "podman"}}},
        },
        {
            "sandbox": {"backend": "podman", "image": "img"},
            "agents": {
                "a": {
                    "argv": ["a"],
                    "sandbox": {"backend": "podman", "image": None},
                }
            },
        },
    ],
    ids=[
        "top_unknown_key",
        "top_unknown_backend",
        "top_unknown_network",
        "top_blank_bwrap_binary",
        "top_nul_podman_binary",
        "top_podman_missing_image",
        "top_podman_blank_image",
        "agent_unknown_key",
        "agent_unknown_backend",
        "agent_podman_missing_image",
        "agent_podman_missing_image_over_bwrap_top",
        "agent_podman_clears_inherited_image",
    ],
)
def test_config_rejects_invalid_sandbox(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Config.model_validate(payload)


def test_config_allows_agent_sandbox_none_over_top_level_sandbox() -> None:
    config = Config.model_validate(
        {
            "sandbox": {"backend": "podman", "image": "localhost/agent:latest"},
            "agents": {
                "native": {
                    "argv": ["claude", "--sandbox"],
                    "sandbox": {"backend": "none"},
                }
            },
        }
    )

    assert resolve_sandbox_config(config, "native").backend == "none"


def test_config_allows_agent_podman_inheriting_top_level_image() -> None:
    config = Config.model_validate(
        {
            "sandbox": {"backend": "bwrap", "image": "localhost/agent:latest"},
            "agents": {"a": {"argv": ["a"], "sandbox": {"backend": "podman"}}},
        }
    )

    resolved = resolve_sandbox_config(config, "a")
    assert resolved.backend == "podman"
    assert resolved.image == "localhost/agent:latest"


def test_resolve_sandbox_scalar_precedence() -> None:
    config = Config.model_validate(
        {
            "sandbox": {
                "backend": "bwrap",
                "network": "host",
                "mask_env_file": False,
                "bwrap_binary": "/usr/bin/bwrap",
            },
            "agents": {
                "a": {
                    "argv": ["a"],
                    "sandbox": {
                        "network": "none",
                        "mask_env_file": True,
                        "bwrap_binary": "/agent/bwrap",
                    },
                }
            },
        }
    )

    agent = resolve_sandbox_config(config, "a")
    assert agent.backend == "bwrap"
    assert agent.network == "none"
    assert agent.mask_env_file is True
    assert agent.bwrap_binary == "/agent/bwrap"

    partial = resolve_sandbox_config(
        config,
        "a",
        SandboxOverride(network="host", mask_env_file=False),
    )
    assert partial.network == "host"
    assert partial.mask_env_file is False
    assert partial.bwrap_binary == "/agent/bwrap"

    explicit = resolve_sandbox_config(
        config,
        "a",
        SandboxConfig(
            backend="none",
            network="host",
            mask_env_file=True,
            bwrap_binary="/cli/bwrap",
        ),
    )
    assert explicit.backend == "none"
    assert explicit.bwrap_binary == "/cli/bwrap"


def test_resolve_sandbox_override_ignores_none_for_non_nullable_fields() -> None:
    config = Config.model_validate(
        {
            "sandbox": {"backend": "bwrap"},
            "agents": {"a": {"argv": ["a"], "sandbox": {"network": "none"}}},
        }
    )

    resolved = resolve_sandbox_config(
        config,
        "a",
        SandboxOverride(network=None, backend=None),
    )

    assert resolved.backend == "bwrap"
    assert resolved.network == "none"


def test_resolve_sandbox_override_can_clear_inherited_image() -> None:
    config = Config.model_validate(
        {
            "sandbox": {"backend": "bwrap", "image": "old-image"},
            "agents": {"a": {"argv": ["a"], "sandbox": {"image": None}}},
        }
    )

    assert resolve_sandbox_config(config, "a").image is None
    assert (
        resolve_sandbox_config(config, "a", SandboxOverride(image=None)).image is None
    )


def test_resolve_sandbox_merges_and_dedupes_list_fields() -> None:
    config = Config.model_validate(
        {
            "sandbox": {
                "backend": "bwrap",
                "masked_paths": ["top.txt", "shared.txt"],
                "agent_rw_paths": ["top-rw"],
                "extra_ro_paths": ["/opt/top", "/opt/shared"],
                "extra_rw_paths": ["/var/top-rw"],
            },
            "agents": {
                "a": {
                    "argv": ["a"],
                    "sandbox_rw_paths": ["agent-rw", "top-rw"],
                    "sandbox": {
                        "masked_paths": ["shared.txt", "agent.txt"],
                        "agent_rw_paths": ["agent-sandbox-rw"],
                        "extra_ro_paths": ["/opt/shared", "/opt/agent"],
                        "extra_rw_paths": ["/var/agent-rw"],
                    },
                }
            },
        }
    )

    resolved = resolve_sandbox_config(
        config,
        "a",
        SandboxOverride(
            masked_paths=["override.txt", "top.txt"],
            agent_rw_paths=["override-rw"],
            extra_ro_paths=["/opt/override"],
            extra_rw_paths=["/var/override-rw"],
        ),
    )

    assert resolved.masked_paths == [
        "top.txt",
        "shared.txt",
        "agent.txt",
        "override.txt",
    ]
    assert resolved.agent_rw_paths == [
        "top-rw",
        "agent-sandbox-rw",
        "agent-rw",
        "override-rw",
    ]
    assert resolved.extra_ro_paths == [
        "/opt/top",
        "/opt/shared",
        "/opt/agent",
        "/opt/override",
    ]
    assert resolved.extra_rw_paths == [
        "/var/top-rw",
        "/var/agent-rw",
        "/var/override-rw",
    ]


def test_resolve_sandbox_unknown_and_legacy_agent_use_top_level() -> None:
    config = Config.model_validate(
        {
            "sandbox": {"backend": "bwrap"},
            "agents": {"legacy": "legacy-bin --acp"},
        }
    )

    assert resolve_sandbox_config(config, "missing").backend == "bwrap"
    assert resolve_sandbox_config(config, "legacy").backend == "bwrap"


def test_resolve_agent_sandbox_loads_config_and_applies_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "sandbox": {"backend": "bwrap", "network": "host"},
                "agents": {
                    "a": {
                        "argv": ["a"],
                        "sandbox_rw_paths": ["~/extra"],
                        "sandbox": {"network": "none"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)

    resolved = resolve_agent_sandbox("a", SandboxOverride(network="host"))
    assert resolved.backend == "bwrap"
    assert resolved.network == "host"
    assert resolved.agent_rw_paths == ["~/extra"]


def test_resolve_agent_sandbox_fails_closed_on_corrupt_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text('{"sandbox": {"backend": "docker"}}', encoding="utf-8")
    monkeypatch.setattr("acpterm.config.CONFIG_FILE", config_file)

    with pytest.raises(RuntimeError, match="could not be parsed"):
        resolve_agent_sandbox("opencode")
    capsys.readouterr()
