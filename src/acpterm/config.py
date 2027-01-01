from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
import shlex
import shutil
from typing import Literal

from acp import schema as acp_schema
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
    PrivateAttr,
)

from .hooks import HookDefinition
from .sandbox import SandboxConfig, SandboxOverride


CONFIG_FILE = Path.home() / ".acpterm" / "config.json"

type PermissionMode = Literal["approve-all", "approve-reads", "deny-all"]
type NonInteractivePermissions = Literal["deny", "fail"]
type OutputFormat = Literal["text", "quiet", "json"]
type McpServer = (
    acp_schema.McpServerStdio
    | acp_schema.HttpMcpServer
    | acp_schema.SseMcpServer
    | acp_schema.AcpMcpServer
)

_MCP_SERVER_TYPES: frozenset[str] = frozenset({"stdio", "http", "sse", "acp"})


def parse_mcp_servers(raw: object) -> list[McpServer]:
    """Parse raw ACP MCP server entries, skipping unknown server types.

    Raises:
        ValueError: If ``raw`` is not valid for ``NewSessionRequest.mcp_servers``.
    """
    if isinstance(raw, list):
        filtered: list[object] = []
        for item in raw:
            if isinstance(item, Mapping) and "type" in item:
                server_type = item["type"]
                if (
                    not isinstance(server_type, str)
                    or server_type not in _MCP_SERVER_TYPES
                ):
                    continue
            filtered.append(item)
        raw = filtered
    return acp_schema.NewSessionRequest.model_validate(
        {"cwd": "/", "mcpServers": raw}
    ).mcp_servers


ESSENTIAL_ENV_VARS: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TERM",
        "TMPDIR",
        "TEMP",
        "TMP",
        "LANG",
        "LANGUAGE",
        "TZ",
        "LC_ALL",
        "LC_CTYPE",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
        "XDG_RUNTIME_DIR",
        "SYSTEMROOT",
        "COMSPEC",
        "USERPROFILE",
        "PATHEXT",
    }
)

ESSENTIAL_ENV_PREFIXES: tuple[str, ...] = ("LC_", "XDG_")


def _is_essential_env_var(name: str) -> bool:
    """Return True when ``name`` is a baseline OS/locale/XDG env var."""
    return name in ESSENTIAL_ENV_VARS or name.startswith(ESSENTIAL_ENV_PREFIXES)


def _validate_env_name(name: str) -> None:
    if name == "":
        msg = "Environment variable name must not be empty"
        raise ValueError(msg)
    if "=" in name:
        msg = f"Environment variable name {name!r} must not contain '='"
        raise ValueError(msg)
    if "\x00" in name:
        msg = f"Environment variable name {name!r} must not contain a NUL byte"
        raise ValueError(msg)


class AgentDefinition(BaseModel):
    """Structured agent configuration with explicit argv and env filtering."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    argv: list[str] = Field(min_length=1)
    env_allow: list[str] | None = None
    env_block: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    sandbox_rw_paths: list[str] = Field(default_factory=list)
    sandbox: SandboxOverride | None = None

    @field_validator("argv")
    @classmethod
    def _validate_argv(cls, argv: list[str]) -> list[str]:
        if not argv[0].strip():
            msg = "argv[0] must not be empty or whitespace-only"
            raise ValueError(msg)
        if any("\x00" in arg for arg in argv):
            msg = "argv entries must not contain NUL bytes"
            raise ValueError(msg)
        return argv

    @field_validator("env_allow", "env_block")
    @classmethod
    def _validate_env_names(cls, names: list[str] | None) -> list[str] | None:
        if names is not None:
            for name in names:
                _validate_env_name(name)
        return names

    @field_validator("env")
    @classmethod
    def _validate_env(cls, env: dict[str, str]) -> dict[str, str]:
        for name, value in env.items():
            _validate_env_name(name)
            if "\x00" in value:
                # Never include the value itself; it may be a secret.
                msg = f"Environment variable {name!r} value must not contain a NUL byte"
                raise ValueError(msg)
        return env


type AgentEntry = str | AgentDefinition


class Config(BaseModel):
    """Configuration schema for acpterm."""

    model_config = ConfigDict(hide_input_in_errors=True)

    agents: dict[str, AgentEntry] = Field(default_factory=dict)
    default_agent: str | None = None
    default_permissions: PermissionMode | None = None
    non_interactive_permissions: NonInteractivePermissions = "deny"
    format: OutputFormat = "text"
    suppress_reads: bool = False
    agent_models: dict[str, list[dict[str, str]]] = Field(default_factory=dict)
    default_models: dict[str, str] = Field(default_factory=dict)
    default_modes: dict[str, str] = Field(default_factory=dict)
    max_prompt_chars: int = Field(default=100000)
    hooks: list[HookDefinition] = Field(default_factory=list)
    mcp_servers: list[McpServer] = Field(default_factory=list)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    _load_failed: bool = PrivateAttr(default=False)

    @field_validator("mcp_servers", mode="before")
    @classmethod
    def _validate_mcp_servers(cls, value: object) -> object:
        if isinstance(value, list):
            return parse_mcp_servers(value)
        return value

    @model_validator(mode="after")
    def _validate_agent_sandboxes(self) -> Config:
        for agent_name in self.agents:
            resolve_sandbox_config(self, agent_name)
        return self

    def get_agent_command(self, agent_name: str) -> list[str]:
        """Validate and resolve the full spawn command for an agent.

        Looks up ``agent_name`` in ``self.agents``.
        If found, returns the configured command split into args.
        Falls back to the bare agent binary name if found on PATH.

        Raises:
            ValueError: If agent_name is not registered in config.json and not found on PATH,
                or if the configured command resolves to no arguments.
        """
        if agent_name in self.agents:
            entry = self.agents[agent_name]
            if isinstance(entry, AgentDefinition):
                return list(entry.argv)
            command_str = entry
        else:
            if not shutil.which(agent_name):
                configured = ", ".join(f"'{a}'" for a in self.agents.keys()) or "none"
                msg = (
                    f"Agent '{agent_name}' is not configured in {CONFIG_FILE} under 'agents' "
                    f"and was not found on your system PATH.\n\n"
                    f"Configured agents in config: {configured}\n\n"
                    f"To configure '{agent_name}', add it to {CONFIG_FILE}:\n"
                    f'  "agents": {{\n    "{agent_name}": "path/to/{agent_name} acp"\n  }}'
                )
                raise ValueError(msg)
            command_str = agent_name
        command_parts = shlex.split(command_str)
        if not command_parts:
            msg = (
                f"Configured command for agent '{agent_name}' in {CONFIG_FILE} is empty. "
                f'Set "agents": {{"{agent_name}": "<command>"}} to a non-empty command.'
            )
            raise ValueError(msg)
        return command_parts

    def get_agent_env(
        self,
        agent_name: str,
        base_env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Resolve the child process environment for an agent.

        Legacy or unconfigured agents inherit ``base_env`` unchanged.
        Structured definitions apply ``env_allow``, then ``env_block``, then
        explicit ``env`` overrides in that order.
        """
        env_source: Mapping[str, str] = os.environ if base_env is None else base_env
        if agent_name not in self.agents:
            return dict(env_source)
        entry = self.agents[agent_name]
        if isinstance(entry, str):
            return dict(env_source)

        if entry.env_allow is None:
            result = dict(env_source)
        else:
            allow_set = set(entry.env_allow)
            result = {
                key: value
                for key, value in env_source.items()
                if _is_essential_env_var(key) or key in allow_set
            }
        for name in entry.env_block:
            result.pop(name, None)
        result.update(entry.env)
        return result

    def get_default_model(self, agent_name: str) -> str | None:
        """Get the configured default model for the agent."""
        return self.default_models.get(agent_name)

    def _ensure_writable(self) -> None:
        """Raise if this Config was loaded as a fallback from a corrupt file."""
        if self._load_failed:
            msg = (
                f"Refusing to overwrite {CONFIG_FILE} because it could not be parsed. "
                "Fix or remove the corrupt configuration file first."
            )
            raise RuntimeError(msg)

    def set_default_model(self, agent_name: str, model_id: str) -> None:
        """Set the default model for the agent and save the config."""
        self._ensure_writable()
        self.default_models[agent_name] = model_id
        self.save()

    def get_default_mode(self, agent_name: str) -> str | None:
        """Get the configured default mode for the agent."""
        return self.default_modes.get(agent_name)

    def set_default_mode(self, agent_name: str, mode_id: str) -> None:
        """Set the default mode for the agent and save the config."""
        self._ensure_writable()
        self.default_modes[agent_name] = mode_id
        self.save()

    @classmethod
    def load(cls) -> Config:
        """Load and validate the configuration from disk.

        Returns:
            Config: The validated configuration object, falling back to defaults
                on failure or if the file does not exist.
        """
        if CONFIG_FILE.exists():
            try:
                return cls.model_validate_json(CONFIG_FILE.read_text(encoding="utf-8"))
            except Exception as e:
                import sys

                print(
                    f"Warning: Failed to parse configuration file {CONFIG_FILE}: {e}\n"
                    f"Falling back to default configuration.",
                    file=sys.stderr,
                )
                fallback = cls()
                fallback._load_failed = True
                return fallback
        return cls()

    def save(self) -> None:
        """Save the configuration to disk."""
        self._ensure_writable()
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    def get_agent_models(self, agent_name: str) -> list[dict[str, str]]:
        """Get the configured models list for the agent, with defaults as fallback."""
        if agent_name in self.agent_models:
            return self.agent_models[agent_name]

        # Default fallbacks for common agents
        defaults = {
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
        }
        return defaults.get(agent_name, [])


_SANDBOX_SCALAR_FIELDS: tuple[str, ...] = (
    "backend",
    "image",
    "network",
    "mask_env_file",
    "use_default_agent_paths",
    "bwrap_binary",
    "podman_binary",
)


def _merge_sandbox_lists(*sources: list[str] | None) -> list[str]:
    merged: list[str] = []
    for source in sources:
        if source:
            merged.extend(source)
    return list(dict.fromkeys(merged))


def resolve_sandbox_config(
    config: Config,
    agent_name: str | None = None,
    override: SandboxConfig | SandboxOverride | None = None,
) -> SandboxConfig:
    """Resolve effective sandbox settings with documented precedence.

    Precedence is ``override > per-agent override > top-level default > none``.
    Scalar fields replace lower-precedence values, while list fields merge in
    precedence order with duplicates removed.

    Raises:
        ValidationError: If the merged configuration violates sandbox invariants.
    """
    top = config.sandbox
    agent_override: SandboxOverride | None = None
    agent_rw_paths: list[str] = []
    if agent_name is not None and agent_name in config.agents:
        entry = config.agents[agent_name]
        if isinstance(entry, AgentDefinition):
            agent_override = entry.sandbox
            agent_rw_paths = list(entry.sandbox_rw_paths)

    merged: dict[str, object] = {}
    for field_name in _SANDBOX_SCALAR_FIELDS:
        value = getattr(top, field_name)
        if agent_override is not None and field_name in agent_override.model_fields_set:
            candidate = getattr(agent_override, field_name)
            if candidate is not None or field_name == "image":
                value = candidate
        if isinstance(override, SandboxOverride):
            if field_name in override.model_fields_set:
                candidate = getattr(override, field_name)
                if candidate is not None or field_name == "image":
                    value = candidate
        elif isinstance(override, SandboxConfig):
            value = getattr(override, field_name)
        merged[field_name] = value

    merged["masked_paths"] = _merge_sandbox_lists(
        top.masked_paths,
        agent_override.masked_paths if agent_override is not None else None,
        override.masked_paths if override is not None else None,
    )
    merged["agent_rw_paths"] = _merge_sandbox_lists(
        top.agent_rw_paths,
        agent_override.agent_rw_paths if agent_override is not None else None,
        agent_rw_paths,
        override.agent_rw_paths if override is not None else None,
    )
    merged["extra_ro_paths"] = _merge_sandbox_lists(
        top.extra_ro_paths,
        agent_override.extra_ro_paths if agent_override is not None else None,
        override.extra_ro_paths if override is not None else None,
    )
    merged["extra_rw_paths"] = _merge_sandbox_lists(
        top.extra_rw_paths,
        agent_override.extra_rw_paths if agent_override is not None else None,
        override.extra_rw_paths if override is not None else None,
    )
    return SandboxConfig.model_validate(merged)


def resolve_agent_sandbox(
    agent_name: str,
    override: SandboxConfig | SandboxOverride | None = None,
) -> SandboxConfig:
    """Resolve effective sandbox settings for an agent from loaded config.

    Raises:
        RuntimeError: If the configuration file failed to parse. Spawning must
            fail closed instead of silently disabling the sandbox.
    """
    config = Config.load()
    if config._load_failed:
        msg = (
            f"Refusing to resolve sandbox for agent '{agent_name}' because "
            f"{CONFIG_FILE} could not be parsed. Fix the configuration file first."
        )
        raise RuntimeError(msg)
    return resolve_sandbox_config(config, agent_name, override)


def resolve_agent_command(agent_name: str) -> list[str]:
    """Resolve the full spawn command for an agent using the loaded Config model."""
    return Config.load().get_agent_command(agent_name)


def resolve_agent_spawn(
    agent_name: str,
    base_env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Resolve command and environment for an agent with a single config load.

    Raises:
        RuntimeError: If the configuration file failed to parse. Spawning must
            fail closed instead of falling back to PATH resolution with the full
            host environment.
    """
    config = Config.load()
    if config._load_failed:
        msg = (
            f"Refusing to resolve agent '{agent_name}' because {CONFIG_FILE} "
            "could not be parsed. Fix the configuration file first."
        )
        raise RuntimeError(msg)
    return (
        config.get_agent_command(agent_name),
        config.get_agent_env(agent_name, base_env=base_env),
    )
