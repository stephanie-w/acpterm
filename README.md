# acpterm

A CLI client for the [Agent Client Protocol (ACP)][acp]. Spawns an ACP-compatible agent
and displays its thinking, tool calls, and responses in the terminal.

## Install

### Local Development

```bash
uv sync
```

### Global Installation

To install `acpterm` globally as a CLI tool available system-wide in your terminal, run:

```bash
uv tool install .
```

*(Alternatively, if using `pipx`: `pipx install .`)*


## Quick Start

One-shot prompt (no session saved):

```bash
acpterm -a opencode prompt -E "what does this repo do?"
```

Create a named session and send prompts:

```bash
acpterm -a opencode prompt -s my-session "find the flaky test and fix it"
```

Send follow-up prompts in the same session, or use `-r` to resume the last session:

```bash
acpterm -a opencode prompt -s my-session "now add a regression test"
acpterm -a opencode -r prompt "check the tests"
```

## Usage

```
acpterm [OPTIONS] COMMAND [ARGS]...
```

### Options

| Flag | Description |
|------|-------------|
| `-a, --agent <name>` | ACP agent binary to spawn (falls back to `default_agent` in config) |
| `-C, --cwd <path>` | Working directory for the agent and session lookup (default: current directory) |
| `--add-dir <path>` | Additional workspace directory the agent may read; repeat the flag for multiple roots |
| `--mcp-config <path>` | Path to a JSON file containing an array of MCP server definitions (relative paths resolve against `--cwd`; overrides `mcp_servers` from config) |
| `-s, --session <name>` | Session name for `prompt` (default: `default`) |
| `-r, --resume` | Resume the most recently used session for this project |
| `-m, --model <id>` | Override or set the active model for the session |
| `--mode <id>` | Override or set the active mode for the session |
| `--config <key=value>` | Set an advertised session config option for `prompt`; repeat for multiple options |
| `-y, --yes, --approve-all` | Auto-approve all permission requests without prompting |
| `--approve-reads` | Auto-approve read/search permission requests without prompting |
| `--deny-all` | Deny all permission requests without prompting |
| `--read-only` | Run the agent in read-only mode (disables file modifications); cannot be combined with permission mode flags |
| `--sandbox <none\|bwrap\|podman>` | Opt in to OS-level sandboxing (overrides per-agent and top-level `sandbox` config; default: `none`) |
| `--sandbox-image <image>` | Container image for the `podman` backend (overrides `sandbox.image`; required for `podman` unless configured) |
| `--sandbox-ro <path>` | Additional read-only mount path for the OS sandbox; repeat the flag to append multiple paths |
| `--sandbox-rw <path>` | Additional read-write mount path for the OS sandbox; repeat the flag to append multiple paths |
| `--no-fs` | Disable client filesystem capabilities (`fs/read_text_file` and `fs/write_text_file`) |
| `--format <text\|quiet\|json>` | Output format for `prompt`, `doctor`, and management list/show commands (`sessions list`, `sessions show`, `sessions prune`, `models list`, `modes list`, `options list`, `commands list`) (default: `text`; falls back to `format` in config) |
| `--json-strict` | Suppress non-error informational stderr output in `json` mode (requires effective format `json`; exits with code `2` otherwise) |
| `--suppress-reads / --no-suppress-reads` | Suppress file contents from read-like tool output in `text` mode and read-like tool-call/`fs/read_text_file` payloads in `json` NDJSON logs, rendering a compact line-count and size summary instead (overrides `suppress_reads` in config) |

Pass `--add-dir` repeatedly to expose directories outside `--cwd` without changing
the session working directory. Reads are allowed from every added root, while
writes stay confined to `--cwd`:

```bash
acpterm -a opencode -C . --add-dir ../shared-specs --add-dir docs prompt "list the specs"
```

### MCP Servers

Configure MCP servers for every session in `~/.acpterm/config.json` under
`mcp_servers` using the ACP MCP server schema (`stdio`, `http`, `sse`, or
`acp`; literal `env` and `headers` values are preserved):

```json
{
  "mcp_servers": [
    {
      "type": "stdio",
      "name": "my-tools",
      "command": "/usr/local/bin/mcp-server",
      "args": ["--port", "0"],
      "env": [{"name": "DEBUG", "value": "1"}]
    }
  ]
}
```

Pass `--mcp-config <path>` to supply a JSON array of MCP server definitions for
one invocation. The flag replaces `mcp_servers` from config (no merging), and a
relative path is resolved against the effective `--cwd`. The file must contain at
least one valid MCP server entry:

```json
[
  {
    "type": "http",
    "name": "remote-tools",
    "url": "https://example.com/mcp",
    "headers": []
  }
]
```

```bash
acpterm -a opencode -C . --mcp-config ./mcp.json prompt "list available tools"
```

### OS Sandboxing

`acpterm` can run the agent inside an OS-level sandbox using bubblewrap (`bwrap`) or Podman (`podman`). Sandboxing is opt-in and disabled (`none`) by default. Enable it per invocation with the top-level CLI flags:

```bash
acpterm -a opencode --sandbox bwrap prompt "run the test suite"
acpterm -a opencode --sandbox podman --sandbox-image localhost/opencode:latest prompt "review this diff"
acpterm -a opencode --sandbox bwrap --sandbox-ro /opt/shared-read --sandbox-rw /tmp/cache prompt "build the project"
```

- `--sandbox <none|bwrap|podman>` selects the backend for this invocation.
- `--sandbox-image <image>` overrides `sandbox.image` for the `podman` backend. `--sandbox podman` fails with a usage error (exit code `2`) when no image is supplied by the flag or config.
- Repeatable `--sandbox-ro <path>` and `--sandbox-rw <path>` flags append read-only or read-write mounts to the configured `extra_ro_paths` / `extra_rw_paths` (duplicates are removed in precedence order). Paths may use `~` and `$VAR` expansion.

Precedence is `CLI --sandbox* > per-agent sandbox override > top-level sandbox default > none`. For example, `--sandbox bwrap` overrides a per-agent `"backend": "none"`, and `--sandbox none` disables a configured top-level or per-agent sandbox. Before spawning an agent, `acpterm` validates the effective sandbox configuration and probes the selected backend; configuration errors exit with code `2`, while backend probe failures exit with code `1` and include remediation guidance. Commands that do not spawn an agent (such as `config show`, `config init`, or cache-only `models list`) do not run the sandbox preflight.

Configure defaults and per-agent overrides in `~/.acpterm/config.json`:

```json
{
  "agents": {
    "opencode": {
      "argv": ["opencode", "acp"],
      "sandbox_rw_paths": ["~/.cache/opencode"],
      "sandbox": {
        "backend": "none"
      }
    }
  },
  "sandbox": {
    "backend": "bwrap",
    "image": "localhost/opencode:latest",
    "network": "host",
    "mask_env_file": true,
    "masked_paths": [".env"],
    "use_default_agent_paths": true,
    "agent_rw_paths": ["~/.local/share/opencode"],
    "extra_ro_paths": ["/opt/shared-ro"],
    "extra_rw_paths": ["/var/cache/opencode"],
    "bwrap_binary": "bwrap",
    "podman_binary": "podman"
  }
}
```

Top-level `sandbox` supports `backend` (`none`, `bwrap`, or `podman`), `image`, `network` (`host` or `none`), `mask_env_file`, `masked_paths`, `use_default_agent_paths`, `agent_rw_paths`, `extra_ro_paths`, `extra_rw_paths`, `bwrap_binary`, and `podman_binary`. Structured per-agent definitions accept `sandbox` (partial overrides such as `backend`, `image`, `network`, or mount lists) and `sandbox_rw_paths` (read-write paths merged with `agent_rw_paths`).

Combining OS sandboxing with `--read-only` strengthens the boundary: in addition to protocol-level `writeTextFile: false` and permission filtering, the workspace (and linked git common directory) is mounted read-only inside `bwrap` / `podman`, enforcing kernel-level `EROFS` on any write attempt, including shell commands that bypass ACP tool permissions.

### Commands

#### `doctor`

Probe the agent's `initialize` handshake without creating a session. `acpterm doctor`
runs the selected agent with strict read-only probe settings (`enable_fs=False`,
`terminal=False`, permission mode `deny-all`, no elicitation, no session restore or
creation) and prints what the agent advertises: `protocolVersion`, `agentInfo`,
session/prompt/MCP capabilities, and `authMethods`.

```bash
acpterm -a opencode doctor
acpterm --format json --json-strict -a opencode doctor
acpterm --format quiet -a opencode doctor
```

The command always stops the spawned subprocess before exiting and never calls
`session/new`, `session/load`, `session/resume`, or `session/fork`. Use `--format
json` (optionally with `--json-strict`) for a single structured JSON document or
`--format quiet` for plain ANSI-free `key=value` lines. Spawn or `initialize`
failures exit with code `1` and a diagnostic; a missing `-a/--agent` (with no
configured `default_agent`) exits with code `2` before spawning anything.

#### `prompt`

Send a prompt to an agent. Automatically creates or resumes the session (unless `-E/--ephemeral` is passed).

Ephemeral runs also request server-side deletion (`session/delete`) before disconnecting when the agent advertises `session_capabilities.delete`; agents without that capability are left untouched.

Use `--fork <session-or-id>` to branch an existing session (either a saved session name or a raw ACP session ID) and inherit its context without re-exploring the codebase. The agent must advertise `session/fork`; otherwise the command fails without creating a blank session.

```bash
acpterm -a opencode prompt "refactor the auth module"
acpterm -a opencode prompt -s api-session "implement token pagination"
acpterm -a opencode -r prompt "continue implementation"
acpterm -a opencode prompt -E "explain this codebase in one sentence"  # one-shot ephemeral run
acpterm -a opencode prompt --fork api-session -s review-pass "review error handling"  # branch into a new saved session
acpterm -a opencode prompt --fork <session-id> -E "try an alternative approach"       # one-shot branch from a raw session ID
acpterm -a opencode prompt -y "do stuff"                              # auto-approve permissions
echo "explain this repo" | acpterm -a opencode prompt                  # pipe prompt from stdin
printf "def add(a, b): return a + b\n" | acpterm -a opencode prompt "Review this function"  # combine stdin with an argument
acpterm -a opencode prompt --file prompt.md                             # load prompt from file
acpterm -a agy prompt --config thought_level=medium "explain this repo" # set a session config option
acpterm -a agy prompt --config thought_level=high --config auto_approve=true "plan the refactor"
```

## Exit Codes

`acpterm` uses stable exit codes so scripts and CI pipelines can branch on outcomes:

| Code | Constant | Meaning |
| --- | --- | --- |
| `0` | `SUCCESS` | Success |
| `1` | `RUNTIME_ERROR` | Agent / protocol / runtime error |
| `2` | `USAGE_ERROR` | CLI usage error (bad/conflicting flags, missing agent) |
| `3` | `TIMEOUT` | Prompt timeout exceeded (reserved for upcoming timeout handling) |
| `4` | `SESSION_NOT_FOUND` | Requested session not found |
| `5` | `PERMISSION_DENIED` | Every permission request denied/cancelled, none approved; also used when `--non-interactive-permissions fail` aborts a turn because prompting is unavailable |
| `130` | `INTERRUPTED` | Interrupted (`SIGINT` / `SIGTERM`) |

## Supported Agents

Any binary that implements the [ACP protocol][acp] works out of the box:

```bash
acpterm -a opencode prompt "fix the lint errors"
acpterm -a kiro prompt "implement feature X"
acpterm -a agy prompt "review this PR"
```

## Default Agent

`-a/--agent` selects the agent. When it's not passed, `acpterm` uses
`default_agent` from `~/.acpterm/config.json`:

```json
{
  "default_agent": "kiro"
}
```

`-a/--agent` always overrides `default_agent`. If neither is set, `acpterm`
exits with an error asking you to pass `-a/--agent` or set `default_agent`.

## Output Format

Set the default output format with `format` in `~/.acpterm/config.json`:

```json
{
  "default_agent": "opencode",
  "format": "quiet"
}
```

Valid values are `"text"` (default), `"quiet"`, and `"json"`. The top-level
`--format` option overrides `format` from config, including `--format text`
overriding a configured `"format": "quiet"` or `"format": "json"`.

Set `"suppress_reads": true` in `~/.acpterm/config.json` to replace read-like
tool output contents in `text` mode with a compact summary such as
`[read output suppressed: 248 lines, 8.4 KB]`, while keeping the tool
title/path visible. `--suppress-reads` enables suppression for a single run,
and `--no-suppress-reads` overrides a configured `true`. The flag is accepted
with any `--format`; `quiet` mode already omits tool output.

In `json` mode, `--suppress-reads` is an opt-in redaction exception to the raw
wire-level NDJSON stream. It keeps valid JSON-RPC message shapes while replacing
raw file contents in `fs/read_text_file` responses and read-like
`session/update` tool-call payloads with the same compact summary placeholder.
Live ACP traffic returned to the agent remains unmasked.

In `quiet` mode, `acpterm prompt` writes only the assistant's raw final text to
stdout, without Rich Markdown rendering, thinking/tool/mode/model chrome, or
`[done]` status lines. Token, context, and cost usage summaries and single-line
`error: ...` diagnostics are written to stderr, making stdout safe to capture
in shell scripts:

```bash
acpterm --format quiet -y prompt -E "Reply with only the word ok" 1>out.txt 2>err.txt
```

In `json` mode, `acpterm prompt` writes every raw wire-level ACP JSON-RPC
message exchanged during the run as NDJSON (one compact JSON object per line)
to stdout, with no wrapper envelope, Rich rendering, or ANSI escape sequences.
The opt-in `--suppress-reads` flag is the only exception: it redacts read-like
payloads in the emitted NDJSON while preserving valid ACP JSON-RPC message
shapes and leaving live RPC traffic unmasked. Set `json` as the default with
`"format": "json"` in `~/.acpterm/config.json`:

```json
{
  "default_agent": "opencode",
  "format": "json"
}
```

Informational diagnostics such as warnings, verbose wire logs, and usage
summaries are written to stderr so stdout remains valid NDJSON. Pass
`--json-strict` to suppress those non-error informational stderr messages;
error diagnostics are still written to stderr with a non-zero exit code.
`--json-strict` requires an effective format of `json` (via `--format json` or
config `"format": "json"`), and exits with code `2` otherwise:

```bash
acpterm --format json --json-strict -y prompt -E "Reply with only the word ok" 2>err.txt | jq -c '{method: .method, id: .id}'
```

The same `--format` and `--json-strict` options apply to `doctor` and the read-only
management list/show commands: `sessions list`, `sessions show`, `models list`,
`modes list`, `options list`, and `commands list`.

- In `json` mode, each command writes a single pretty-printed JSON document to
  stdout with no Rich tables, markup, or ANSI escape sequences. For example:

  ```bash
  acpterm -a opencode --format json --json-strict doctor | jq .
  acpterm -a opencode --format json --json-strict sessions list --local | jq .
  acpterm -a opencode --format json models list | jq '.models[].id'
  acpterm -a opencode --format json options list | jq '.options[] | {id, current_value}'
  ```

- In `quiet` mode, each command writes one plain line per entry: `<name>\t<session_id>`
  for local `sessions list`, `<session_id>` for agent-side `sessions list` and
  `sessions show`, `<id>` for `models list` and `modes list`,
  `<id>=<current_value>` for `options list`, and `/<name>` for `commands list`.
  Commands with no entries write nothing to stdout:

  ```bash
  acpterm -a opencode --format quiet doctor
  acpterm -a opencode --format quiet sessions list --local
  acpterm -a opencode --format quiet commands list
  ```

- In `text` mode (the default), existing Rich tables and styled output are
  unchanged. Explicit `--format text` still overrides a configured `"format"`
  of `"quiet"` or `"json"`.
- Informational notices, such as the `sessions list` fallback notice when the
  agent does not support `session/list` or verbose cache-refresh dumps, are
  written to stderr in `json` mode and suppressed when `--json-strict` is set.
  In `quiet` mode they are suppressed. Errors in `json` and `quiet` modes are
  written as `error: ...` to stderr with empty stdout and exit code `1`.

## Structured Agent Definitions & Environment Filtering

Entries under `agents` in `~/.acpterm/config.json` can be either a legacy
command string (split with `shlex.split`) or a structured object with an
explicit `argv` array and per-agent environment filtering:

```json
{
  "agents": {
    "safe-opencode": {
      "argv": ["opencode", "acp"],
      "env_allow": ["OPENAI_API_KEY"],
      "env_block": ["AWS_SECRET_ACCESS_KEY"],
      "env": {
        "ACPTERM_PROFILE": "restricted"
      }
    }
  }
}
```

`argv` is required, non-empty, and passed directly to the child process
without shell splitting. Environment filtering applies in this order:

1. **`env_allow`**: when omitted or `null`, the child inherits the full host
   environment. When set, only minimal process essentials present in the
   host environment (`PATH`, `HOME`, `USER`, `LOGNAME`, `SHELL`, `TERM`,
   `TMPDIR`, `TEMP`, `TMP`, `LANG`, `LC_ALL`, `LC_CTYPE`,
   `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_CACHE_HOME`, `XDG_STATE_HOME`,
   `XDG_RUNTIME_DIR`, `SYSTEMROOT`, `COMSPEC`, `USERPROFILE`, `PATHEXT`)
   plus the listed variable names are inherited. An empty list (`[]`) keeps
   only those essentials; missing variables are not invented.
2. **`env_block`**: removes the listed variable names after `env_allow`,
   including essentials or allowed names.
3. **`env`**: explicit key/value pairs applied last, overriding earlier
   layers (and `env_block`).

Invalid definitions (empty `argv`, NUL bytes, malformed environment variable
names, or unknown keys) fail validation at config load time; validation
errors do not echo secret values.

## Example Output

```
$ acpterm -a opencode prompt "find the flaky test and fix it"

[thinking] Investigating test suite for flaky failures

[tool] Run npm test -- --reporter=verbose (pending)
[tool] Run npm test -- --reporter=verbose (completed)
  ✓ auth.login (0.8s)
  ✗ checkout.submit (timed out after 5000ms)
  ✓ cart.add (0.3s)

[thinking] Found it — checkout.submit has a race condition in the async setup

[tool] Edit src/checkout.test.ts (completed)
  Success. Updated 1 file.

[tool] Run npm test -- checkout.submit (completed)
  ✓ checkout.submit (0.4s)

Fixed: added `await` to the setup hook in checkout.submit. The test was
reading stale state from the previous run.

```

## Model & Mode Customization

> **Note:** `-m`/`--model` works via either `session/set_config_option` (standard) or `session/set_model` (newer protocol). Support varies by agent — opencode v1.2.24 supports `session/set_model` but not the older method. If an explicit `-m`/`--model` or `--mode` override is unrecognized or rejected by the agent, `acpterm` fails fast with an error and a non-zero exit code. Stale `default_models`/`default_modes` defaults in `~/.acpterm/config.json` still log a warning and continue.

You can customize the LLM model and agent operating mode in two ways:

1. **Temporary Override**: Pass the global `-m` / `--model` or `--mode` options to override settings for the current command:
   ```bash
   acpterm -a opencode -m gemini-2.5-flash --mode plan prompt -E "explain this project"
   ```

2. **Persistent Default**: Set the default model or mode for an agent using the `models set` and `modes set` commands. This updates your configuration file so future sessions automatically run with them:
   ```bash
   acpterm -a opencode models set gemini-2.5-pro
   acpterm -a opencode modes set plan
   ```

Model and mode preferences are saved per-agent in `~/.acpterm/config.json` under the `default_models` and `default_modes` keys:
```json
{
  "default_models": {
    "opencode": "gemini-2.5-pro",
    "kiro": "kiro-large"
  },
  "default_modes": {
    "opencode": "plan"
  }
}
```

`--mode` and `default_modes` accept the exact mode ID advertised by the agent, the case-insensitive fragment after `#` in a mode URI, or the mode's display name. For example, Copilot CLI advertises `https://agentclientprotocol.com/protocol/session-modes#plan` (name `Plan`), so `--mode plan` resolves to that full URI before `session/set_mode` is called. Exact IDs take precedence over fragments, which take precedence over display names.

### Discovering Agent Config Options

Use `options list` to see every session config option the agent advertises, including non-model options such as `thought_level` and boolean toggles. The command is read-only and refreshes the local agent cache when it is missing or stale:

```bash
acpterm -a agy options list
```

```text
                     Config Options — agy
┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┓
┃ ID            ┃ Name          ┃ Type    ┃ Current ┃ Values           ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━━━━━━┩
│ model         │ Model         │ select  │ pro     │ flash, pro       │
│ thought_level │ Thought Level │ select  │ medium  │ low, medium, high│
│ auto_approve  │ Auto Approve  │ boolean │ false   │ true, false      │
└───────────────┴───────────────┴─────────┴─────────┴──────────────────┘
```

Use `options set <key> <value>` to update a config option directly on the saved session for the current agent and working directory. The command reconnects to the saved session, validates the key and value against the advertised options, and refreshes the cached options with any sibling changes returned by the agent:

```bash
acpterm -a agy options set thought_level high
acpterm -a agy options set auto_approve true
```

Boolean options accept `true` or `false` (case-insensitive). Unknown option keys and invalid values fail with an error and a close-match suggestion without calling `session/set_config_option`.

Pass `--config key=value` to `prompt` to set any of these options for the run. Repeat the flag to set several options; `select` values are matched against the advertised choices and `boolean` options accept `true` or `false` (case-insensitive):

```bash
acpterm -a agy prompt --config thought_level=medium "explain this repository"
acpterm -a agy prompt --config thought_level=high --config auto_approve=true "plan the refactor"
```

Explicit `--config` overrides fail fast: unknown option IDs or invalid values produce an error with close-match suggestions and a non-zero exit code without sending the prompt. Stale `default_models` and `default_modes` defaults from `~/.acpterm/config.json` remain non-fatal warnings. Boolean options are rendered as `[config] auto_approve=true`, separate from `[model]` updates.

### Non-Interactive Python API

`ACPAgent` advertises form-based elicitation by default, which lets agents expose interactive tools such as `ask_user`. For non-interactive orchestrators, disable it so `initialize` omits the capability and any `elicitation/create` request is declined instead of rendering a terminal form:

```python
from pathlib import Path
from acpterm.acp_agent import ACPAgent

agent = ACPAgent(
    project_root=Path("."),
    agent_binary="copilot",
    auto_approve=True,
    enable_elicitation=False,
)
```

Client filesystem capabilities are enabled by default. Pass `--no-fs` on the CLI or `enable_fs=False` to `ACPAgent` to advertise `read_text_file=False` and `write_text_file=False` during `initialize` and reject any `fs/*` request with `method_not_found` (`-32601`):

```python
agent = ACPAgent(
    project_root=Path("."),
    agent_binary="copilot",
    enable_fs=False,
)
```

Pass `suppress_reads=True` to `ACPAgent` to mask read-like tool output in `text` mode or redact read payloads in `json` NDJSON logs for library callers without changing user config. In `json` mode, redaction applies only to the emitted NDJSON; live RPC responses returned to the agent stay unmasked:

```python
agent = ACPAgent(
    project_root=Path("."),
    agent_binary="copilot",
    output_format="json",
    suppress_reads=True,
)
```

Library callers can override how the agent subprocess is spawned and register lifecycle cleanup. When `command` is omitted, `ACPAgent` resolves the command from `agent_binary` as usual; when `env` is omitted, the resolved spawn environment (or the process environment if `command` is injected without `env`) is used. `cleanup_callbacks` (sync or async zero-argument callables) and `cleanup_paths` (files, symlinks, or directories) run best-effort exactly once when the agent stops, including after a failed `start()`. Pass `masked_paths` (relative to `project_root` or absolute) to reject host-side `fs/read_text_file` and `fs/write_text_file` requests that target those paths, including through symlinks and descendants of masked directories:

```python
agent = ACPAgent(
    project_root=Path("."),
    command=["my-agent", "--acp"],
    env={"MY_AGENT_TOKEN": "secret"},
    cleanup_callbacks=[remove_temp_state],
    cleanup_paths=[Path(".acp-tmp")],
    masked_paths=[Path(".env"), Path("secrets")],
)
```

## Permission Modes

Permission handling can be selected explicitly with mutually exclusive global flags:

| Flag | Behavior |
|------|----------|
| `-y`, `--yes`, `--approve-all` | Auto-approve every permission request |
| `--approve-reads` | Auto-approve read/search requests; prompt for everything else |
| `--deny-all` | Deny every permission request without prompting |
| `--read-only` | Hard read-only boundary; safe reads/searches auto-approve, everything else is denied |

Only one of `--approve-all` (`-y`/`--yes`), `--approve-reads`, `--deny-all`, and `--read-only` may be combined at a time. Passing conflicting flags (for example `-y --read-only` or `--approve-all --deny-all`) exits with status code `2` and a usage error before any agent is spawned.

`--approve-reads` (and the omitted-`kind` heuristic described under [Read-Only Mode](#read-only-mode)) trusts agent-supplied `kind`, `title`, and `name` fields when classifying a request as a read or search. Unlike `--read-only`, it does not enable write-blocking interception or advertise write-disabled client capabilities, so a non-compliant agent that misclassifies a mutating tool call can still execute it. Use `--read-only` when you need a hard filesystem boundary.

When no permission mode is selected, interactive permission prompts use `y/N` (`default=False`): pressing Enter fails closed and denies the request. Closed stdin (`EOFError`) and `Ctrl-C` also deny.

### Non-Interactive Permissions

Use `--non-interactive-permissions` (`deny` or `fail`, default `deny`) to control what happens when a permission request reaches the interactive prompt but stdin or stderr is not a TTY (for example in CI or piped `prompt` runs):

- `deny`: deny the request and print a notice to stderr explaining that interactive prompting is unavailable. If every permission request in the turn is denied, `acpterm` exits with code `5` (`PERMISSION_DENIED`).
- `fail`: abort the turn immediately with a `PERMISSION_PROMPT_UNAVAILABLE` error and exit with code `5` (`PERMISSION_DENIED`), cancelling the agent without waiting for further tool calls.

This option is orthogonal to `--approve-all`, `--approve-reads`, `--deny-all`, and `--read-only` and does not conflict with them. For example, `--approve-reads --non-interactive-permissions fail` auto-approves reads and fails if a write or execute request would require prompting. Turns with zero permission requests, or turns with at least one approved request, exit with code `0` even if other requests were denied.

Set the default in `~/.acpterm/config.json` with `non_interactive_permissions`:

```json
{
  "non_interactive_permissions": "fail"
}
```

CLI `--non-interactive-permissions` always overrides `config.non_interactive_permissions`. Invalid values fail validation with exit code `2` (CLI) or fall back to the default configuration with a warning on stderr (config file).

### Config Default

Set `default_permissions` in `~/.acpterm/config.json` to choose a default mode:

```json
{
  "default_permissions": "approve-reads"
}
```

Accepted values are `"approve-all"`, `"approve-reads"`, and `"deny-all"` (or `null`/omitted for interactive prompts). CLI permission flags always take precedence over `default_permissions`, and `--read-only` overrides any configured permission mode. Invalid values fail validation and fall back to the default configuration with a warning on stderr.

## Read-Only Mode

You can run agents in read-only mode by passing the `--read-only` flag globally:

```bash
acpterm -a opencode --read-only prompt -E "analyze the entry point and list its dependencies"
```

In read-only mode:
- The client advertises `writeTextFile: false` capability during the initial connection handshake. Compliant agents will automatically disable file-writing tools.
- If the agent attempts to call a write operation regardless, the client intercepts and blocks it, raising a runtime error to protect your codebase from any modifications.
- Permission requests for `kind="read"` and `kind="search"` are auto-approved after registered `permission_hooks` run; a hook denial blocks the request. Every other permission kind is denied by default.
- When an agent omits `tool_call.kind`, read-only mode applies a conservative leading-word heuristic (`read`, `search`, `find`, `grep`, `glob`, `list`, `view`, `inspect`) anchored at the start of the title/name. Safe examples include `Read src/app.py`, `read_file`, and `grep_search`; substrings and mutating actions such as `README.md`, `Truncate log.txt`, and `Edit README.md` are rejected. Titles or names that begin with a safe verb but contain a trailing mutating verb (such as `List then delete all files` or `Search and overwrite`) are also rejected. When both title and tool name are present, both must match.

If you use the Python API and need shell commands (`kind="execute"`) evaluated by your own policy, pass `read_only_delegate_execute=True` to `ACPAgent`:

```python
from pathlib import Path
from acpterm.acp_agent import ACPAgent
from acpterm.hooks import HookDefinition

agent = ACPAgent(
    project_root=Path("."),
    read_only=True,
    read_only_delegate_execute=True,
    permission_hooks=[
        HookDefinition(name="allowlist", on="permission", run="python3 policy.py")
    ],
)
```

This opt-in is off by default and fail-closed: `kind="execute"` is approved only when a registered `permission_hook` explicitly allows it (exit code `0`). Hook denial, fallback, missing hooks, or any error denies the request without falling through to `--yes`, silent auto-approval, or the interactive prompt. Mutating kinds other than `execute` and `fs/write_text_file` remain hard-denied regardless of the opt-in.

Shell-command safety is delegated to your hooks, so treat every field as agent-supplied and unverified. `ACPTERM_PERMISSION_COMMAND` is read from the tool call's `rawInput` (`command`/`cmd`) and is **not** checked against the command the agent actually executes; the full payloads are available as `ACPTERM_PERMISSION_RAW_INPUT` and `ACPTERM_PERMISSION_CONTENT`. Agents are not required to send `rawInput`, and a compromised agent can set `title`, `name`, or `rawInput` to anything. When the command is empty or the input is malformed, deny the request rather than trusting these fields. A read-only shell allowlist that matches only this permission payload cannot guarantee the agent's real invocation is safe — enforce execution policy at a layer that observes the actual command.

## Prompt Size Guardrail

To protect against accidental high token consumption or costs:
- A default safety limit of **100,000 characters** is enforced on the total prompt payload.
- In interactive terminal sessions, exceeding this limit triggers a confirmation prompt (`[y/N]`) before proceeding.
- In piped/non-interactive sessions, the command will be blocked and exit with an error.

You can raise this limit by configuring `max_prompt_chars` in your configuration file (`~/.acpterm/config.json`):

```json
{
  "max_prompt_chars": 500000
}
```

## Lifecycle Hooks & Prompt Chaining

`acpterm` supports event-driven hooks that execute shell commands or chain follow-up prompts when an agent turn completes.

### 1. CLI Usage

Run a shell command or script when the turn completes using `-k` / `--on-turn-end`:

```bash
acpterm -a opencode prompt -E "refactor the auth module" -k "uv run ruff format"
```

Automatically chain a follow-up prompt to the agent:

```bash
acpterm -a opencode prompt -E "implement data validation" --chain-prompt "Now generate pytest unit tests for this code."
```

Dynamic Permission Policy Hooks (`-p` / `--on-permission`):

Evaluate file/command permissions dynamically using a policy script:

```bash
acpterm -a opencode prompt -E "refactor code" -p "python3 scripts/permission_policy.py"
```

* **Exit Code 0**: Auto-Approve (Allowed)
* **Exit Code 1**: Auto-Deny (Cancelled)
* **Exit Code 2**: Fallback (Interactive terminal prompt). Any sanitized `stderr` written by the hook is displayed as fallback context above the interactive prompt, and the prompt frames the exact tool, kind, command, and target path being approved.
* **Any Other Exit Code or Execution Error**: Fail-closed (Auto-Deny) — a hook that crashes, cannot be launched, or exits unexpectedly never falls through to `--yes`, silent auto-approval, or an interactive prompt.

Permission hook evaluation and fallback trace logs (such as `Evaluating permission hook ...` and `Fallback requested by hook ...`) are gated behind `--verbose`; denials, unexpected exit warnings, and launch errors remain visible without it.

Tool Call Hooks (`"on": "tool_call"`):

Configure `tool_call` hooks in `~/.acpterm/config.json` to observe tool usage as the agent works. They fire **once per announced tool call** (`ToolCallStartEvent`) and **not** on streaming progress updates, so long-running tools do not spawn duplicate hook processes. Conditions may inspect `tool_name`, `tool_title`, `tool_kind`, `tool_status`, and `tool_call_id`, and the same values are exposed through `ACPTERM_TOOL_*` environment variables.

`chain_prompt` is **ignored** on `tool_call` hooks because they run mid-turn with no prompt handle; `acpterm` prints a warning when not running silently. Use a `turn_end` hook for prompt chaining.

Combine transcript export with performance monitoring:

```bash
SLOW_THRESHOLD_SECONDS=10.0 acpterm -a opencode prompt -E "build the CLI features" \
  --export transcript.md \
  -k "python3 scripts/monitor_slow_response.py"
```

### 2. Environment Variables Passed to Hook Scripts

When a hook script runs, `acpterm` populates turn context as environment variables:

| Environment Variable | Description |
| :--- | :--- |
| `ACPTERM_EVENT` | Event trigger type (`turn_end`, `tool_call`, `permission`) |
| `ACPTERM_SESSION_ID` | Active session ID |
| `ACPTERM_AGENT` | Agent binary name (`opencode`, `kiro`, etc.) |
| `ACPTERM_STOP_REASON` | Turn stop reason (`end_turn`, `max_tokens`, `refusal`) |
| `ACPTERM_TRANSCRIPT` | Absolute path to exported Markdown transcript (if specified) |
| `ACPTERM_PROMPT` | Original prompt text sent in the turn |
| `ACPTERM_DURATION_SECONDS` | Total turn execution time in seconds |
| `ACPTERM_PERMISSION_TITLE` | Description of the requested permission (e.g. `Write text file src/auth.py`) |
| `ACPTERM_PERMISSION_KIND` | Permission operation category (`read`, `write`, `execute`, `delete`) |
| `ACPTERM_PERMISSION_PATH` | Path of file/resource affected by permission request |
| `ACPTERM_TOOL_CALL_ID` | Identifier of the announced tool call (`tool_call` hooks only) |
| `ACPTERM_TOOL_NAME` | Tool name as reported by the agent, e.g. `bash` (`tool_call` hooks only) |
| `ACPTERM_TOOL_TITLE` | Human-readable tool call title (`tool_call` hooks only) |
| `ACPTERM_TOOL_KIND` | Tool kind, e.g. `execute`, `read`, `edit` (`tool_call` hooks only) |
| `ACPTERM_TOOL_STATUS` | Status reported with the tool call start (`tool_call` hooks only) |
| `ACPTERM_CWD` | Absolute path to project working directory |

### 3. Chain Prompt Placeholders

`--chain-prompt` and the `chain_prompt` config field support the following placeholders, expanded once from the completed turn:

| Placeholder | Value |
| :--- | :--- |
| `{event}` | Event trigger type (`turn_end` only; `chain_prompt` is ignored on `tool_call` hooks) |
| `{session_id}` | Active session ID |
| `{agent}` | Agent binary name (`opencode`, `kiro`, etc.) |
| `{stop_reason}` | Turn stop reason (`end_turn`, `max_tokens`, `refusal`) |
| `{transcript_path}` | Absolute path to the exported Markdown transcript |
| `{transcript}` | Alias for `{transcript_path}` |
| `{prompt}` | Original prompt text sent in the turn |
| `{duration}` | Turn execution time in seconds, formatted to two decimals |
| `{cwd}` | Absolute path to the project working directory |

Optional values that are unset expand to an empty string. Expansion is a single pass: literal braces (JSON objects, code snippets, Python f-strings, `{}`, `{0}`, or stray `{` / `}`) and unknown placeholders such as `{exit_code}` are preserved verbatim instead of raising an error.

### 4. Global Configuration

Define permanent default hooks in `~/.acpterm/config.json`:

```json
{
  "hooks": [
    {
      "name": "auto-format",
      "on": "turn_end",
      "run": "uv run ruff format"
    },
    {
      "name": "path-policy",
      "on": "permission",
      "run": "python3 scripts/permission_policy.py"
    },
    {
      "name": "log-execute-tools",
      "on": "tool_call",
      "condition": "tool_kind == 'execute'",
      "run": "printf '%s %s (%s)\\n' \"$ACPTERM_EVENT\" \"$ACPTERM_TOOL_TITLE\" \"$ACPTERM_TOOL_KIND\" >> /tmp/acpterm-tool-calls.log"
    },
    {
      "name": "slow-response-alert",
      "on": "turn_end",
      "condition": "duration > 10.0",
      "run": "python3 scripts/monitor_slow_response.py"
    }
  ]
}
```

## Use Cases & Advanced Workflows

For copy-pasteable everyday one-liners and advanced prompting patterns (`--fork`, `code-indexer`, portable personas/skills, `improve-tests`, `--suppress-reads`, `fzf` launchers, `justfile` recipes), start with the **[Recipes & Advanced Prompting Cookbook](docs/recipes.md)**.

`acpterm` also includes deep-dive guides for production workflows:

1. **[LLM-as-a-Judge & Agent Usage Auditing](docs/use-cases/llm-as-a-judge.md)**: Evaluate code quality, token efficiency, and MCP skill adoption using 2-step transcript judging or automated post-turn auditing scripts (`-k / --on-turn-end`).
2. **[CI/CD Automated PR & Security Reviews](docs/use-cases/ci-cd-reviews.md)**: Run headless, read-only (`--read-only`) agent reviews inside GitHub Actions or GitLab CI pipelines.
3. **[Self-Healing Refactoring & Test Loops](docs/use-cases/self-healing-loops.md)**: Construct automated test-driven prompt chaining loops with `--chain-prompt` and post-turn verification scripts.
4. **[Multi-Agent Benchmarking & Comparison](docs/use-cases/agent-benchmarking.md)**: Benchmark and compare execution duration, token consumption, and tool calls across different ACP agents (`opencode`, `kiro`, `agy`).
5. **[Command Whitelisting & Permission Policies](docs/use-cases/command-whitelisting.md)**: Define auto-approved command whitelists and dynamic permission policies using `-p / --on-permission` hooks.




## Session Storage

Sessions are persisted in `~/.acpterm/sessions.json`, keyed by agent name, working
directory, and session name. This lets you resume sessions across CLI invocations.

Local session lookup, save, resume (`-r`/`--resume`), `sessions show`,
`sessions close`, `models set`, `modes set`, `options set`, and shell completion
walk up from `--cwd` (or the current directory) to the nearest git root,
stopping at the enclosing directory of a `.git` directory or file (so git
worktrees and submodules form their own boundary). Saving from a nested
subdirectory updates the matched repository session in place instead of creating
duplicate entries. Outside a git repository, only the exact `cwd` is checked.

Use `acpterm sessions close <name> --delete` to also request server-side session
deletion (`session/delete`) when the agent advertises `session_capabilities.delete`.
Without `--delete`, closing only notifies the agent and removes local metadata, so
the session may remain visible in the agent's own UI.

`acpterm sessions close` sends `session/close` only when the agent advertises
`session_capabilities.close`. If the capability is missing or the request fails,
the local metadata is still removed and the command reports that the server-side
close was not supported or failed.

`acpterm sessions list` queries agent-side sessions with `session/list` when the
agent advertises `sessionCapabilities.list`, showing each session's ID, title,
working directory, and last update time (plus `Next cursor:` when more pages are
available). Use `--filter-cwd <dir>` to filter by a directory (relative paths
resolve against `-C / --cwd`) and `--cursor <cursor>` to fetch the next page.
When the agent does not support `session/list`, the command prints a notice and
falls back to local `~/.acpterm/sessions.json` records for the current agent and
working directory. Pass `--local` to skip starting the agent and list only local
saved sessions; `--local` cannot be combined with `--filter-cwd` or `--cursor`.

Use `acpterm sessions prune` to remove stale local entries for the current agent and
working directory without starting the agent. Choose exactly one filter:
`--older-than <days>` (entries last used more than that many days ago, `0` allowed)
or `--before <YYYY-MM-DD|ISO-8601>` (entries last used strictly before a date or
timestamp; naive values are interpreted as UTC). Matching uses `last_used_at` and
falls back to `created_at`; entries without a parseable timestamp are preserved.
Pass `--dry-run` to preview matching entries without modifying `sessions.json`.
`--format` supports `text`, `quiet` (`<name>\t<session_id>`), and `json`; missing,
conflicting, or invalid filters (including invalid dates and negative or
non-integer `--older-than`) exit with code `2` before any entries are removed.

```bash
acpterm -a opencode sessions prune --older-than 30 --dry-run
acpterm -a opencode sessions prune --before 2026-01-01
```

## Rejected / Questionable Features

*   ~~**Background Execution (`--no-wait`)**~~: Planned to allow enqueuing prompts without waiting for the response. Rejected because unattended background execution requires blind auto-approval of all agent actions (such as file modifications and shell commands), which presents significant safety risks, alongside process management complexity.

## Known Limitations

*   **Kiro file reading**: Kiro Engine v3 blocks `read_file` and `grep_search` tool calls at the agent level, reporting them as `failed` to the LLM without ever issuing an ACP `request_permission` call. This means acpterm's permission layer cannot intercept or approve them. Root cause: the ACP SDK serializes `FileSystemCapabilities` with `exclude_defaults=True`, so `writeTextFile: false` is omitted from the `initialize` handshake. Kiro interprets the absent field as the client not supporting fs operations and disables all fs tools (including reads). The `--trust-tools` flag on `kiro-cli` only applies to `chat` mode, not `acp` mode, so there is no CLI workaround. Known working clients (e.g. `kiro-acp-telegram-bot`) suggest recognized client names may resolve this — the exact mechanism hasn't been identified. This issue does not affect other ACP-compliant agents (e.g. opencode).

## License

This project is licensed under the [MIT License](LICENSE).

[acp]: https://agentclientprotocol.com
