# Command Whitelisting & Permission Policies

This guide explains how to define auto-approved command whitelists and custom security policies in `acpterm` using **Permission Policy Hooks** (`-p / --on-permission`).

---

## 🛠️ Overview of Permission Policies

When an ACP agent requests permission to run a terminal command or manipulate files, `acpterm` evaluates matching permission hooks and passes event details as environment variables:

* `ACPTERM_PERMISSION_TITLE`: Description of the action (e.g. `Run git status`, `Run npm test`).
* `ACPTERM_PERMISSION_KIND`: Operation category (`execute`, `read`, `write`, `delete`).
* `ACPTERM_PERMISSION_PATH`: Target resource path.

### Policy Script Exit Codes

Your policy script communicates its decision to `acpterm` via exit codes:

| Exit Code | Action | Result |
| :---: | :--- | :--- |
| **`0`** | **Auto-Approve** | Instantly allows the action without prompting. |
| **`1`** | **Auto-Deny** | Instantly cancels the action and notifies the agent. |
| **`2`** | **Fallback** | Prompts the user interactively in the terminal (`Allow? [y/N]`). |
| **Any other code / error** | **Fail Closed** | Auto-denies the action; a hook that crashes, cannot be launched, or exits unexpectedly is never treated as approval or fallback. |

### Denial Reasons

When a policy script exits with code `1`, any message it writes to `stderr` is
captured and sanitized (terminal escape sequences and control characters are
stripped, whitespace is collapsed, and the text is bounded to 500 characters).
The reason is appended to `[perm:denied]` console output and recorded in
exported Markdown transcripts under `## Permissions`, along with the blocking
hook name:

```bash
#!/usr/bin/env bash
echo "blocked destructive command: rm" >&2
exit 1
```

```text
[perm:denied] Denied by policy hook './deny_rm.sh': blocked destructive command: rm
```

```markdown
- ❌ **Run rm** (execute) — denied (./deny_rm.sh): blocked destructive command: rm
```

Unexpected exit codes and launch failures also surface a fail-closed denial
reason in the same places.

### Fallback Context (`exit 2`)

When a policy script exits with code `2`, any message it writes to `stderr` is
sanitized the same way and shown as context above the interactive confirmation
prompt alongside the framed tool name, kind, command, and target path:

```bash
#!/usr/bin/env bash
echo "command not in safe read-only allowlist" >&2
exit 2
```

```text
── [perm] ── Run shell [bash] (execute)
  Command: cat pyproject.toml
  Hook (./fallback_hook.sh): command not in safe read-only allowlist
  Allow? [y/n] (n):
```

Fallback `stderr` is only explanatory: it does not turn the fallback into a
denial. Hook evaluation and fallback trace lines (`Evaluating permission hook
...`, `Fallback requested by hook ...`) are hidden by default and can be
enabled with `--verbose`; denial reasons (`exit 1`), unexpected exit warnings,
and launch errors remain visible without it.

---

## 🚀 Setting Up `scripts/command_whitelist.py`

Create or customize `scripts/command_whitelist.py` to specify your whitelisted commands:

```python
#!/usr/bin/env python3
import os
import sys

# Whitelisted command prefixes/patterns for 'execute' operations
WHITELISTED_COMMANDS = [
    "git status",
    "git diff",
    "git log",
    "uv run pytest",
    "uv run ruff",
    "code-indexer",
    "npm test",
]


def evaluate_permission() -> int:
    title = os.environ.get("ACPTERM_PERMISSION_TITLE", "")
    kind = os.environ.get("ACPTERM_PERMISSION_KIND", "")

    # 1. Always auto-approve read-only file operations
    if kind in ("read", "fs/read_file"):
        return 0  # Auto-Approve

    # 2. Check if execution command matches the whitelist
    if kind in ("execute", "terminal/create", "unknown"):
        for cmd in WHITELISTED_COMMANDS:
            if title.startswith(f"Run {cmd}") or cmd in title:
                return 0  # Auto-Approve

    # 3. Fallback for non-whitelisted actions to interactive prompt
    return 2  # Fallback to interactive terminal prompt


if __name__ == "__main__":
    sys.exit(evaluate_permission())
```

---

## 💻 CLI Usage

Pass the whitelist script via `-p` or `--on-permission`:

```bash
acpterm -a opencode prompt "Check git status and run pytest" -p "python3 scripts/command_whitelist.py"
```

---

## 🌐 Global Configuration (`~/.acpterm/config.json`)

To enforce your command whitelist automatically across all `acpterm` sessions, add the policy to your global configuration:

```json
{
  "hooks": [
    {
      "name": "command-whitelist-policy",
      "on": "permission",
      "run": "python3 /absolute/path/to/scripts/command_whitelist.py"
    }
  ]
}
```
