# acpterm Recipes & Advanced Prompting Cookbook

A copy-pasteable catalog of high-leverage CLI patterns for everyday engineering,
multi-angle code/test audits, composable personas & skills, and scriptable
automation.

For long-form architectural guides, see [`docs/use-cases/`](use-cases/).

---

## Conventions & Setup

Most recipes below are **agent-agnostic**. Set your preferred agent once (or
configure `"default_agent"` in `~/.acpterm/config.json`) and, optionally, point
`$AI_RESOURCES` at a local library of reusable personas, prompts, and skills
(for example, a repo with `agents/`, `flavors/`, `prompts/`, and `skills/`):

```bash
export AGENT="${AGENT:-opencode}"                  # or copilot, agy, kiro
export AI_RESOURCES="${AI_RESOURCES:-$HOME/DEV/coding-ai-resources}"
export CODE_INDEXER_SKILL="${CODE_INDEXER_SKILL:-$HOME/DEV/code-indexer/skills/code-indexer-cli/SKILL.md}"
export EXPLORE_HOOK="${EXPLORE_HOOK:-$HOME/.acpterm/safe_explore_hook.py}"
```

> [!TIP]
> **Flag disambiguation:** `-r` before `prompt` is global `--resume`
> (`acpterm -r prompt ...`); `-r` after `prompt` is `--resource`. The recipes
> below spell out `--resource` for clarity.

> [!TIP]
> **Composing inputs:** `acpterm prompt` combines `--file` (or piped `stdin`)
> with any trailing positional prompt text, and `--resource` is repeatable. You
> can layer a persona, a flavor, a prompt template, and a scoped instruction in
> a single command.

> [!TIP]
> **Why `--approve-reads` + `-p` instead of `--read-only`:** Many agents issue
> shell calls (`code-indexer`, `fd`, `rg`, `find`, `git`) during exploration,
> and a single `--read-only` denial can cause the agent to cancel the entire
> turn. `--approve-reads` auto-approves read/search tools, and pairing it with
> `-p "python3 $EXPLORE_HOOK"` (see [Section 7](#7-guardrails-hooks--policy-driven-automation))
> auto-approves safe exploration commands while still prompting on writes or
> unknown shell commands. Reserve `--read-only` for unattended CI or hard
> write-blocking boundaries.

---

## Agent Capability & Quirk Matrix

Instead of duplicating every recipe per agent, check what your agent advertises
live with `doctor`:

```bash
acpterm -a "$AGENT" --format json --json-strict doctor \
  | jq '{agent: .agentInfo, session: .agentCapabilities.sessionCapabilities, prompt: .agentCapabilities.promptCapabilities}'
```

| Capability / Feature | Flag / Command | Notes |
| --- | --- | --- |
| Session branching | `--fork <name\|id>` | Requires `sessionCapabilities.fork`. Fails fast if unsupported. |
| Session config options | `options list`, `options set`, `--config k=v` | Requires `session/set_config_option` (e.g., `thought_level`, boolean toggles). |
| Model switching | `-m <id>`, `models set` | Works via `session/set_config_option` or `session/set_model`. |
| Mode switching | `--mode <id>`, `modes set` | Accepts exact ID, `#fragment` of a mode URI (e.g. `plan`), or display name. |
| Slash commands & skills | `commands list` | Some agents (e.g. Copilot) mix built-in commands and user/repo skills in one list. |
| Server-side cleanup | `prompt -E`, `sessions close --delete` | Calls `session/delete` when `sessionCapabilities.delete` is advertised. |

---

## 1. Explore Once, Fork Everywhere (Context Warm-Up + `--fork`)

Exploration is the most expensive part of any deep coding task. Warm up a
single session with a structural map of the repo (or branch), then `--fork` it
into independent specialist passes without paying the exploration cost twice.

### Code-Indexer + Fork: Four Specialist Passes from One Warm Map

Warm up a base session using `code-indexer` so the agent holds a compact,
accurate map of entry points, modules, and tests. Attaching
`$CODE_INDEXER_SKILL` via `--resource` teaches *any* ACP agent the exact
`outline`, `search`, `get_source`, and `find-imports` commands on turn 1
without wasting turns on `--help` or full-file reads (omit `--resource` if your
agent already loads the skill natively):

```bash
# 1. Warm up the shared repo map once (saved as session "repo-map")
acpterm -a "$AGENT" --approve-reads --suppress-reads prompt -s repo-map \
  -p "python3 $EXPLORE_HOOK" \
  --resource "$CODE_INDEXER_SKILL" \
  "Use code-indexer to map this repository's architecture, entry points, key data flows, and test layout. Keep your summary compact."
```

Now fork `repo-map` into completely separate specialist investigations:

```bash
# Fork A: Adversarial test-suite audit (using a reusable prompt file)
acpterm -a "$AGENT" --approve-reads --suppress-reads prompt \
  --fork repo-map -s audit-tests \
  -f "$AI_RESOURCES/prompts/improve-tests.md"

# Fork B: Offensive security audit with a dedicated persona
acpterm -a "$AGENT" --approve-reads --suppress-reads prompt \
  --fork repo-map -E \
  --resource "$AI_RESOURCES/agents/security.agent.md" \
  "Trace untrusted inputs from CLI/config/RPC boundaries to sinks and list concrete exploit paths."

# Fork C: Architecture deepening pass
acpterm -a "$AGENT" --approve-reads --suppress-reads prompt \
  --fork repo-map -E \
  --resource "$AI_RESOURCES/skills/improve-codebase-architecture/SKILL.md" \
  "Identify the top 3 shallow abstractions or leaky boundaries worth deepening."

# Fork D: Quick ad-hoc question against the already-loaded mental model
acpterm -a "$AGENT" --approve-reads prompt \
  --fork repo-map -E \
  "Where are exit codes mapped and tested?"
```

### Branch Context Warm-Up + Parallel Specialist Reviews

```bash
# 1. Load branch context once
acpterm -a "$AGENT" --approve-reads --suppress-reads prompt -s branch-ctx \
  -p "python3 $EXPLORE_HOOK" \
  "Inspect git log main..HEAD and git diff --stat main...HEAD. Read the changed files and summarize the intent and blast radius."

# 2. Fork into reviewer + security + test-gap passes (can even run in parallel)
acpterm -a "$AGENT" --approve-reads --suppress-reads --format quiet prompt \
  --fork branch-ctx -E \
  --resource "$AI_RESOURCES/agents/reviewer.agent.md" \
  "Review main...HEAD for bugs, edge cases, and regressions." > /tmp/review-code.md &

acpterm -a "$AGENT" --approve-reads --suppress-reads --format quiet prompt \
  --fork branch-ctx -E \
  --resource "$AI_RESOURCES/agents/security.agent.md" \
  "Audit main...HEAD for security regressions or unsafe defaults." > /tmp/review-sec.md &

wait
```

> [!NOTE]
> `--fork` cannot be combined with `-r/--resume`, and non-ephemeral forks must
> specify a new `-s <name>` different from the source session.

---

## 2. Test Suite Hardening (`improve-tests.md` & Adversarial Loops)

Combine a high-signal test-audit prompt (such as
`$AI_RESOURCES/prompts/improve-tests.md`: *"Explore my test suite and identify
tests (or group of tests) which are tautological, too structure-sensitive, or
where the mocks don't match reality."*) with `--fork` and `--chain-prompt`.

### Scoped Read-Only Test Audit

`-f` and positional arguments combine, so you can reuse the exact prompt file
while scoping it to specific modules:

```bash
acpterm -a "$AGENT" --approve-reads --suppress-reads prompt -s test-audit \
  -p "python3 $EXPLORE_HOOK" \
  -f "$AI_RESOURCES/prompts/improve-tests.md" \
  "Focus on tests/test_cli.py and tests/test_acp_agent.py. Rank findings by real regression risk and cite file:line."
```

### Cross-Model Adversarial Challenge (Filter False Positives)

Run the initial scan on a fast model, then fork into a stronger model (or
higher `thought_level`) to challenge the findings before touching any code:

```bash
acpterm -a "$AGENT" -m <stronger-model> --approve-reads --suppress-reads prompt \
  --fork test-audit -s test-audit-verified \
  "Act as a skeptical staff engineer. Challenge each finding above: drop false positives and keep only tests that either hide real bugs or break on harmless refactors."
```

### Fork-to-Fix TDD Refactoring Loop

Branch the verified audit into an implementation session that fixes the top
findings and automatically runs `pytest` after the turn:

```bash
acpterm -a "$AGENT" --suppress-reads prompt \
  --fork test-audit-verified -s test-fix \
  --resource "$AI_RESOURCES/agents/implementer.agent.md" \
  -k "uv run pytest -q" \
  --chain-prompt "Review the pytest output and git diff. Fix any failures or flaky assertions." \
  "Fix findings #1 and #2 with minimal, behavior-focused tests."
```

---

## 3. Branch & PR Reviews

### 5-Second Piped Diff Review (Zero Tool Noise)

```bash
git diff main...HEAD | acpterm -a "$AGENT" --approve-reads prompt -E \
  "Review this branch diff for bugs, edge cases, missing tests, and regressions. Cite file:line."
```

### Repo-Aware Review with Clean Terminal Output

```bash
acpterm -a "$AGENT" --approve-reads --suppress-reads prompt -s branch-review \
  --resource "$AI_RESOURCES/agents/reviewer.agent.md" \
  "Review git diff main...HEAD. Inspect surrounding code as needed and group findings by severity."

# Follow up on a specific finding in the same session
acpterm -a "$AGENT" --approve-reads -r prompt "Show a concrete patch for finding #1."
```

### Clean Markdown Review Ready for a PR Comment

`--format quiet` writes only the assistant's raw final text to `stdout` (usage
and diagnostics go to `stderr`):

```bash
git diff main...HEAD | acpterm -a "$AGENT" --approve-reads --format quiet prompt -E \
  --resource "$AI_RESOURCES/agents/reviewer.agent.md" \
  "Review this diff and output concise Markdown bullet points grouped by severity." \
  > /tmp/pr-review.md
```

### Invoking an Agent's Native `/review` Slash Command or Skill

Most review skills invoke `git diff`/`git log` via shell execution, which
`--read-only` blocks. Use `--approve-reads` interactively (auto-approves file
reads, prompts only for shell commands) or pair with a read-only git hook
(see [Section 7](#7-guardrails-hooks--policy-driven-automation)):

```bash
acpterm -a "$AGENT" --approve-reads --suppress-reads prompt -E \
  -p "python3 $EXPLORE_HOOK" \
  "/review main"
```

---

## 4. GitHub Issues & PR Management (`gh` + `acpterm`)

Pair the GitHub CLI (`gh`) with `--format quiet` and `--approve-reads` to turn
issue triage, PR drafting, and PR reviews into fast terminal pipelines. Writing
to a temp file first lets you inspect the output before publishing to GitHub.

### Triage a GitHub Issue Against the Codebase

```bash
gh issue view 142 --json number,title,body,labels,comments \
  | acpterm -a "$AGENT" --approve-reads --suppress-reads prompt -E \
    -p "python3 $EXPLORE_HOOK" \
    --resource "$AI_RESOURCES/agents/triage.agent.md" \
    "Triage this GitHub issue against the current codebase: ground affected files, check for edge cases, and assess whether it fits a single <400-line PR."
```

### Generate a PR Body from Your Branch & Open a Draft PR

```bash
{ git log main..HEAD --oneline; echo "---"; git diff --stat main...HEAD; echo "---"; git diff main...HEAD; } \
  | acpterm -a "$AGENT" --approve-reads --format quiet prompt -E \
    --resource "$AI_RESOURCES/skills/unslop/SKILL.md" \
    "Write a concise PR description in Markdown (Summary, Key Changes, Verification) based on this branch. Output only the Markdown body." \
  > /tmp/pr-body.md

# Inspect /tmp/pr-body.md, then open a draft PR
gh pr create --draft --fill-first --body-file /tmp/pr-body.md
```

### Review a Remote PR & Post a Review Comment

```bash
gh pr diff 153 | acpterm -a "$AGENT" --approve-reads --format quiet prompt -E \
  --resource "$AI_RESOURCES/agents/reviewer.agent.md" \
  "Review PR #153 for bugs, edge cases, and missing tests. Cite file:line and group by severity." \
  > /tmp/pr-153-review.md

# Inspect before posting
cat /tmp/pr-153-review.md
gh pr comment 153 --body-file /tmp/pr-153-review.md
```

### Plan Fixes for Unresolved PR Review Comments

```bash
gh pr view 153 --json title,body,reviews,comments \
  | acpterm -a "$AGENT" --approve-reads --suppress-reads prompt -s pr-153-fixes \
    "List every unresolved review comment on PR #153 and propose minimal fixes for each before making edits."
```

### Draft Release Notes from Recently Merged PRs

```bash
gh pr list --state merged --limit 15 --json number,title,labels,mergedAt \
  | acpterm -a "$AGENT" --approve-reads --format quiet prompt -E \
    --resource "$AI_RESOURCES/skills/unslop/SKILL.md" \
    "Group these merged PRs into concise release notes (Features, Fixes, Docs) with #number references."
```

---

## 5. Portable Personas, Flavors & Skills (Harness-Independent)

Give *any* ACP agent the same structured personas, flavors, and skills via
`--resource` and `--add-dir`.

### Layered Prompt Composition (Persona + Flavor + Task)

```bash
acpterm -a "$AGENT" --approve-reads --suppress-reads prompt -E \
  --resource "$AI_RESOURCES/agents/architect.agent.md" \
  --resource "$AI_RESOURCES/flavors/python.md" \
  "Propose a minimal, reversible design for adding prompt timeouts to acpterm."
```

### Skills as One-Shot Unix Filters (`unslop` on Docs / PR Bodies)

```bash
cat PR_BODY.md | acpterm -a "$AGENT" --approve-reads --format quiet prompt -E \
  --resource "$AI_RESOURCES/skills/unslop/SKILL.md" \
  "Rewrite the piped Markdown following the unslop skill. Output only the revised text." \
  > PR_BODY.clean.md
```

### Forensic `why` & Architectural `how` Walkthroughs

```bash
# Forensic git-history investigation ("why does this exist?")
acpterm -a "$AGENT" --approve-reads --suppress-reads prompt -E \
  --resource "$AI_RESOURCES/skills/why/SKILL.md" \
  "Why does ACPAgent disable elicitation when enable_elicitation=False? Trace git history and callers."

# Read-only runtime mental model ("how does this work?")
acpterm -a "$AGENT" --approve-reads --suppress-reads prompt -E \
  --resource "$AI_RESOURCES/skills/how/SKILL.md" \
  "Walk through the lifecycle of a permission request from ACP RPC to hook evaluation."
```

### Cross-Repo Context with `--add-dir`

Expose reference specs, sibling repos, or your skills library read-only while
keeping writes confined to `--cwd`:

```bash
acpterm -a "$AGENT" -C . \
  --add-dir ../shared-specs \
  --add-dir "$AI_RESOURCES" \
  --approve-reads --suppress-reads prompt -E \
  "Check our implementation against ../shared-specs/protocol.md and list any gaps."
```

### Transcript-Driven Reflection (`--export` -> `reflect` / `session-handoff`)

```bash
# 1. Capture a working session's full transcript
acpterm -a "$AGENT" prompt -s feature-x --export /tmp/feature-x.md \
  "Implement feature X and run tests."

# 2. Run a read-only reflection pass over the transcript to extract durable rules
acpterm -a "$AGENT" --approve-reads prompt -E \
  --resource "$AI_RESOURCES/skills/reflect/SKILL.md" \
  --resource /tmp/feature-x.md \
  "Extract concrete learnings and suggest minimal updates to AGENTS.md."
```

---

## 6. Agent Commands, Skills & Session Options

### Fuzzy Skill Launcher (`commands list` + `jq` + `fzf`)

Some agents mix built-in interactive commands (like `/clear`, `/compact`,
`/exit`) with your skills in `commands list`. Filter out interactive-only
commands and pick a skill with its description:

```bash
acp-skill() {
  local agent="${1:-$AGENT}"
  local cmd
  cmd=$(acpterm -a "$agent" --format json --json-strict commands list \
    | jq -r '.commands[]
      | select(.name | test("^(clear|compact|exit|help|quit)$") | not)
      | "/\(.name)\t\(.description // "")"' \
    | fzf --with-nth=1,2 --delimiter='\t' \
    | cut -f1)
  [ -n "$cmd" ] || return 0
  shift 2>/dev/null || true
  acpterm -a "$agent" --approve-reads --suppress-reads prompt -E "$cmd $*"
}
```

### Skill Discovery & Drift Assertion

Verify that a project or personal skill is still discovered after an agent
upgrade or frontmatter edit:

```bash
acpterm -a "$AGENT" --format json --json-strict commands list \
  | jq -e '[.commands[].name] | index("review") != null' >/dev/null \
  && echo "OK: review command advertised" \
  || echo "MISSING: review command not found"
```

### Inspecting and Updating Arbitrary Session Options

```bash
# Discover all advertised config options (select + boolean)
acpterm -a agy options list

# Update an option on an existing saved session (validates with close-match suggestions)
acpterm -a agy -s arch-pass options set thought_level high

# One-shot override on a prompt run (repeatable)
acpterm -a agy --approve-reads --suppress-reads prompt -E \
  --config thought_level=high \
  "Audit concurrency and cancellation paths in src/acpterm/acp_agent.py."
```

---

## 7. Guardrails, Hooks & Policy-Driven Automation

### Recommended: Denylist Guardrails + `-y` (`acp_factory.runner.guardrails`)

Maintaining a command whitelist quickly turns into whack-a-mole as agents run
`code-indexer`, `uv`, `pytest`, `python3`, `for` loops, `jq`, and subagents.
Instead, pair `-y` (`--approve-all`) with a **denylist + workspace-containment**
permission hook such as `acp_factory.runner.guardrails`. Because `acpterm`
evaluates `-p` hooks *before* `-y`, any `exit 1` from the hook still hard-denies
with a clear reason:

```bash
FACTORY_PY="${FACTORY_PY:-$HOME/.local/share/uv/tools/acp-factory/bin/python}"

acpterm -a "$AGENT" -y --suppress-reads prompt -s audit-tests \
  -p "\"$FACTORY_PY\" -W ignore::RuntimeWarning -m acp_factory.runner.guardrails --deny-writes --no-nudges --resources-dir \"$AI_RESOURCES\"" \
  -f "$AI_RESOURCES/prompts/improve-tests.md"
```

- `--deny-writes` blocks mutating ACP file operations (`edit`/`write`/`delete`/`move`) while letting read-only exploration, `code-indexer`, `pytest`, `python3`, and subagents run without prompts.
- `--no-nudges` disables soft redirect nudges (like blocking `grep`/`find`) so agents that abort turns on any denial don't cancel mid-run.
- `--resources-dir "$AI_RESOURCES"` permits read-only access to sibling files referenced by your skills/personas outside the current repo without tripping workspace containment.

### Alternative: Standalone Safe-Exploration Whitelist Hook (`~/.acpterm/safe_explore_hook.py`)

`--approve-reads` only auto-approves `read` and `search` tool kinds—every
shell command (`code-indexer`, `fd`, `rg`, `find`, `git diff`) arrives as
`execute` and prompts you. Save this hook as `~/.acpterm/safe_explore_hook.py`
(`chmod +x`) to auto-approve safe read-only CLI tools (including safe pipes
like `find ... | head -50` and single-command `for f in ...; do code-indexer outline "$f"; done`
loops) while falling back (`exit 2`) to the interactive prompt for chained
commands (`&&`, `;`, `>`), destructive `find`/`git` flags, or any other tool:

```python
#!/usr/bin/env python3
"""Permission policy hook for acpterm: auto-approve read-only exploration commands."""

from __future__ import annotations

import os
import re
import shlex
import sys


DEFAULT_SAFE_CMDS = (
    "code-indexer,fd,rg,grep,ls,echo,which,pwd,cat,head,tail,wc,sort,uniq,cut,tr,jq,tree,true,"
    "git status,git diff,git log,git show,git branch,find"
)
# Always block command substitution and real file redirections.
HARD_BLOCK_TOKENS = ("`", "$(", ">", ">>")
_HARMLESS_REDIRECT_RE = re.compile(r"(?:\b[12])?>\s*/dev/null\b|2>&1")
_COMPOUND_SPLIT_RE = re.compile(r"&&|\|\||[;\n|]")
_FOR_LOOP_RE = re.compile(
    r"^for\s+[A-Za-z_][A-Za-z0-9_]*\s+in\s+(.+?)\s*;\s*do\s+(.+?)\s*;\s*done$",
    re.DOTALL,
)
UNSAFE_FIND_FLAGS = frozenset(
    {
        "-delete",
        "-exec",
        "-execdir",
        "-ok",
        "-okdir",
        "-fprint",
        "-fprint0",
        "-fprintf",
        "-fls",
    }
)
UNSAFE_GIT_BRANCH_FLAGS = frozenset(
    {"-d", "-D", "--delete", "-m", "-M", "--move", "-c", "-C", "--copy"}
)


def _load_prefixes() -> list[tuple[str, ...]]:
    raw = os.environ.get("ACPTERM_SAFE_CMDS", DEFAULT_SAFE_CMDS)
    prefixes: list[tuple[str, ...]] = []
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        try:
            parts = tuple(shlex.split(entry))
        except ValueError:
            continue
        if parts:
            prefixes.append(parts)
    return prefixes


def _is_safe_segment(segment: str, prefixes: list[tuple[str, ...]]) -> bool:
    try:
        argv = shlex.split(segment)
    except ValueError:
        return False
    if not argv:
        return False
    if argv[0] == "find" and any(arg in UNSAFE_FIND_FLAGS for arg in argv[1:]):
        return False
    if argv[:2] == ["git", "branch"] and any(
        arg in UNSAFE_GIT_BRANCH_FLAGS for arg in argv[2:]
    ):
        return False
    return any(tuple(argv[: len(prefix)]) == prefix for prefix in prefixes)


def _strip_harmless_redirects(cmd: str) -> str:
    return _HARMLESS_REDIRECT_RE.sub("", cmd)


def _is_safe_compound(cmd: str, prefixes: list[tuple[str, ...]]) -> bool:
    cleaned = _strip_harmless_redirects(cmd).strip()
    if not cleaned or any(tok in cleaned for tok in HARD_BLOCK_TOKENS):
        return False
    segments = [seg.strip() for seg in _COMPOUND_SPLIT_RE.split(cleaned) if seg.strip()]
    return bool(segments) and all(_is_safe_segment(seg, prefixes) for seg in segments)


def _is_safe_command(cmd: str, prefixes: list[tuple[str, ...]]) -> bool:
    loop_match = _FOR_LOOP_RE.match(cmd)
    if loop_match:
        items, body = loop_match.group(1), loop_match.group(2)
        if any(
            tok in items for tok in (*HARD_BLOCK_TOKENS, "&&", "||", ";", "|", "\n")
        ):
            return False
        return _is_safe_compound(body, prefixes)
    return _is_safe_compound(cmd, prefixes)


def main() -> int:
    kind = os.environ.get("ACPTERM_PERMISSION_KIND", "")
    if kind in ("read", "search", "think"):
        return 0
    if kind != "execute":
        return 2

    cmd = (
        os.environ.get("ACPTERM_PERMISSION_COMMAND")
        or os.environ.get("ACPTERM_PERMISSION_TITLE")
        or ""
    ).strip()
    if cmd.startswith("Run "):
        cmd = cmd[4:].strip()
    if not cmd:
        return 2

    if _is_safe_command(cmd, _load_prefixes()):
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
```

Use it per run with `-p "python3 ~/.acpterm/safe_explore_hook.py"` (optionally
overriding allowed prefixes with `ACPTERM_SAFE_CMDS="code-indexer,git diff,fd"`),
or register it **globally** in `~/.acpterm/config.json` so every `acpterm` /
`ai` command inherits it automatically:

```json
{
  "hooks": [
    {
      "name": "safe-explore-whitelist",
      "on": "permission",
      "run": "python3 /absolute/path/to/.acpterm/safe_explore_hook.py"
    }
  ]
}
```

### Unattended Read-Only + Git-Inspect Policy Hook (with Denial Reasons)

When you want an agent to run `git diff` / `git log` / `git status` unattended
but hard-deny every other command—with clear denial reasons logged to both the
terminal and `--export` Markdown transcripts:

```bash
acpterm -a "$AGENT" --suppress-reads prompt -E \
  --export /tmp/guarded-review.md \
  -p 'sh -c "
    case \"$ACPTERM_PERMISSION_KIND\" in
      read|search|fs/read_file) exit 0 ;;
    esac
    case \"$ACPTERM_PERMISSION_TITLE\" in
      \"Run git status\"*|\"Run git diff\"*|\"Run git log\"*) exit 0 ;;
    esac
    echo \"blocked by read-only git policy: $ACPTERM_PERMISSION_TITLE ($ACPTERM_PERMISSION_KIND)\" >&2
    exit 1
  "' \
  "Inspect git log -n 5 and git diff main...HEAD and summarize risky changes."
```

Denied calls appear as `[perm:denied] Denied by policy hook ...: blocked by read-only git policy: ...` and are recorded under `## Permissions` in `/tmp/guarded-review.md`. For reusable Python policies, see [command-whitelisting.md](use-cases/command-whitelisting.md).

### Secret-Isolated Review Profile (`env_allow` / `env_block`)

Define a restricted agent profile in `~/.acpterm/config.json` that strips cloud
and deployment credentials before spawning the agent:

```json
{
  "agents": {
    "safe-reviewer": {
      "argv": ["opencode", "acp"],
      "env_block": ["AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "NPM_TOKEN"],
      "env": {
        "ACPTERM_PROFILE": "review-only"
      }
    }
  }
}
```

Then run reviews with `acpterm -a safe-reviewer --approve-reads ...`.

---

## 8. Scripting, Telemetry & CI Building Blocks

### Raw NDJSON Wire-Stream Inspection (with Redacted Reads)

Capture machine-readable ACP traffic while keeping file contents out of CI logs
(live RPC traffic to the agent stays unmasked):

```bash
acpterm -a "$AGENT" --format json --json-strict --suppress-reads --approve-reads prompt -E \
  "Inspect pyproject.toml and summarize the runtime dependencies." \
  | jq -c 'select(.method == "session/update") | {type: .params.update.sessionUpdate, title: .params.update.title}'
```

### Branching on Stable Exit Codes in Scripts

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Agent / protocol / runtime error |
| `2` | CLI usage error (bad/conflicting flags, missing agent) |
| `4` | Requested session not found |
| `130` | Interrupted (`SIGINT` / `SIGTERM`) |

```bash
acpterm -a "$AGENT" --approve-reads --format quiet prompt -s daily-review \
  "Check git diff main...HEAD for regressions." > /tmp/review.md
rc=$?
case "$rc" in
  0)   echo "Review written to /tmp/review.md" ;;
  2)   echo "Invalid CLI flags or missing agent" >&2; exit 2 ;;
  4)   echo "Session not found" >&2; exit 4 ;;
  130) echo "Interrupted" >&2; exit 130 ;;
  *)   echo "Agent/runtime error (exit $rc)" >&2; exit "$rc" ;;
esac
```

### Cross-Agent / Cross-Model Shootout

Run the same prompt across multiple agents and save both clean outputs and full
transcripts for comparison (see also [agent-benchmarking.md](use-cases/agent-benchmarking.md)):

```bash
for agent in opencode copilot agy; do
  echo "=== $agent ==="
  acpterm -a "$agent" --approve-reads --suppress-reads --format quiet prompt -E \
    --export "/tmp/shootout-${agent}.md" \
    -f "$AI_RESOURCES/prompts/improve-tests.md" \
    "Focus on tests/test_cli.py." \
    > "/tmp/shootout-${agent}.txt"
done
```

---

## 9. Drop-In `justfile` Snippets

Add a thin set of `just` recipes to any repo (or your global `justfile`) so
these workflows become 2-word commands:

```just
agent := env("AGENT", "opencode")
ai_res := env("AI_RESOURCES", env("HOME") + "/DEV/coding-ai-resources")
code_indexer_skill := env("CODE_INDEXER_SKILL", env("HOME") + "/DEV/code-indexer/skills/code-indexer-cli/SKILL.md")

# Quick piped diff review (read-only, ephemeral)
review base="main":
    git diff {{base}}...HEAD | acpterm -a {{agent}} --approve-reads prompt -E \
      --resource "{{ai_res}}/agents/reviewer.agent.md" \
      "Review this branch diff for bugs, edge cases, missing tests, and regressions. Cite file:line."

# Warm up a reusable repo map session for subsequent --fork passes
map-repo session="repo-map":
    acpterm -a {{agent}} --approve-reads --suppress-reads prompt -s {{session}} \
      --resource "{{code_indexer_skill}}" \
      "Use code-indexer to map architecture, entry points, data flows, and tests concisely."

# Audit test suite quality (standalone or forked from repo-map)
audit-tests scope="":
    acpterm -a {{agent}} --approve-reads --suppress-reads prompt -s test-audit \
      -f "{{ai_res}}/prompts/improve-tests.md" \
      "{{scope}}"

# Fork an existing session into a specialist persona
fork-with from persona prompt:
    acpterm -a {{agent}} --approve-reads --suppress-reads prompt --fork {{from}} -E \
      --resource "{{ai_res}}/agents/{{persona}}.agent.md" \
      "{{prompt}}"

# Probe agent capabilities without creating a session
probe:
    acpterm -a {{agent}} doctor

# Triage a GitHub issue against the current repo
triage issue:
    gh issue view {{issue}} --json number,title,body,labels,comments \
      | acpterm -a {{agent}} --approve-reads --suppress-reads prompt -E \
        --resource "{{ai_res}}/agents/triage.agent.md" \
        "Triage this issue against the current codebase and assess scope."

# Draft a PR description from the current branch
pr-body base="main":
    { git log {{base}}..HEAD --oneline; echo "---"; git diff --stat {{base}}...HEAD; echo "---"; git diff {{base}}...HEAD; } \
      | acpterm -a {{agent}} --approve-reads --format quiet prompt -E \
        --resource "{{ai_res}}/skills/unslop/SKILL.md" \
        "Write a concise PR description in Markdown (Summary, Key Changes, Verification)."
```
