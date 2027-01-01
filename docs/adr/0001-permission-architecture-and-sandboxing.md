# ADR-0001: Keep `acpterm`'s Permission Layer Thin; Defer Declarative Policy Engine and External Guardrails Library

- **Status:** Accepted; OS-level sandboxing (`--sandbox`) is now implemented
- **Date:** 2026-12-27

## Context

`acpterm` currently mediates ACP `session/request_permission` requests alongside several overlapping permission layers:

1. Agent-native permission controls (opaque and inconsistent across ACP agents).
2. `acpterm` built-in modes (`--read-only`, `--approve-reads`, `--approve-all` / `-y`, `--deny-all`) plus `--non-interactive-permissions` (`deny` | `fail`, exit code `5`).
3. External `-p` / `--on-permission` hooks (e.g., `acp_factory.runner.guardrails`, which performs semantic checks on shell commands, writes, and allowed resource directories).
4. OS-level sandboxing (`--sandbox none|bwrap|podman`), which enforces hard filesystem and network boundaries at the kernel/process level (implemented via `src/acpterm/sandbox.py`, config resolution, and CLI flags).

Evaluating issue `#156` (adding an in-process declarative `--permission-policy` engine, ~650–800 lines across ~9 files) and considering whether to extract `acp-factory`'s guardrails into a shared Python library highlighted two risks:

- **Illusion of safety:** Without a semantic hook or OS sandbox, `autoApprove: ["execute"]` is effectively equivalent to `-y` because shell commands can bypass `autoDeny: ["edit", "delete"]` (e.g., via `rm`, `sed -i`, or `python -c`). Meanwhile, standard ACP `ToolCallUpdate.kind` values do not include non-standard categories like `"subagent"`, which agents emit inconsistently (`kind: "other"`, `name: "task"`, etc.).
- **Overlapping complexity:** Adding a declarative policy engine and/or a third shared guardrails repository creates long-term maintenance and precedence complexity for rules that OS-level sandboxing will largely supersede for security.

## Options Considered

1. **Option A — Build an in-process declarative `--permission-policy` engine (`#156`)**
   - *Pros:* Allows per-kind/per-tool allow/deny/escalate rules without writing a `-p` hook; can fast-deny `edit`/`delete` in-process before spawning external hooks.
   - *Cons:* Adds ~650–800 lines, a new JSON schema, strict-validation divergence from `Config.load()`, and another layer in the permission precedence stack; cannot safely govern shell `execute` commands without fragile parsing; largely superseded by OS sandboxing.
2. **Option B — Extract `acp-factory` guardrails into a common library shared with `acpterm`**
   - *Pros:* Single reusable implementation of semantic command/path guardrails across tools.
   - *Cons:* Premature abstraction — `acp-factory` is the only real owner today, `acpterm` should remain a general-purpose ACP client decoupled from `acp-factory`'s opinionated rules, and `--sandbox` is expected to shrink or replace most guardrail checks. Adds a third repo, release cycle, and lockfile churn.
3. **Option C — Separate Enforcement (OS Sandbox) from Protocol/UX (`acpterm`), keeping `-p` hooks as the decoupling boundary** *(Chosen)*
   - *Pros:* Clear two-layer mental model: OS sandboxing enforces hard security boundaries, while `acpterm` stays a thin ACP client (`-y` in sandboxes, `--approve-reads` interactively, `--read-only` for lightweight unsandboxed reads, `--non-interactive-permissions` for CI/scripts, and `-p` for custom semantic hooks). Zero new cross-repo dependencies.
   - *Cons:* Users who want fine-grained non-security tool blocking (e.g., blocking `subagent`/`task` calls or prompting on `delete` inside a writable sandbox) must use a `-p` hook or wait until a concrete need justifies a minimal flag (e.g., `--deny-tools`).

## Decision

Adopt **Option C**:

- **Keep `acpterm`'s permission layer thin and UX-focused:** Retain the existing coarse modes (`--read-only`, `--approve-reads`, `--approve-all`, `--deny-all`), non-interactive policy (`--non-interactive-permissions`, `#109`), interactive prompt clarity (`#154`), and the `-p` / `--on-permission` hook interface (`stdin` JSON → exit codes `0` allow / `1` deny / `2` fallback).
- **Close `#156` (and duplicate `#110`) as not planned for now:** Do not add an in-process declarative `--permission-policy` engine while OS-level sandboxing is the planned security boundary.
- **Do not extract `acp-factory` guardrails into a shared library:** Keep `guardrails` owned by `acp-factory` and invoked via `acpterm`'s `-p` hook boundary. Revisit extraction (preferring a standalone CLI hook over a shared Python library dependency) only if multiple independent consumers still require shared semantic rules *after* OS sandboxing lands.

## Consequences

### Positive
- Simpler, clearer permission model: OS sandbox = security boundary; `acpterm` = ACP protocol & user interaction; `-p` hooks = optional semantic policy.
- Avoids ~650–800 lines of policy-engine code, config validation special cases, and precedence-stack complexity in `acpterm`.
- Keeps `acpterm` cleanly decoupled from `acp-factory`.

### Negative / Trade-offs
- No built-in declarative way in `acpterm` to auto-approve `think`/`fetch` or hard-deny agent-specific tools like `task`/`subagent` without a `-p` hook.
- Autonomous workflows (such as `just.ai` and `acp-factory`) can now opt into OS-level sandboxing (`--sandbox bwrap|podman`) as the hard security boundary, while `-y` paired with `-p` guardrails hooks remains available for unsandboxed or fine-grained tool policy use cases.

## Related

- Issues / PRs: `#109` (non-interactive permission policy & exit code 5), `#110` / `#156` (closed: declarative `--permission-policy`), `#154` (interactive permission prompt clarity), `#150` / `#151` (permission hook denial reasons & transcripts), `#164` / `#167` (OS-level sandboxing implementation and `--sandbox*` CLI flags).
- ADRs / Docs: [ADR Index](README.md)
