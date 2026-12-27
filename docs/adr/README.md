# Architecture Decision Records

This directory tracks significant architectural decisions for `acpterm` (security/permission boundaries, protocol contracts, CLI invariants, and cross-repo separation of concerns).

## Lifecycle

`Proposed` → `Accepted` → `Deprecated` | `Superseded by ADR-NNNN` (or `Rejected`)

Never rewrite an `Accepted` ADR's decision. To change direction, add a new ADR (`NNNN+1`) that supersedes the previous one and update the old ADR's `Status` line.

## Index

| ADR | Title | Status | Date |
| :--- | :--- | :--- | :--- |
| [ADR-0001](0001-permission-architecture-and-sandboxing.md) | Keep `acpterm`'s Permission Layer Thin; Defer Declarative Policy Engine and External Guardrails Library | Accepted | 2026-12-27 |
