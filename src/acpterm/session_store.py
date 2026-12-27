from __future__ import annotations

from contextlib import suppress
from datetime import datetime, UTC
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


DEFAULT_SESSION_NAME = "default"
SESSIONS_FILE = Path.home() / ".acpterm" / "sessions.json"


def _read() -> dict[str, Any]:
    if not SESSIONS_FILE.exists():
        return {}
    try:
        data = json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
        print(
            f"Warning: Failed to read session store {SESSIONS_FILE}: {e}. Ignoring it.",
            file=sys.stderr,
        )
        return {}
    if not isinstance(data, dict):
        print(
            f"Warning: Session store {SESSIONS_FILE} does not contain a JSON object."
            " Ignoring it.",
            file=sys.stderr,
        )
        return {}
    return data


def _write(data: dict[str, Any]) -> None:
    SESSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=SESSIONS_FILE.parent,
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(data, tmp_file, indent=2)
        os.replace(tmp_path, SESSIONS_FILE)
    except BaseException:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink()
        raise


def _make_key(agent_name: str, cwd: str, name: str) -> str:
    return f"{agent_name}:{cwd}:{name}"


def _candidate_cwds(cwd: str) -> list[str]:
    if not cwd:
        return [cwd]
    path = Path(cwd)
    if not path.is_absolute():
        return [cwd]
    candidates: list[str] = []
    try:
        for current in (path, *path.parents):
            candidates.append(str(current))
            git_marker = current / ".git"
            if git_marker.is_dir() or git_marker.is_file():
                return candidates
    except OSError:
        return [cwd]
    return [cwd]


def get_entry(
    agent_name: str, cwd: str, name: str = DEFAULT_SESSION_NAME
) -> dict[str, Any] | None:
    data = _read()
    for candidate_cwd in _candidate_cwds(cwd):
        entry = data.get(_make_key(agent_name, candidate_cwd, name))
        if isinstance(entry, dict):
            return entry
    return None


def get(agent_name: str, cwd: str, name: str = DEFAULT_SESSION_NAME) -> str | None:
    entry = get_entry(agent_name, cwd, name)
    if not entry:
        return None
    session_id = entry.get("session_id")
    return session_id if isinstance(session_id, str) and session_id else None


def save(
    agent_name: str, cwd: str, session_id: str, name: str = DEFAULT_SESSION_NAME
) -> None:
    data = _read()
    target_cwd = cwd
    existing: Any = None
    for candidate_cwd in _candidate_cwds(cwd):
        candidate_entry = data.get(_make_key(agent_name, candidate_cwd, name))
        if isinstance(candidate_entry, dict):
            target_cwd = candidate_cwd
            existing = candidate_entry
            break
    key = _make_key(agent_name, target_cwd, name)
    if not isinstance(existing, dict):
        existing = {}
    now_iso = datetime.now(UTC).isoformat()
    created_at = existing.get("created_at", now_iso)
    data[key] = {
        "agent_name": agent_name,
        "cwd": target_cwd,
        "name": name,
        "session_id": session_id,
        "created_at": created_at,
        "last_used_at": now_iso,
    }
    _write(data)


def remove(agent_name: str, cwd: str, name: str = DEFAULT_SESSION_NAME) -> bool:
    data = _read()
    for candidate_cwd in _candidate_cwds(cwd):
        key = _make_key(agent_name, candidate_cwd, name)
        if key in data:
            del data[key]
            _write(data)
            return True
    return False


def get_latest(agent_name: str, cwd: str) -> dict[str, Any] | None:
    data = _read()
    for candidate_cwd in _candidate_cwds(cwd):
        matching = [
            e
            for e in data.values()
            if isinstance(e, dict)
            and isinstance(e.get("session_id"), str)
            and e["session_id"]
            and e.get("agent_name") == agent_name
            and e.get("cwd") == candidate_cwd
        ]
        if not matching:
            continue
        matching.sort(
            key=lambda e: str(e.get("last_used_at") or e.get("created_at", "")),
            reverse=True,
        )
        return matching[0]
    return None


def list_sessions(
    agent_name: str | None = None, cwd: str | None = None
) -> list[dict[str, Any]]:
    data = _read()
    entries = [e for e in data.values() if isinstance(e, dict)]
    if agent_name:
        entries = [e for e in entries if e.get("agent_name") == agent_name]
    if cwd is None:
        return entries
    result: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for candidate_cwd in _candidate_cwds(cwd):
        for entry in entries:
            if entry.get("cwd") != candidate_cwd:
                continue
            identity = (entry.get("agent_name"), entry.get("name"))
            if identity in seen:
                continue
            seen.add(identity)
            result.append(entry)
    return result


def parse_timestamp(value: str) -> datetime:
    """Parse a date or ISO-8601 timestamp and normalize it to UTC."""
    text = value.strip()
    if not text:
        raise ValueError("timestamp must not be blank")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def prune(
    *,
    before: datetime,
    agent_name: str | None = None,
    cwd: str | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Remove local session entries strictly older than ``before``.

    Entries missing a parseable timestamp or not matching the optional
    ``agent_name``/``cwd`` filters are preserved.
    """
    cutoff = (
        before.replace(tzinfo=UTC) if before.tzinfo is None else before.astimezone(UTC)
    )
    data = _read()
    if not data:
        return []

    matched: list[tuple[datetime, dict[str, Any], str]] = []
    for key, entry in data.items():
        if not isinstance(entry, dict):
            continue
        if agent_name is not None and entry.get("agent_name") != agent_name:
            continue
        if cwd is not None and entry.get("cwd") != cwd:
            continue
        raw_ts = entry.get("last_used_at") or entry.get("created_at")
        if not isinstance(raw_ts, str):
            continue
        try:
            parsed_ts = parse_timestamp(raw_ts)
        except ValueError:
            continue
        if parsed_ts < cutoff:
            matched.append((parsed_ts, entry, key))

    matched.sort(key=lambda item: (item[0], str(item[1].get("name", ""))))
    if not dry_run and matched:
        for _parsed_ts, _entry, key in matched:
            data.pop(key, None)
        _write(data)
    return [entry for _parsed_ts, entry, _key in matched]
