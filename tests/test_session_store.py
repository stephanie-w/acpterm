from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, UTC
import json
from pathlib import Path

from hypothesis import (
    given,
    strategies as st,
)
import pytest

from acpterm import session_store


@pytest.fixture
def sessions_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "state" / "sessions.json"
    monkeypatch.setattr(session_store, "SESSIONS_FILE", path)
    return path


def test_save_writes_expected_entry_and_leaves_no_temp_file(
    sessions_file: Path,
) -> None:
    session_store.save("agent", "/repo", "sid-1", "default")

    data = json.loads(sessions_file.read_text(encoding="utf-8"))
    entry = data["agent:/repo:default"]
    assert entry["agent_name"] == "agent"
    assert entry["cwd"] == "/repo"
    assert entry["name"] == "default"
    assert entry["session_id"] == "sid-1"
    assert sorted(p.name for p in sessions_file.parent.iterdir()) == ["sessions.json"]


def test_write_failure_removes_temp_file(
    sessions_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_replace(*_args: object, **_kwargs: object) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(session_store.os, "replace", failing_replace)

    with pytest.raises(OSError, match="replace failed"):
        session_store.save("agent", "/repo", "sid-1")

    assert list(sessions_file.parent.iterdir()) == []


def test_write_dump_failure_removes_temp_file(
    sessions_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_dump(*_args: object, **_kwargs: object) -> None:
        raise TypeError("serialize failed")

    monkeypatch.setattr(session_store.json, "dump", failing_dump)

    with pytest.raises(TypeError, match="serialize failed"):
        session_store.save("agent", "/repo", "sid-1")

    assert list(sessions_file.parent.iterdir()) == []


def test_read_recovers_from_invalid_utf8(
    sessions_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sessions_file.parent.mkdir(parents=True, exist_ok=True)
    sessions_file.write_bytes(b"\xff\xfe\x00")

    assert session_store.list_sessions() == []
    assert "Warning" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    ["{not json", "[]", '"text"', "null"],
    ids=["corrupt", "list", "string", "null"],
)
def test_read_recovers_from_invalid_json(
    sessions_file: Path, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    sessions_file.parent.mkdir(parents=True, exist_ok=True)
    sessions_file.write_text(content, encoding="utf-8")

    assert session_store.list_sessions() == []
    assert "Warning" in capsys.readouterr().err


def test_list_sessions_skips_malformed_entries(sessions_file: Path) -> None:
    sessions_file.parent.mkdir(parents=True, exist_ok=True)
    sessions_file.write_text(
        json.dumps(
            {
                "good": {
                    "agent_name": "agent",
                    "cwd": "/repo",
                    "session_id": "sid-good",
                },
                "non-dict": ["not", "a", "dict"],
                "missing-cwd": {"agent_name": "agent", "session_id": "sid-x"},
                "missing-agent": {"cwd": "/repo", "session_id": "sid-y"},
            }
        ),
        encoding="utf-8",
    )

    assert len(session_store.list_sessions()) == 3
    assert [
        e["session_id"]
        for e in session_store.list_sessions(agent_name="agent", cwd="/repo")
    ] == ["sid-good"]


def test_get_skips_malformed_entry(sessions_file: Path) -> None:
    sessions_file.parent.mkdir(parents=True, exist_ok=True)
    key = "agent:/repo:default"
    sessions_file.write_text(
        json.dumps({key: {"agent_name": "agent", "cwd": "/repo"}}), encoding="utf-8"
    )

    assert session_store.get("agent", "/repo") is None

    sessions_file.write_text(json.dumps({key: []}), encoding="utf-8")
    assert session_store.get("agent", "/repo") is None


def test_get_latest_skips_malformed_entries(sessions_file: Path) -> None:
    sessions_file.parent.mkdir(parents=True, exist_ok=True)
    sessions_file.write_text(
        json.dumps(
            {
                "broken": "not-a-dict",
                "no-id": {"agent_name": "agent", "cwd": "/repo"},
                "valid": {
                    "agent_name": "agent",
                    "cwd": "/repo",
                    "session_id": "sid-valid",
                    "last_used_at": "2024-01-01T00:00:00+00:00",
                },
            }
        ),
        encoding="utf-8",
    )

    latest = session_store.get_latest("agent", "/repo")

    assert latest is not None
    assert latest["session_id"] == "sid-valid"


def test_save_replaces_non_dict_entry(sessions_file: Path) -> None:
    sessions_file.parent.mkdir(parents=True, exist_ok=True)
    sessions_file.write_text(
        json.dumps({"agent:/repo:default": "corrupt"}), encoding="utf-8"
    )

    session_store.save("agent", "/repo", "sid-new")

    assert session_store.get("agent", "/repo") == "sid-new"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-01-01", datetime(2026, 1, 1, tzinfo=UTC)),
        (" 2026-01-01T12:30:00 ", datetime(2026, 1, 1, 12, 30, tzinfo=UTC)),
        ("2026-01-01T12:30:00Z", datetime(2026, 1, 1, 12, 30, tzinfo=UTC)),
        (
            "2026-01-01T14:30:00+02:00",
            datetime(2026, 1, 1, 12, 30, tzinfo=UTC),
        ),
    ],
    ids=["date-only", "naive-datetime", "zulu", "offset"],
)
def test_parse_timestamp_normalizes_to_utc(raw: str, expected: datetime) -> None:
    assert session_store.parse_timestamp(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "not-a-date", "2026-02-30", "2026-13-01", "2026-01-01T25:00:00"],
    ids=["empty", "blank", "garbage", "feb-30", "month-13", "hour-25"],
)
def test_parse_timestamp_rejects_invalid_values(raw: str) -> None:
    with pytest.raises(ValueError):
        session_store.parse_timestamp(raw)


@given(st.text(max_size=64))
def test_parse_timestamp_returns_utc_or_rejects_arbitrary_text(raw: str) -> None:
    try:
        parsed = session_store.parse_timestamp(raw)
    except ValueError:
        return
    assert parsed.utcoffset() == timedelta(0)


@given(st.datetimes(timezones=st.timezones()))
def test_parse_timestamp_round_trips_aware_datetimes(value: datetime) -> None:
    assert session_store.parse_timestamp(value.isoformat()) == value.astimezone(UTC)


def _write_store(path: Path, data: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_prune_removes_only_matching_old_entries(sessions_file: Path) -> None:
    cutoff = datetime(2026, 1, 1, tzinfo=UTC)
    _write_store(
        sessions_file,
        {
            "old-last-used": {
                "agent_name": "agent",
                "cwd": "/repo",
                "name": "old-last-used",
                "session_id": "sid-old",
                "created_at": "2025-01-01T00:00:00+00:00",
                "last_used_at": "2025-12-31T23:59:59+00:00",
            },
            "old-fallback-created": {
                "agent_name": "agent",
                "cwd": "/repo",
                "name": "old-fallback-created",
                "session_id": "sid-fallback",
                "created_at": "2025-06-01T00:00:00+00:00",
                "last_used_at": "",
            },
            "boundary": {
                "agent_name": "agent",
                "cwd": "/repo",
                "name": "boundary",
                "session_id": "sid-boundary",
                "created_at": "2025-01-01T00:00:00+00:00",
                "last_used_at": "2026-01-01T00:00:00+00:00",
            },
            "newer": {
                "agent_name": "agent",
                "cwd": "/repo",
                "name": "newer",
                "session_id": "sid-newer",
                "last_used_at": "2026-06-01T00:00:00+00:00",
            },
            "other-agent": {
                "agent_name": "other",
                "cwd": "/repo",
                "name": "other-agent",
                "session_id": "sid-other",
                "last_used_at": "2020-01-01T00:00:00+00:00",
            },
            "other-cwd": {
                "agent_name": "agent",
                "cwd": "/other",
                "name": "other-cwd",
                "session_id": "sid-cwd",
                "last_used_at": "2020-01-01T00:00:00+00:00",
            },
            "missing-timestamp": {
                "agent_name": "agent",
                "cwd": "/repo",
                "name": "missing-timestamp",
                "session_id": "sid-missing",
            },
            "bad-timestamp": {
                "agent_name": "agent",
                "cwd": "/repo",
                "name": "bad-timestamp",
                "session_id": "sid-bad",
                "last_used_at": "not-a-date",
            },
            "non-string-timestamp": {
                "agent_name": "agent",
                "cwd": "/repo",
                "name": "non-string-timestamp",
                "session_id": "sid-non-string",
                "last_used_at": 12345,
            },
            "blank-timestamp": {
                "agent_name": "agent",
                "cwd": "/repo",
                "name": "blank-timestamp",
                "session_id": "sid-blank",
                "created_at": "   ",
            },
            "non-dict": ["not", "a", "dict"],
        },
    )

    pruned = session_store.prune(
        before=cutoff, agent_name="agent", cwd="/repo", dry_run=False
    )

    assert [entry["name"] for entry in pruned] == [
        "old-fallback-created",
        "old-last-used",
    ]
    remaining = json.loads(sessions_file.read_text(encoding="utf-8"))
    assert set(remaining) == {
        "boundary",
        "newer",
        "other-agent",
        "other-cwd",
        "missing-timestamp",
        "bad-timestamp",
        "non-string-timestamp",
        "blank-timestamp",
        "non-dict",
    }
    assert sorted(p.name for p in sessions_file.parent.iterdir()) == ["sessions.json"]


def test_prune_normalizes_naive_and_aware_cutoff(sessions_file: Path) -> None:
    _write_store(
        sessions_file,
        {
            "entry": {
                "agent_name": "agent",
                "cwd": "/repo",
                "name": "entry",
                "last_used_at": "2026-01-01T01:00:00+02:00",
            }
        },
    )

    assert session_store.prune(before=datetime(2025, 12, 31, 23, 30), dry_run=True) == [
        {
            "agent_name": "agent",
            "cwd": "/repo",
            "name": "entry",
            "last_used_at": "2026-01-01T01:00:00+02:00",
        }
    ]


@pytest.mark.parametrize("dry_run", [False, True], ids=["prune", "dry-run"])
def test_prune_respects_dry_run(sessions_file: Path, dry_run: bool) -> None:
    cutoff = datetime(2026, 1, 1, tzinfo=UTC)
    original = {
        "old": {
            "agent_name": "agent",
            "cwd": "/repo",
            "name": "old",
            "last_used_at": "2025-01-01T00:00:00+00:00",
        },
        "new": {
            "agent_name": "agent",
            "cwd": "/repo",
            "name": "new",
            "last_used_at": "2026-06-01T00:00:00+00:00",
        },
    }
    _write_store(sessions_file, original)

    pruned = session_store.prune(
        before=cutoff, agent_name="agent", cwd="/repo", dry_run=dry_run
    )

    assert [entry["name"] for entry in pruned] == ["old"]
    raw_text = sessions_file.read_text(encoding="utf-8")
    if dry_run:
        assert json.loads(raw_text) == original
    else:
        assert json.loads(raw_text) == {"new": original["new"]}


def test_prune_missing_store_returns_empty_without_creating_file(
    sessions_file: Path,
) -> None:
    result = session_store.prune(before=datetime(2026, 1, 1, tzinfo=UTC), dry_run=False)

    assert result == []
    assert not sessions_file.exists()


def test_prune_no_matches_does_not_write(sessions_file: Path) -> None:
    original = {
        "new": {
            "agent_name": "agent",
            "cwd": "/repo",
            "name": "new",
            "last_used_at": (datetime.now(UTC) - timedelta(days=1)).isoformat(),
        }
    }
    _write_store(sessions_file, original)

    assert (
        session_store.prune(
            before=datetime.now(UTC) - timedelta(days=30),
            agent_name="agent",
            cwd="/repo",
        )
        == []
    )
    assert json.loads(sessions_file.read_text(encoding="utf-8")) == original


def test_prune_sorts_by_timestamp_then_name(sessions_file: Path) -> None:
    _write_store(
        sessions_file,
        {
            "b": {
                "agent_name": "agent",
                "cwd": "/repo",
                "name": "b",
                "last_used_at": "2025-01-01T00:00:00+00:00",
            },
            "a": {
                "agent_name": "agent",
                "cwd": "/repo",
                "name": "a",
                "last_used_at": "2025-01-01T00:00:00+00:00",
            },
            "older": {
                "agent_name": "agent",
                "cwd": "/repo",
                "name": "older",
                "last_used_at": "2024-01-01T00:00:00+00:00",
            },
        },
    )

    pruned = session_store.prune(
        before=datetime(2026, 1, 1, tzinfo=UTC),
        agent_name="agent",
        cwd="/repo",
        dry_run=True,
    )

    assert [entry["name"] for entry in pruned] == ["older", "a", "b"]
