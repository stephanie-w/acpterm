from __future__ import annotations

from io import StringIO
from typing import Any

from acp import schema as acp_schema
import pytest
from rich.console import Console

from acpterm import output
from acpterm.session_events import (
    CompactionSummaryChunkEvent,
    CompactionUpdateEvent,
    ConfigOptionsEvent,
    ContentStats,
    CurrentModeEvent,
    MessageChunkEvent,
    ModelConfigEvent,
    PlanEvent,
    ThoughtChunkEvent,
    ToolCallProgressEvent,
    ToolCallStartEvent,
    UsageEvent,
)


@pytest.fixture(autouse=True)
def _reset_state() -> Any:
    output.reset_state()
    yield
    output.reset_state()


@pytest.fixture
def rendered(monkeypatch: pytest.MonkeyPatch) -> StringIO:
    stream = StringIO()
    console = Console(
        file=stream,
        width=200,
        force_terminal=False,
        color_system=None,
        highlight=False,
    )
    monkeypatch.setattr(output, "_console", console)
    return stream


def _patched_consoles(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[StringIO, StringIO]:
    out = StringIO()
    err = StringIO()
    monkeypatch.setattr(
        output,
        "_console",
        Console(
            file=out,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    monkeypatch.setattr(
        output,
        "_err_console",
        Console(
            file=err,
            width=200,
            force_terminal=False,
            color_system=None,
            highlight=False,
        ),
    )
    return out, err


@pytest.fixture
def quiet_rendered(monkeypatch: pytest.MonkeyPatch) -> tuple[StringIO, StringIO]:
    out, err = _patched_consoles(monkeypatch)
    output.reset_state(output_format="quiet")
    return out, err


@pytest.fixture
def json_rendered(monkeypatch: pytest.MonkeyPatch) -> tuple[StringIO, StringIO]:
    out, err = _patched_consoles(monkeypatch)
    output.reset_state(output_format="json")
    return out, err


def test_quiet_mode_suppresses_chrome_and_renders_raw_assistant_text(
    quiet_rendered: tuple[StringIO, StringIO],
) -> None:
    out, err = quiet_rendered
    output.render_session_event(ThoughtChunkEvent(message_id="t", text="thinking"))
    output.render_session_event(CurrentModeEvent(current_mode_id="build"))
    output.render_session_event(ModelConfigEvent(model="gpt-5"))
    output.render_session_event(
        ConfigOptionsEvent(options=(("thought_level", "high"),))
    )
    output.render_session_event(
        CompactionUpdateEvent(compaction_id="c", status="in_progress")
    )
    output.render_session_event(
        CompactionSummaryChunkEvent(compaction_id="c", text="summary")
    )
    output.render_session_event(
        ToolCallStartEvent(
            tool_call_id="tc",
            title="Run shell",
            kind="execute",
            status="pending",
            name="bash",
            raw_input=None,
        )
    )
    output.render_session_event(
        PlanEvent(
            entries=(
                acp_schema.PlanEntry(content="step", priority="high", status="pending"),
            )
        )
    )
    output.display_initial_session_info(
        acp_schema.NewSessionResponse(
            session_id="s",
            modes=acp_schema.SessionModeState(
                current_mode_id="build",
                available_modes=[acp_schema.SessionMode(id="build", name="Build")],
            ),
            config_options=[
                acp_schema.SessionConfigOptionSelect(
                    id="model",
                    name="Model",
                    current_value="gpt-5",
                    options=[
                        acp_schema.SessionConfigSelectOption(
                            value="gpt-5", name="GPT-5"
                        )
                    ],
                )
            ],
        )
    )
    output.render_session_event(
        MessageChunkEvent(message_id="m1", text="**bold** [red]raw[/red] ")
    )
    output.render_session_event(MessageChunkEvent(message_id="m1", text="end"))

    assert out.getvalue() == ""

    output.format_stop_reason("end_turn", usage={"total_tokens": 42})

    assert out.getvalue() == "**bold** [red]raw[/red] end\n"
    assert "[tokens] 42 tokens" in err.getvalue()
    assert "[done]" not in out.getvalue()
    assert "[done]" not in err.getvalue()
    for label in (
        "[thinking]",
        "[tool]",
        "[mode]",
        "[model]",
        "[config]",
        "[plan]",
        "[compaction]",
    ):
        assert label not in out.getvalue()


def test_quiet_mode_empty_response_writes_nothing_to_stdout(
    quiet_rendered: tuple[StringIO, StringIO],
) -> None:
    out, err = quiet_rendered
    output.render_session_event(
        UsageEvent(
            used=100,
            size=1000,
            cost=acp_schema.Cost(amount=0.42, currency="USD"),
        )
    )

    output.format_stop_reason(
        "end_turn", usage={"total_tokens": 50, "input_tokens": 50}
    )

    assert out.getvalue() == ""
    err_text = err.getvalue()
    assert "[tokens] 50 tokens (input: 50)" in err_text
    assert "[context] 100 / 1,000 tokens" in err_text
    assert "[cost] $0.42 USD" in err_text
    assert not err_text.startswith("\n")
    assert "[done]" not in err_text


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["hello"], "hello\n"),
        (["hello\n"], "hello\n"),
        (["a", "b\n"], "ab\n"),
    ],
    ids=["adds-newline", "keeps-newline", "concatenates-chunks"],
)
def test_quiet_mode_flushes_assistant_text_with_single_trailing_newline(
    quiet_rendered: tuple[StringIO, StringIO],
    chunks: list[str],
    expected: str,
) -> None:
    out, _err = quiet_rendered
    for chunk in chunks:
        output.render_session_event(MessageChunkEvent(message_id="m1", text=chunk))

    output.flush_output()

    assert out.getvalue() == expected


def test_reset_state_restores_text_mode_after_quiet(
    rendered: StringIO,
) -> None:
    output.set_output_format("quiet")
    output.render_session_event(MessageChunkEvent(message_id="m1", text="raw"))
    output.flush_output()
    assert rendered.getvalue() == "raw\n"

    output.reset_state()
    output.render_session_event(CurrentModeEvent(current_mode_id="build"))

    assert "[mode] build" in rendered.getvalue()


@pytest.mark.parametrize("invalid", ["yaml", "", "QUIET", None])
def test_set_output_format_rejects_invalid_values(invalid: Any) -> None:
    with pytest.raises(ValueError, match="Unsupported output format"):
        output.set_output_format(invalid)


def test_set_output_format_accepts_json(rendered: StringIO) -> None:
    output.set_output_format("json")
    output.render_session_event(MessageChunkEvent(message_id="m1", text="raw"))
    output.flush_output()

    assert rendered.getvalue() == ""


class _TrackingStream(StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.flush_count = 0

    def flush(self) -> None:
        self.flush_count += 1
        super().flush()


def test_emit_json_message_writes_compact_ndjson_line_and_flushes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _TrackingStream()
    monkeypatch.setattr(
        output,
        "_console",
        Console(
            file=stream,
            width=20,
            force_terminal=True,
            color_system="standard",
            highlight=False,
        ),
    )
    flushes_before = stream.flush_count

    output.emit_json_message(
        {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"text": "héllo ✓", "items": [1, 2]},
        }
    )

    assert stream.getvalue() == (
        '{"jsonrpc":"2.0","method":"session/update",'
        '"params":{"text":"héllo ✓","items":[1,2]}}\n'
    )
    assert "\x1b" not in stream.getvalue()
    assert stream.flush_count == flushes_before + 1


def test_json_mode_suppresses_stdout_and_reports_usage_on_stderr(
    json_rendered: tuple[StringIO, StringIO],
) -> None:
    out, err = json_rendered
    output.render_session_event(ThoughtChunkEvent(message_id="t", text="thinking"))
    output.render_session_event(CurrentModeEvent(current_mode_id="build"))
    output.render_session_event(ModelConfigEvent(model="gpt-5"))
    output.render_session_event(
        ConfigOptionsEvent(options=(("thought_level", "high"),))
    )
    output.render_session_event(
        CompactionUpdateEvent(compaction_id="c", status="in_progress")
    )
    output.render_session_event(
        CompactionSummaryChunkEvent(compaction_id="c", text="summary")
    )
    output.render_session_event(
        ToolCallStartEvent(
            tool_call_id="tc",
            title="Run shell",
            kind="execute",
            status="pending",
            name="bash",
            raw_input=None,
        )
    )
    output.render_session_event(
        PlanEvent(
            entries=(
                acp_schema.PlanEntry(content="step", priority="high", status="pending"),
            )
        )
    )
    output.display_initial_session_info(
        acp_schema.NewSessionResponse(
            session_id="s",
            modes=acp_schema.SessionModeState(
                current_mode_id="build",
                available_modes=[acp_schema.SessionMode(id="build", name="Build")],
            ),
            config_options=[
                acp_schema.SessionConfigOptionSelect(
                    id="model",
                    name="Model",
                    current_value="gpt-5",
                    options=[
                        acp_schema.SessionConfigSelectOption(
                            value="gpt-5", name="GPT-5"
                        )
                    ],
                )
            ],
        )
    )
    output.render_session_event(
        UsageEvent(
            used=100,
            size=1000,
            cost=acp_schema.Cost(amount=0.42, currency="USD"),
        )
    )
    output.render_session_event(
        MessageChunkEvent(message_id="m1", text="**bold** [red]raw[/red] ")
    )
    output.flush_output()

    assert out.getvalue() == ""

    output.format_stop_reason("end_turn", usage={"total_tokens": 42})

    assert out.getvalue() == ""
    assert "[tokens] 42 tokens" in err.getvalue()
    assert "[context] 100 / 1,000 tokens" in err.getvalue()
    assert "[cost] $0.42 USD" in err.getvalue()
    assert "[done]" not in err.getvalue()
    for label in (
        "[thinking]",
        "[tool]",
        "[mode]",
        "[model]",
        "[config]",
        "[plan]",
        "[compaction]",
    ):
        assert label not in out.getvalue()


def test_json_strict_suppresses_usage_and_clears_state(
    json_rendered: tuple[StringIO, StringIO],
) -> None:
    out, err = json_rendered
    output.reset_state(output_format="json", json_strict=True)
    output.render_session_event(
        UsageEvent(
            used=100,
            size=1000,
            cost=acp_schema.Cost(amount=0.42, currency="USD"),
        )
    )
    output.render_session_event(MessageChunkEvent(message_id="m1", text="secret"))

    output.format_stop_reason("end_turn", usage={"total_tokens": 42})

    assert out.getvalue() == ""
    assert err.getvalue() == ""

    output.set_output_format("quiet")
    output.format_stop_reason("end_turn")

    assert err.getvalue() == ""


def test_reset_state_resets_json_strict(
    json_rendered: tuple[StringIO, StringIO],
) -> None:
    out, err = json_rendered
    output.reset_state(output_format="json", json_strict=True)
    output.reset_state(output_format="json")

    output.format_stop_reason("end_turn", usage={"total_tokens": 7})

    assert out.getvalue() == ""
    assert "[tokens] 7 tokens" in err.getvalue()


def test_format_stop_reason_renders_tokens(rendered: StringIO) -> None:
    output.format_stop_reason(
        "end_turn",
        usage={
            "total_tokens": 150,
            "input_tokens": 100,
            "output_tokens": 40,
            "thought_tokens": 10,
        },
    )

    text = rendered.getvalue()
    assert "[tokens] 150 tokens (input: 100, output: 40, thought: 10)" in text
    assert "[done] end_turn" in text


def test_format_stop_reason_derives_total_from_breakdown(rendered: StringIO) -> None:
    output.format_stop_reason(
        "end_turn",
        usage={"input_tokens": 100, "output_tokens": 40, "thought_tokens": 10},
    )

    assert "[tokens] 150 tokens (input: 100, output: 40, thought: 10)" in (
        rendered.getvalue()
    )


def test_format_stop_reason_renders_all_usage_types(rendered: StringIO) -> None:
    output.format_session_update(
        "session",
        acp_schema.UsageUpdate(
            used=100,
            size=1000,
            cost=acp_schema.Cost(amount=0.42, currency="USD"),
        ),
    )

    output.format_stop_reason("end_turn", usage={"total_tokens": 50})

    text = rendered.getvalue()
    assert (
        text.index("[tokens]")
        < text.index("[context]")
        < text.index("[cost]")
        < text.index("[done]")
    )
    assert "[context] 100 / 1,000 tokens" in text
    assert "[cost] $0.42 USD" in text


def test_print_usage_resets_cached_usage(rendered: StringIO) -> None:
    output._state._usage = {"used": 100, "size": 1000}

    output._print_usage()

    assert output._state._usage is None

    rendered.seek(0)
    rendered.truncate(0)
    output._print_usage()

    assert "[context]" not in rendered.getvalue()


@pytest.mark.parametrize(
    "bad",
    [True, False, "150", -1, float("nan"), float("inf"), float("-inf"), 1.5, None],
)
def test_format_stop_reason_ignores_malformed_tokens(
    rendered: StringIO, bad: Any
) -> None:
    output.format_stop_reason(
        "end_turn",
        usage={
            "total_tokens": bad,
            "input_tokens": bad,
            "output_tokens": bad,
            "thought_tokens": bad,
        },
    )

    text = rendered.getvalue()
    assert "[tokens]" not in text
    assert "[done] end_turn" in text


@pytest.mark.parametrize("event_type", ["tool_call", "tool_call_update"])
def test_format_session_update_tool_call_name(
    rendered: StringIO, event_type: str
) -> None:
    if event_type == "tool_call":
        update = acp_schema.ToolCallStart(
            tool_call_id="tc-1",
            title="Run shell",
            name="bash",
            kind="execute",
            status="in_progress",
        )
    else:
        update = acp_schema.ToolCallProgress(
            tool_call_id="tc-1",
            title="Run shell",
            name="bash",
            kind="execute",
            status="in_progress",
        )
    output.format_session_update("session", update)

    text = rendered.getvalue()
    assert "Run shell" in text
    assert "[bash]" in text


@pytest.mark.parametrize("name", [None, ""])
@pytest.mark.parametrize("event_type", ["tool_call", "tool_call_update"])
def test_format_session_update_tool_call_omits_empty_name(
    rendered: StringIO, event_type: str, name: str | None
) -> None:
    if event_type == "tool_call":
        update = acp_schema.ToolCallStart(
            tool_call_id="tc-1",
            title="Run shell",
            name=name,
            kind="execute",
            status="in_progress",
        )
    else:
        update = acp_schema.ToolCallProgress(
            tool_call_id="tc-1",
            title="Run shell",
            name=name,
            kind="execute",
            status="in_progress",
        )
    output.format_session_update("session", update)

    text = rendered.getvalue()
    assert "Run shell" in text
    assert "[]" not in text
    assert "[None]" not in text


@pytest.mark.parametrize("event_type", ["tool_call", "tool_call_update"])
def test_format_session_update_escapes_tool_call_markup(
    rendered: StringIO, event_type: str
) -> None:
    if event_type == "tool_call":
        update = acp_schema.ToolCallStart(
            tool_call_id="tc-1",
            title="Run [red]shell[/red]",
            name="[bold]bash[/bold]",
            kind="execute",
            status="in_progress",
        )
    else:
        update = acp_schema.ToolCallProgress(
            tool_call_id="tc-1",
            title="Run [red]shell[/red]",
            name="[bold]bash[/bold]",
            kind="execute",
            status="in_progress",
        )
    output.format_session_update("session", update)

    text = rendered.getvalue()
    assert "Run [red]shell[/red]" in text
    assert "[bold]bash[/bold]" in text


def _start_event(
    tool_call_id: str, title: str, kind: str | None, status: str = "pending"
) -> ToolCallStartEvent:
    return ToolCallStartEvent(
        tool_call_id=tool_call_id,
        title=title,
        kind=kind,
        status=status,
        name=None,
        raw_input=None,
    )


def _progress_event(
    tool_call_id: str,
    *,
    title: str | None = None,
    kind: str | None = None,
    status: str | None = "completed",
    content_text: str | None = "raw output",
    content_stats: ContentStats | None = None,
) -> ToolCallProgressEvent:
    return ToolCallProgressEvent(
        tool_call_id=tool_call_id,
        title=title,
        kind=kind,
        status=status,
        name=None,
        content_text=content_text,
        raw_input=None,
        raw_output=None,
        diff_operations=(),
        content_stats=content_stats,
    )


def test_suppress_reads_masks_read_like_progress_with_start_metadata(
    rendered: StringIO,
) -> None:
    output.reset_state(suppress_reads=True)
    output.render_session_event(_start_event("tc-1", "Read pyproject.toml", "read"))
    output.render_session_event(
        _progress_event(
            "tc-1",
            content_text="secret file contents",
            content_stats=ContentStats(line_count=248, byte_size=8602),
        )
    )

    text = rendered.getvalue()
    assert "secret file contents" not in text
    assert "[read] Read pyproject.toml (completed)" in text
    assert "  [read output suppressed: 248 lines, 8.4 KB]" in text


def test_suppress_reads_resolves_interleaved_calls_and_leaves_non_read_unmasked(
    rendered: StringIO,
) -> None:
    output.reset_state(suppress_reads=True)
    output.render_session_event(_start_event("tc-read", "Read a.py", "read"))
    output.render_session_event(_start_event("tc-run", "Run shell", "execute"))
    output.render_session_event(
        _progress_event(
            "tc-read",
            content_text="raw read body",
            content_stats=ContentStats(line_count=1, byte_size=512),
        )
    )
    output.render_session_event(
        _progress_event("tc-run", content_text="command output")
    )

    text = rendered.getvalue()
    assert "raw read body" not in text
    assert "[read] Read a.py (completed)" in text
    assert "  [read output suppressed: 1 line, 512 B]" in text
    assert "[execute] Run shell (completed)" in text
    assert "  command output" in text


def test_suppress_reads_uses_title_heuristic_for_other_kind(rendered: StringIO) -> None:
    output.reset_state(suppress_reads=True)
    output.render_session_event(
        _progress_event("tc-1", title="Read src/app.py", kind="other")
    )

    text = rendered.getvalue()
    assert "raw output" not in text
    assert "  [read output suppressed: 1 line, 10 B]" in text


@pytest.mark.parametrize(
    ("stats", "expected"),
    [
        (ContentStats(line_count=1, byte_size=512), "1 line, 512 B"),
        (ContentStats(line_count=2, byte_size=1024), "2 lines, 1.0 KB"),
        (ContentStats(line_count=3, byte_size=1024 * 1024), "3 lines, 1.0 MB"),
        (ContentStats(line_count=0, byte_size=0), "0 lines, 0 B"),
    ],
    ids=["bytes-singular", "kilobytes", "megabytes", "zero"],
)
def test_suppress_reads_formats_line_and_size_units(
    rendered: StringIO, stats: ContentStats, expected: str
) -> None:
    output.reset_state(suppress_reads=True)
    output.render_session_event(
        _progress_event("tc-1", title="Read file", kind="read", content_stats=stats)
    )

    assert f"  [read output suppressed: {expected}]" in rendered.getvalue()


def test_suppress_reads_falls_back_to_measuring_content_text(
    rendered: StringIO,
) -> None:
    output.reset_state(suppress_reads=True)
    content_text = "one\n" + "é" * 600
    output.render_session_event(
        _progress_event(
            "tc-1",
            title="Read file",
            kind="read",
            content_text=content_text,
            content_stats=None,
        )
    )

    assert "  [read output suppressed: 2 lines, 1.2 KB]" in rendered.getvalue()


def test_suppress_reads_fallback_handles_lone_surrogates(
    rendered: StringIO,
) -> None:
    output.reset_state(suppress_reads=True)
    output.render_session_event(
        _progress_event(
            "tc-1",
            title="Read file",
            kind="read",
            content_text="a\ud800b",
            content_stats=None,
        )
    )

    assert "  [read output suppressed: 1 line, 5 B]" in rendered.getvalue()


def test_suppress_reads_is_noop_in_quiet_mode(
    quiet_rendered: tuple[StringIO, StringIO],
) -> None:
    out, err = quiet_rendered
    output.reset_state(output_format="quiet", suppress_reads=True)
    output.render_session_event(_start_event("tc-1", "Read file", "read"))
    output.render_session_event(
        _progress_event(
            "tc-1",
            content_text="raw output",
            content_stats=ContentStats(line_count=1, byte_size=10),
        )
    )

    assert out.getvalue() == ""
    assert err.getvalue() == ""


def test_reset_state_resets_suppress_reads(rendered: StringIO) -> None:
    output.reset_state(suppress_reads=True)
    output.render_session_event(_start_event("tc-1", "Read file", "read"))
    output.reset_state()

    assert output._state.suppress_reads is False
    assert output._state._tool_calls == {}


def test_format_session_update_reads_current_mode_from_canonical_field(
    rendered: StringIO,
) -> None:
    output.format_session_update(
        "session", acp_schema.CurrentModeUpdate(current_mode_id="build")
    )

    assert "[mode] build" in rendered.getvalue()


def test_format_session_update_reads_model_config_option(
    rendered: StringIO,
) -> None:
    output.format_session_update(
        "session",
        acp_schema.ConfigOptionUpdate(
            config_options=[
                acp_schema.SessionConfigOptionSelect(
                    id="model",
                    name="Model",
                    current_value="gpt-5",
                    options=[
                        acp_schema.SessionConfigSelectOption(
                            value="gpt-5", name="GPT-5"
                        )
                    ],
                )
            ]
        ),
    )

    assert "[model] gpt-5" in rendered.getvalue()


def test_format_session_update_renders_terminal_content(rendered: StringIO) -> None:
    output.format_session_update(
        "session",
        acp_schema.ToolCallProgress(
            tool_call_id="tc-1",
            content=[acp_schema.TerminalToolCallContent(terminal_id="term-1")],
        ),
    )

    assert "[terminal term-1]" in rendered.getvalue()


def test_display_initial_session_info_reads_modes_and_config_options(
    rendered: StringIO,
) -> None:
    response = acp_schema.NewSessionResponse(
        session_id="session-1",
        modes=acp_schema.SessionModeState(
            current_mode_id="build",
            available_modes=[acp_schema.SessionMode(id="build", name="Build")],
        ),
        config_options=[
            acp_schema.SessionConfigOptionSelect(
                id="model",
                name="Model",
                current_value="gpt-5",
                options=[
                    acp_schema.SessionConfigSelectOption(value="gpt-5", name="GPT-5")
                ],
            )
        ],
    )

    output.display_initial_session_info(response)

    text = rendered.getvalue()
    assert "[mode] build" in text
    assert "[model] gpt-5" in text


def test_display_initial_session_info_reads_field_meta_model_fallback(
    rendered: StringIO,
) -> None:
    response = acp_schema.NewSessionResponse(
        session_id="session-1",
        field_meta={"opencode": {"modelId": "opencode-default"}},
    )

    output.display_initial_session_info(response)

    assert "[model] opencode-default" in rendered.getvalue()


def test_display_initial_session_info_escapes_rich_markup(rendered: StringIO) -> None:
    response = acp_schema.NewSessionResponse(
        session_id="session-1",
        modes=acp_schema.SessionModeState(
            current_mode_id="[red]build[/red]",
            available_modes=[
                acp_schema.SessionMode(id="[red]build[/red]", name="Build")
            ],
        ),
        field_meta={"opencode": {"modelId": "gpt-5[beta]"}},
    )

    output.display_initial_session_info(response)

    text = rendered.getvalue()
    assert "[mode] [red]build[/red]" in text
    assert "[model] gpt-5[beta]" in text


def test_format_stop_reason_ignores_only_malformed_tokens(rendered: StringIO) -> None:
    output.format_stop_reason(
        "end_turn",
        usage={
            "total_tokens": float("nan"),
            "input_tokens": 100,
            "output_tokens": "40",
            "thought_tokens": -10,
        },
    )

    assert "[tokens] 100 tokens (input: 100)" in rendered.getvalue()


def test_reset_state_clears_all_display_state() -> None:
    state = output._state
    state.msg_id = "msg-1"
    state.update_type = "agent_thought_chunk"
    state.in_stream = True
    state.tool_kind = "execute"
    state._md_buffer = {"msg-1": ["buffered"]}
    state._last_md_msg_id = "msg-1"
    state._usage = {"used": 1}
    state._displayed_model = "gpt-5"
    state._displayed_mode = "build"
    state._displayed_config = {"thought_level": "medium"}

    output.reset_state()

    assert state.msg_id is None
    assert state.update_type is None
    assert state.in_stream is False
    assert state.tool_kind is None
    assert state._md_buffer == {}
    assert state._last_md_msg_id is None
    assert state._usage is None
    assert state._displayed_model is None
    assert state._displayed_mode is None
    assert state._displayed_config == {}


def test_current_mode_dedupes_and_tracks_value_changes(rendered: StringIO) -> None:
    output.render_session_event(CurrentModeEvent(current_mode_id="build"))
    output.render_session_event(CurrentModeEvent(current_mode_id="build"))
    assert rendered.getvalue().count("[mode] build") == 1

    output.render_session_event(CurrentModeEvent(current_mode_id="plan"))
    output.render_session_event(CurrentModeEvent(current_mode_id="build"))

    text = rendered.getvalue()
    assert text.count("[mode] build") == 2
    assert text.count("[mode] plan") == 1
    assert text.index("[mode] plan") < text.rindex("[mode] build")


def test_model_config_dedupes_and_tracks_value_changes(rendered: StringIO) -> None:
    output.render_session_event(ModelConfigEvent(model="gpt-5"))
    output.render_session_event(ModelConfigEvent(model="gpt-5"))
    assert rendered.getvalue().count("[model] gpt-5") == 1

    output.render_session_event(ModelConfigEvent(model="claude-sonnet"))
    output.render_session_event(ModelConfigEvent(model="gpt-5"))

    text = rendered.getvalue()
    assert text.count("[model] gpt-5") == 2
    assert text.count("[model] claude-sonnet") == 1
    assert text.index("[model] claude-sonnet") < text.rindex("[model] gpt-5")


@pytest.mark.parametrize(
    "event",
    [
        CurrentModeEvent(current_mode_id=None),
        CurrentModeEvent(current_mode_id=""),
        ModelConfigEvent(model=None),
        ModelConfigEvent(model=""),
    ],
)
def test_empty_mode_or_model_is_not_displayed(
    rendered: StringIO, event: CurrentModeEvent | ModelConfigEvent
) -> None:
    output.render_session_event(event)

    assert rendered.getvalue() == ""


def test_display_initial_session_info_prefers_config_model_over_field_meta(
    rendered: StringIO,
) -> None:
    response = acp_schema.NewSessionResponse(
        session_id="session-1",
        config_options=[
            acp_schema.SessionConfigOptionSelect(
                id="model",
                name="Model",
                current_value="gpt-5",
                options=[
                    acp_schema.SessionConfigSelectOption(value="gpt-5", name="GPT-5")
                ],
            )
        ],
        field_meta={"opencode": {"modelId": "fallback"}},
    )

    output.display_initial_session_info(response)

    text = rendered.getvalue()
    assert text.count("[model] gpt-5") == 1
    assert "fallback" not in text


def test_thought_chunk_flushes_buffered_markdown_first(rendered: StringIO) -> None:
    output.render_session_event(MessageChunkEvent(message_id="m1", text="hello"))
    output.render_session_event(ThoughtChunkEvent(message_id="m2", text="hmm"))

    text = rendered.getvalue()
    assert text.index("hello") < text.index("[thinking] hmm")


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        (CurrentModeEvent(current_mode_id="plan"), "[mode] plan"),
        (ModelConfigEvent(model="gpt-5"), "[model] gpt-5"),
    ],
)
def test_changed_status_flushes_active_thought_stream(
    rendered: StringIO, event: CurrentModeEvent | ModelConfigEvent, expected: str
) -> None:
    output.render_session_event(ThoughtChunkEvent(message_id="m1", text="hmm"))
    output.render_session_event(event)

    text = rendered.getvalue()
    assert text.index("hmm\n") < text.index(expected)


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        (CurrentModeEvent(current_mode_id="plan"), "[mode] plan"),
        (ModelConfigEvent(model="gpt-5"), "[model] gpt-5"),
    ],
)
def test_changed_status_flushes_buffered_message_markdown(
    rendered: StringIO, event: CurrentModeEvent | ModelConfigEvent, expected: str
) -> None:
    output.render_session_event(MessageChunkEvent(message_id="m1", text="hello"))
    output.render_session_event(event)

    text = rendered.getvalue()
    assert text.index("hello") < text.index(expected)


def test_thought_chunk_does_not_parse_rich_markup(rendered: StringIO) -> None:
    output.render_session_event(
        ThoughtChunkEvent(message_id="m1", text="check [/{style}] ")
    )
    output.render_session_event(
        ThoughtChunkEvent(message_id="m1", text="and [red]raw[/red]")
    )

    text = rendered.getvalue()
    assert "[thinking] check [/{style}] and [red]raw[/red]" in text


def test_plan_event_escapes_content_markup_and_handles_unknown_status(
    rendered: StringIO,
) -> None:
    from acpterm.session_events import PlanEvent

    entries = (
        acp_schema.PlanEntry(
            content="Fix [/{style}] and [bold]tag[/bold]",
            priority="high",
            status="in_progress",
        ),
        acp_schema.PlanEntry.model_construct(
            content="Fallback status [red]item[/red]",
            priority="low",
            status="unknown",
        ),
    )

    output.render_session_event(PlanEvent(entries=entries))

    text = rendered.getvalue()
    assert "Fix [/{style}] and [bold]tag[/bold]" in text
    assert "Fallback status [red]item[/red]" in text


def test_config_options_event_renders_non_model_and_boolean_values(
    rendered: StringIO,
) -> None:
    output.render_session_event(
        ConfigOptionsEvent(
            options=(("thought_level", "medium"), ("auto_approve", True))
        )
    )
    output.render_session_event(ConfigOptionsEvent(options=(("auto_approve", False),)))

    text = rendered.getvalue()
    assert "[config] thought_level=medium" in text
    assert "[config] auto_approve=true" in text
    assert "[config] auto_approve=false" in text
    assert "[model]" not in text


def test_config_options_event_dedupes_unchanged_values(rendered: StringIO) -> None:
    output.render_session_event(
        ConfigOptionsEvent(options=(("thought_level", "medium"),))
    )
    output.render_session_event(
        ConfigOptionsEvent(options=(("thought_level", "medium"),))
    )
    assert rendered.getvalue().count("[config] thought_level=medium") == 1

    output.render_session_event(
        ConfigOptionsEvent(options=(("thought_level", "high"),))
    )
    output.render_session_event(
        ConfigOptionsEvent(options=(("thought_level", "medium"),))
    )

    text = rendered.getvalue()
    assert text.count("[config] thought_level=medium") == 2
    assert text.count("[config] thought_level=high") == 1


def test_config_options_event_renders_model_pair_as_model(rendered: StringIO) -> None:
    output.render_session_event(ConfigOptionsEvent(options=(("model", "gpt-5"),)))

    text = rendered.getvalue()
    assert "[model] gpt-5" in text
    assert "[config] model" not in text


def test_display_initial_session_info_seeds_non_model_config_state(
    rendered: StringIO,
) -> None:
    response = acp_schema.NewSessionResponse(
        session_id="session-1",
        config_options=[
            acp_schema.SessionConfigOptionSelect(
                id="thought_level",
                name="Thought Level",
                current_value="medium",
                options=[
                    acp_schema.SessionConfigSelectOption(value="medium", name="Medium")
                ],
            ),
            acp_schema.SessionConfigOptionBoolean(
                id="auto_approve", name="Auto Approve", current_value=False
            ),
        ],
    )

    output.display_initial_session_info(response)
    output.render_session_event(
        ConfigOptionsEvent(
            options=(("thought_level", "medium"), ("auto_approve", False))
        )
    )

    assert "[config]" not in rendered.getvalue()

    output.render_session_event(
        ConfigOptionsEvent(options=(("thought_level", "high"),))
    )

    assert "[config] thought_level=high" in rendered.getvalue()


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("in_progress", "[compaction] in_progress"),
        ("completed", "[compaction] completed"),
        ("failed", "[compaction] failed"),
        ("cancelled", "[compaction] cancelled"),
        ("unknown_status", "[compaction] unknown_status"),
    ],
)
def test_compaction_update_renders_status(
    rendered: StringIO, status: str, expected: str
) -> None:
    output.render_session_event(
        CompactionUpdateEvent(compaction_id="compact-1", status=status)
    )

    assert expected in rendered.getvalue()


def test_compaction_update_renders_escaped_error_and_indented_summary(
    rendered: StringIO,
) -> None:
    output.render_session_event(
        CompactionUpdateEvent(
            compaction_id="compact-1",
            status="failed[red]",
            summary_text="summary [bold]line[/bold]\nsecond",
            error="boom[red]",
        )
    )

    text = rendered.getvalue()
    assert "[compaction] failed[red]: boom[red]" in text
    assert "  summary [bold]line[/bold]\n  second" in text
    assert "\x1b" not in text


def test_compaction_update_flushes_buffered_markdown_first(
    rendered: StringIO,
) -> None:
    output.render_session_event(MessageChunkEvent(message_id="m1", text="hello"))
    output.render_session_event(
        CompactionUpdateEvent(compaction_id="compact-1", status="in_progress")
    )

    text = rendered.getvalue()
    assert text.index("hello") < text.index("[compaction] in_progress")


def test_compaction_summary_chunks_stream_inline_per_compaction(
    rendered: StringIO,
) -> None:
    output.render_session_event(
        CompactionSummaryChunkEvent(compaction_id="compact-1", text="Hello ")
    )
    output.render_session_event(
        CompactionSummaryChunkEvent(compaction_id="compact-1", text="world")
    )
    output.render_session_event(
        CompactionSummaryChunkEvent(compaction_id="compact-2", text="Other")
    )
    output.render_session_event(
        CompactionSummaryChunkEvent(compaction_id="compact-1", text="Again")
    )

    text = rendered.getvalue()
    assert text.count("[compaction]") == 3
    assert "[compaction] Hello world\n" in text
    assert "[compaction] Other\n" in text
    assert "[compaction] Again" in text


def test_compaction_summary_chunk_flushes_markdown_and_ignores_empty(
    rendered: StringIO,
) -> None:
    output.render_session_event(MessageChunkEvent(message_id="m1", text="markdown"))
    output.render_session_event(
        CompactionSummaryChunkEvent(compaction_id="compact-1", text="")
    )

    assert rendered.getvalue() == ""

    output.render_session_event(
        CompactionSummaryChunkEvent(compaction_id="compact-1", text="summary")
    )

    text = rendered.getvalue()
    assert text.index("markdown") < text.index("[compaction] summary")


def test_compaction_summary_chunk_does_not_parse_rich_markup(
    rendered: StringIO,
) -> None:
    output.render_session_event(
        CompactionSummaryChunkEvent(
            compaction_id="compact-1", text="[bold]literal[/bold]"
        )
    )

    assert "[compaction] [bold]literal[/bold]" in rendered.getvalue()


def test_flush_md_is_noop_in_json_mode(rendered: StringIO) -> None:
    output.reset_state(output_format="json")
    output._state.buffer_md("m1", "# should not render")

    output.flush_output()

    assert rendered.getvalue() == ""
    assert output._state._md_buffer == {}
    assert output._state._last_md_msg_id is None
