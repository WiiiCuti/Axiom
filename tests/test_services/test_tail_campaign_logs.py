"""Tests for scripts/tail_campaign_logs.py multiplexed log streaming utility."""

from scripts.tail_campaign_logs import LogStreamer


def test_line_matches_filters_trace_only():
    streamer = LogStreamer(None, trace_only=True)
    assert streamer._line_matches("2026-09-08 trace_event operation=screening_papers event=evaluated status=ok")
    assert not streamer._line_matches("2026-09-08 regular log message from worker")


def test_line_matches_filters_text_case_insensitive():
    streamer = LogStreamer(None, filter_text="job_123")
    assert streamer._line_matches("Starting job_123 in worker")
    assert streamer._line_matches("JOB_123 failed")
    assert not streamer._line_matches("job_456 succeeded")


def test_line_matches_trace_and_filter_together():
    streamer = LogStreamer(None, trace_only=True, filter_text="screening_papers")
    assert streamer._line_matches("trace_event operation=screening_papers status=ok")
    assert not streamer._line_matches("trace_event operation=other_op status=ok")
    assert not streamer._line_matches("regular log mentioning screening_papers")


def test_highlight_trace_color_and_no_color():
    streamer_colored = LogStreamer(None, no_color=False)
    highlighted = streamer_colored._highlight_trace("trace_event operation=test status=ok")
    assert "\033[" in highlighted

    streamer_plain = LogStreamer(None, no_color=True)
    plain = streamer_plain._highlight_trace("trace_event operation=test status=ok")
    assert "\033[" not in plain
    assert plain == "trace_event operation=test status=ok"


def test_highlight_attribution_audit_inconclusive():
    streamer = LogStreamer(None, no_color=False)
    line = "trace_event operation=attribution_audit audit_status=inconclusive has_attribution_risk=False"
    highlighted = streamer._highlight_trace(line)
    assert "[AUDIT INCONCLUSIVE]" in highlighted
    assert "[NO ATTRIBUTION SPIKE DETECTED]" not in highlighted


def test_show_initial_history_and_no_follow(tmp_path, capsys):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    # Create dummy worker log
    main_log = log_dir / "worker_main.log"
    main_log.write_text("line 1\nline 2\nline 3\n", encoding="utf-8")

    prog_log = log_dir / "research_program_worker.log"
    prog_log.write_text("prog 1\nprog 2\n", encoding="utf-8")

    streamer = LogStreamer(log_dir, recent_lines=2, no_color=True)
    streamer.run_tail(follow=False)

    captured = capsys.readouterr().out
    assert "line 2" in captured
    assert "line 3" in captured
    assert "line 1" not in captured  # recent_lines=2
    assert "prog 1" in captured
    assert "prog 2" in captured
    assert "[   MAIN   ]" in captured
    assert "[ PROGRAM  ]" in captured
