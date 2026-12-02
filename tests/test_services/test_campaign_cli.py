"""Campaign CLI: read-only monitor, database alignment, idempotency, and metrics format."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from scripts.launch_and_monitor_campaign import (
    format_experiment,
    get_program_repository,
)
from src.research_programs.datasets.gas_sensor_drift import mission
from src.research_programs.schemas import ProgramRequest


def test_repository_uses_product_database_url_when_available(monkeypatch):
    """get_program_repository must use the same DB resolution as ResearchProgramWorker."""
    from src.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "product_database_url", "postgresql://prod_db")
    monkeypatch.setattr(settings, "database_url", "postgresql://exec_db")
    repo = get_program_repository()
    assert repo.database_url == "postgresql://prod_db"
    assert repo.execution_database_url == "postgresql://exec_db"


def test_repository_falls_back_to_database_url_when_product_is_none(monkeypatch):
    from src.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "product_database_url", None)
    monkeypatch.setattr(settings, "database_url", "postgresql://only_db")
    repo = get_program_repository()
    assert repo.database_url == "postgresql://only_db"
    assert repo.execution_database_url == "postgresql://only_db"


def test_monitor_subcommand_never_calls_create(monkeypatch):
    """The monitor subcommand must be purely read-only."""
    from scripts import launch_and_monitor_campaign as cli

    create_spy = MagicMock(side_effect=AssertionError("create() must not be called"))
    get_mock = MagicMock(return_value=None)

    monkeypatch.setattr(
        cli,
        "get_program_repository",
        lambda: SimpleNamespace(
            create=create_spy,
            get=get_mock,
        ),
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.cmd_monitor(
            SimpleNamespace(
                program_id="nonexistent_test_id",
                project_id="prj_test",
                duration=0,
            )
        )
    assert exc_info.value.code == 1
    create_spy.assert_not_called()
    get_mock.assert_called_once()


def test_format_experiment_with_valid_best_round():
    exp = {
        "status": "completed",
        "result": {
            "quality_status": "valid_exploration",
            "best_round": 1,
            "rounds": [
                {
                    "round": 1,
                    "status": "valid",
                    "metrics": {"mean": 0.7000},
                    "diagnostics": {"macro_f1": {"mean": 0.6500}},
                },
                {
                    "round": 2,
                    "status": "invalid",
                    "metrics": {"mean": 0.8500},
                    "diagnostics": {"macro_f1": {"mean": 0.8000}},
                },
            ],
        },
    }
    line = format_experiment(1, exp)
    assert "Val Acc=0.7000" in line
    assert "F1=0.6500" in line
    assert "(Round 1)" in line
    # Must NOT show round 2's score as "best"
    assert "0.8500" not in line.split("Val")[0]  # round 2 may appear as [Latest]
    # Latest round should be shown separately since it differs from best
    assert "Latest Round 2" in line


def test_format_experiment_no_best_round():
    exp = {
        "result": {
            "quality_status": "valid_exploration",
            "rounds": [
                {"round": 1, "metrics": {"mean": 0.5}},
            ],
        },
    }
    line = format_experiment(1, exp)
    assert "no valid best round" in line
    # Should NOT fall back to round 1 as "best"
    assert "0.5000" not in line.split("Val")[0] or "Latest" in line


def test_format_experiment_best_round_missing_from_rounds():
    """best_round points to a round that doesn't exist in rounds list."""
    exp = {
        "result": {
            "quality_status": "valid_exploration",
            "best_round": 3,
            "rounds": [
                {"round": 1, "metrics": {"mean": 0.6}},
                {"round": 2, "metrics": {"mean": 0.7}},
            ],
        },
    }
    line = format_experiment(1, exp)
    assert "no valid best round" in line


def test_format_experiment_pending():
    exp = {"status": "running"}
    line = format_experiment(1, exp)
    assert "pending" in line.lower() or "running" in line.lower()
    assert "N/A" in line


def test_format_experiment_with_final_test():
    exp = {
        "result": {
            "quality_status": "confirmed",
            "best_round": 1,
            "rounds": [{"round": 1, "metrics": {"mean": 0.75}, "diagnostics": {"macro_f1": {"mean": 0.70}}}],
            "final_test": {"metrics": {"mean": 0.68}},
        },
    }
    line = format_experiment(1, exp)
    assert "Val Acc=0.7500" in line
    assert "Test Acc=0.6800" in line


def test_format_experiment_empty_result():
    exp = {"result": {}}
    line = format_experiment(1, exp)
    assert "no valid best round" in line


def test_monitor_loop_passes_custom_project_id(monkeypatch):
    """monitor_loop must query repo.get using the supplied project_id."""
    from scripts import launch_and_monitor_campaign as cli

    get_mock = MagicMock(return_value=None)
    monkeypatch.setattr(cli, "get_program_repository", lambda: SimpleNamespace(get=get_mock))
    monkeypatch.setattr(cli.time, "time", MagicMock(side_effect=[0, 0, 100]))

    cli.monitor_loop("prog_custom", duration_seconds=10, project_id="prj_custom")
    get_mock.assert_called_once_with("prj_custom", "prog_custom")


def test_monitor_loop_positional_args_backward_compatibility(monkeypatch):
    """Calling monitor_loop with positional duration must not treat duration as project_id."""
    from scripts import launch_and_monitor_campaign as cli

    get_mock = MagicMock(return_value=None)
    monkeypatch.setattr(cli, "get_program_repository", lambda: SimpleNamespace(get=get_mock))
    monkeypatch.setattr(cli.time, "time", MagicMock(side_effect=[0, 0, 100]))

    cli.monitor_loop("prog_default", 10)
    get_mock.assert_called_once_with(cli.PROJECT_ID, "prog_default")


def test_cmd_launch_passes_project_id_to_monitor_loop(monkeypatch):
    """cmd_launch must pass the created program's project_id to monitor_loop."""
    from scripts import launch_and_monitor_campaign as cli

    create_mock = MagicMock(return_value={"program_id": "p_created", "project_id": "prj_created", "status": "running"})
    monkeypatch.setattr(cli, "get_program_repository", lambda: SimpleNamespace(create=create_mock))

    monitor_mock = MagicMock()
    monkeypatch.setattr(cli, "monitor_loop", monitor_mock)

    cli.cmd_launch(
        SimpleNamespace(
            project_id="prj_created",
            idempotency_key="key_test",
            duration=42,
            no_monitor=False,
        )
    )
    create_mock.assert_called_once()
    monitor_mock.assert_called_once_with("p_created", duration_seconds=42, project_id="prj_created")


def test_cmd_monitor_passes_project_id_to_monitor_loop(monkeypatch):
    """cmd_monitor must pass args.project_id to monitor_loop."""
    from scripts import launch_and_monitor_campaign as cli

    get_mock = MagicMock(return_value={"program_id": "p_mon", "status": "running"})
    monkeypatch.setattr(cli, "get_program_repository", lambda: SimpleNamespace(get=get_mock))

    monitor_mock = MagicMock()
    monkeypatch.setattr(cli, "monitor_loop", monitor_mock)

    cli.cmd_monitor(
        SimpleNamespace(
            project_id="prj_custom_mon",
            program_id="p_mon",
            duration=99,
        )
    )
    get_mock.assert_called_once_with("prj_custom_mon", "p_mon")
    monitor_mock.assert_called_once_with("p_mon", duration_seconds=99, project_id="prj_custom_mon")


def test_monitor_detects_literature_retry_change_in_same_phase(monkeypatch, capsys):
    """Monitor must print an update when literature retry occurs within the same phase."""
    from scripts import launch_and_monitor_campaign as cli

    cycle_1 = {
        "number": 1,
        "question": "Sensor drift?",
        "literature_context": {"domain_terms": ["gas sensor"]},
        "literature_retries": 0,
        "review_job_id": "job_init",
    }
    cycle_2 = {
        "number": 1,
        "question": "Sensor drift?",
        "literature_context": {"domain_terms": ["gas sensor"]},
        "literature_retries": 1,
        "review_job_id": "job_retry_1",
    }

    prog_tick1 = {
        "status": "running",
        "state": {
            "phase": "literature",
            "cycles": [cycle_1],
            "usage": {"questions": 1},
            "errors": [],
            "policy_events": [],
        },
    }
    prog_tick2 = {
        "status": "running",
        "state": {
            "phase": "literature",
            "cycles": [cycle_2],
            "usage": {"questions": 1},
            "errors": [],
            "policy_events": [{"action": "literature_wait", "retry": 1}],
        },
    }

    ticks = [prog_tick1, prog_tick2, None]
    get_mock = MagicMock(side_effect=lambda prj, prog: ticks.pop(0) if ticks else None)
    monkeypatch.setattr(cli, "get_program_repository", lambda: SimpleNamespace(get=get_mock))
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    monkeypatch.setattr(cli.time, "time", MagicMock(side_effect=[0, 1, 2, 1000]))

    cli.monitor_loop("prog_test", duration_seconds=10)
    captured = capsys.readouterr().out

    assert "Review Job ID: job_init" in captured
    assert "Review Job ID: job_retry_1" in captured
    assert "Literature Retries: 1" in captured


def test_gas_mission_has_policy_fields():
    """Gas mission includes pilot policy; creating a ProgramRequest preserves them."""
    req = mission()
    assert req.literature_min_embedding_score == 0.28
    assert req.literature_required_supporting == 1
    dumped = req.model_dump(mode="json")
    assert dumped["literature_min_embedding_score"] == 0.28
    assert dumped["literature_required_supporting"] == 1


def test_mission_without_policy_is_backward_compatible():
    """Old missions without policy fields parse correctly and hash the same."""
    req = ProgramRequest(
        objective="Test objective for backward compatibility check.",
        scope="Test scope for backward compatibility.",
    )
    assert req.literature_min_embedding_score is None
    assert req.literature_required_supporting is None
    dumped = req.model_dump(mode="json")
    assert dumped["literature_min_embedding_score"] is None
    assert dumped["literature_required_supporting"] is None


def test_logger_tee_writes_to_stdout_and_file(tmp_path, capsys):
    from scripts.launch_and_monitor_campaign import LoggerTee

    log_file = tmp_path / "subdir" / "test_monitor.log"
    tee = LoggerTee(log_file)
    tee.write("Line 1: Hello test", end="\n")
    tee.write("Line 2:", "Key=Val")

    captured = capsys.readouterr().out
    assert "Line 1: Hello test" in captured
    assert "Line 2: Key=Val" in captured

    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "Line 1: Hello test\n" in content
    assert "Line 2: Key=Val\n" in content


def test_monitor_loop_with_log_file_writes_to_file(tmp_path, monkeypatch):
    from scripts import launch_and_monitor_campaign as cli

    log_file = tmp_path / "monitor.log"
    prog = {
        "program_id": "prog_log_test",
        "status": "completed",
        "state": {
            "phase": "concluded",
            "cycles": [],
            "usage": {"questions": 1},
            "errors": [],
            "stop_reason": "campaign_finished_successfully",
        },
    }
    get_mock = MagicMock(return_value=prog)
    monkeypatch.setattr(cli, "get_program_repository", lambda: SimpleNamespace(get=get_mock))
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)

    cli.monitor_loop("prog_log_test", duration_seconds=10, log_file=str(log_file))

    assert log_file.exists()
    file_content = log_file.read_text(encoding="utf-8")
    assert "Monitoring program prog_log_test" in file_content
    assert "Logging monitor output to:" in file_content
    assert "Program finished with status: completed" in file_content
    assert "Stop reason: campaign_finished_successfully" in file_content


def test_monitor_loop_renders_policy_events_timeline(monkeypatch, capsys):
    from scripts import launch_and_monitor_campaign as cli

    prog = {
        "program_id": "prog_pe_test",
        "status": "running",
        "state": {
            "phase": "literature",
            "cycles": [{"number": 1, "question": "Q1"}],
            "usage": {"questions": 1},
            "errors": [],
            "policy_events": [
                {
                    "effective": "retry_same_question",
                    "reason": "Transient literature infrastructure failure",
                    "cycle": 1,
                    "retry": 1,
                    "delay_seconds": 60,
                },
                {
                    "effective": "pivot_question",
                    "reason": "Completed review has no eligible gap",
                    "cycle": 1,
                },
            ],
        },
    }
    calls = [prog, {"program_id": "prog_pe_test", "status": "completed", "state": {"phase": "concluded"}}]
    get_mock = MagicMock(side_effect=lambda prj, prog_id: calls.pop(0) if calls else None)
    monkeypatch.setattr(cli, "get_program_repository", lambda: SimpleNamespace(get=get_mock))
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)

    cli.monitor_loop("prog_pe_test", duration_seconds=10)
    captured = capsys.readouterr().out

    assert "📜 Policy Events Timeline:" in captured
    assert (
        "retry_same_question: Transient literature infrastructure failure (cycle #1) [retry #1, delay=60s]" in captured
    )
    assert "pivot_question: Completed review has no eligible gap (cycle #1)" in captured


def test_monitor_loop_renders_screening_diagnostics(monkeypatch, capsys):
    from scripts import launch_and_monitor_campaign as cli

    prog = {
        "program_id": "prog_diag_test",
        "status": "running",
        "state": {
            "phase": "literature",
            "cycles": [
                {
                    "number": 1,
                    "question": "Gas drift sensor array analysis",
                    "literature_outcome": {
                        "outcome": "retryable_failure",
                        "blocked": "literature_did_not_complete",
                        "diagnostics": {
                            "reason": "insufficient_direct_coverage",
                            "received": 10,
                            "embedding_passed": 4,
                            "direct": 1,
                            "supporting": 0,
                            "min_embedding_score": 0.28,
                            "required_supporting": 1,
                        },
                    },
                }
            ],
            "usage": {"questions": 1},
            "errors": [],
            "policy_events": [],
        },
    }
    calls = [prog, {"program_id": "prog_diag_test", "status": "completed", "state": {"phase": "concluded"}}]
    get_mock = MagicMock(side_effect=lambda prj, prog_id: calls.pop(0) if calls else None)
    monkeypatch.setattr(cli, "get_program_repository", lambda: SimpleNamespace(get=get_mock))
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)

    cli.monitor_loop("prog_diag_test", duration_seconds=10)
    captured = capsys.readouterr().out

    assert "Literature Outcome: retryable_failure (blocked: literature_did_not_complete)" in captured
    assert "Screening Diagnostics:" in captured
    assert "Reason: insufficient_direct_coverage" in captured
    assert "10 received, 4 passed embedding threshold (min_score=0.28)" in captured
    assert "1 direct, 0 supporting (required_supporting=1)" in captured


def test_cmd_launch_propagates_log_file_to_monitor(monkeypatch):
    from scripts import launch_and_monitor_campaign as cli

    monitor_spy = MagicMock()
    monkeypatch.setattr(cli, "monitor_loop", monitor_spy)
    create_mock = MagicMock(return_value={"program_id": "p1", "project_id": "prj_gas", "status": "active"})
    monkeypatch.setattr(cli, "get_program_repository", lambda: SimpleNamespace(create=create_mock))

    cli.cmd_launch(
        SimpleNamespace(
            project_id="prj_gas",
            idempotency_key="test-key",
            duration=45,
            no_monitor=False,
            log_file="logs/my_launch.log",
        )
    )

    monitor_spy.assert_called_once_with(
        "p1",
        duration_seconds=45,
        project_id="prj_gas",
        log_file="logs/my_launch.log",
    )


def test_cmd_monitor_propagates_log_file_to_monitor(monkeypatch):
    from scripts import launch_and_monitor_campaign as cli

    monitor_spy = MagicMock()
    monkeypatch.setattr(cli, "monitor_loop", monitor_spy)
    get_mock = MagicMock(return_value={"program_id": "p1", "project_id": "prj_gas"})
    monkeypatch.setattr(cli, "get_program_repository", lambda: SimpleNamespace(get=get_mock))

    cli.cmd_monitor(
        SimpleNamespace(
            program_id="p1",
            project_id="prj_gas",
            duration=60,
            log_file="logs/my_monitor.log",
        )
    )

    monitor_spy.assert_called_once_with(
        "p1",
        duration_seconds=60,
        project_id="prj_gas",
        log_file="logs/my_monitor.log",
    )


def test_cmd_launch_with_custom_mission_file(tmp_path, monkeypatch):
    import json

    from scripts import launch_and_monitor_campaign as cli

    mission_file = tmp_path / "custom_mission.json"
    mission_file.write_text(
        json.dumps(
            {
                "objective": "Custom pilot objective for testing purposes.",
                "scope": "Custom pilot scope with standard temporal restrictions.",
                "max_questions": 3,
                "max_experiments": 6,
                "max_advisor_calls": 60,
                "max_days": 2,
                "experiments_per_question": 2,
            }
        ),
        encoding="utf-8",
    )

    create_spy = MagicMock(return_value={"program_id": "p_custom", "project_id": "prj_gas", "status": "active"})
    monkeypatch.setattr(cli, "get_program_repository", lambda: SimpleNamespace(create=create_spy))

    cli.cmd_launch(
        SimpleNamespace(
            project_id="prj_gas",
            mission_file=str(mission_file),
            idempotency_key="custom-pilot-key",
            duration=30,
            no_monitor=True,
            log_file=None,
        )
    )

    create_spy.assert_called_once()
    called_args = create_spy.call_args[0]
    assert called_args[0] == "prj_gas"
    assert called_args[1] == cli.ACTOR_ID
    req = called_args[2]
    assert req.max_questions == 3
    assert req.max_experiments == 6
    assert req.max_advisor_calls == 60
    assert req.max_days == 2
    assert req.experiments_per_question == 2
    assert called_args[3] == "custom-pilot-key"


def test_export_campaign_artifacts_preserves_multi_cycle_predictions(tmp_path, monkeypatch):
    """export_campaign_artifacts must accumulate predictions across all cycles and seeds."""
    import json

    from scripts import launch_and_monitor_campaign as cli

    mock_program = {
        "program_id": "prog_multi_cycle",
        "project_id": "prj_test",
        "status": "completed",
        "state": {
            "phase": "finished",
            "stop_reason": "budget_exhausted",
            "usage": {"questions": 2, "experiments": 2},
            "baseline_result": {
                "baseline_type": "nearest_centroid",
                "validation_metrics": {"accuracy": 0.4, "macro_f1": 0.35},
                "predictions": [0, 0, 0],
                "protocol_status": "passed",
            },
            "cycles": [
                {
                    "question": "Q1",
                    "experiments": [{"job_id": "job_c1"}],
                },
                {
                    "question": "Q2",
                    "experiments": [{"job_id": "job_c2"}],
                },
            ],
        },
    }

    mock_job1 = {
        "status": "completed",
        "state": {
            "stop_reason": "validation_target_met",
            "rounds": [
                {
                    "round": 1,
                    "code": "def fit(): pass",
                    "decision": "validation_target_met",
                    "protocol_status": "passed",
                    "metrics": {"mean": 0.65, "seed_stddev": 0.01},
                    "diagnostics": {"accuracy": {"mean": 0.65}, "macro_f1": {"mean": 0.58}},
                    "executions": [
                        {
                            "seed": 11,
                            "accuracy": 0.65,
                            "macro_f1": 0.58,
                            "protocol_status": "passed",
                            "predictions": [1, 2, 3],
                        }
                    ],
                }
            ],
        },
    }

    mock_job2 = {
        "status": "completed",
        "state": {
            "stop_reason": "validation_target_met",
            "rounds": [
                {
                    "round": 1,
                    "code": "def fit_pruned(): pass",
                    "decision": "validation_target_met",
                    "protocol_status": "passed",
                    "metrics": {"mean": 0.62, "seed_stddev": 0.02},
                    "diagnostics": {"accuracy": {"mean": 0.62}, "macro_f1": {"mean": 0.54}},
                    "executions": [
                        {
                            "seed": 11,
                            "accuracy": 0.62,
                            "macro_f1": 0.54,
                            "protocol_status": "passed",
                            "predictions": [4, 5, 6],
                        }
                    ],
                }
            ],
        },
    }

    class MockProgramRepo:
        def get(self, project_id, program_id):
            return mock_program

    class MockExpRepo:
        def get(self, project_id, job_id):
            if job_id == "job_c1":
                return mock_job1
            if job_id == "job_c2":
                return mock_job2
            return None

    monkeypatch.setattr(cli, "ProgramRepository", lambda url: MockProgramRepo())
    monkeypatch.setattr("src.experiments.repository.ExperimentRepository", lambda url: MockExpRepo())

    summary = cli.export_campaign_artifacts("prog_multi_cycle", "prj_test", tmp_path)

    assert summary["program_id"] == "prog_multi_cycle"
    assert len(summary["cycles"]) == 2

    # Check predictions.json
    pred_file = tmp_path / "predictions.json"
    assert pred_file.exists()
    preds = json.loads(pred_file.read_text(encoding="utf-8"))

    assert "baseline_nearest_centroid" in preds
    assert preds["baseline_nearest_centroid"] == [0, 0, 0]
    assert "job_c1_round1_seed11" in preds
    assert preds["job_c1_round1_seed11"] == [1, 2, 3]
    assert "job_c2_round1_seed11" in preds
    assert preds["job_c2_round1_seed11"] == [4, 5, 6]

    # Check campaign_summary.json
    summary_file = tmp_path / "campaign_summary.json"
    assert summary_file.exists()
    summary_data = json.loads(summary_file.read_text(encoding="utf-8"))
    c1_round = summary_data["cycles"][0]["experiments"][0]["rounds"][0]
    assert c1_round["round"] == 1
    assert c1_round["code"] == "def fit(): pass"
    assert len(c1_round["executions"]) == 1
