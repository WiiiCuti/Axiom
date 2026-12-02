"""Fake procfs and subprocesses: these tests never launch application workers."""

from types import SimpleNamespace

import pytest

from scripts import campaign_workers as control


@pytest.fixture
def manager(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    boot = proc / "sys/kernel/random/boot_id"
    boot.parent.mkdir(parents=True)
    boot.write_text("boot-test")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    monkeypatch.setattr(control, "PROC_ROOT", proc)
    return control.WorkerManager(workspace)


def fake_process(manager, pid, *, unbuffered=True, cwd=None):
    directory = control.PROC_ROOT / str(pid)
    directory.mkdir()
    args = ["python3", *(["-u"] if unbuffered else []), "-m", control.MODULES[0]]
    (directory / "cmdline").write_bytes(b"\0".join(arg.encode() for arg in args) + b"\0")
    (directory / "stat").write_text(f"{pid} (python3) " + " ".join(["S"] + ["0"] * 18 + ["12345"]))
    (directory / "cwd").symlink_to(cwd or manager.workspace, target_is_directory=True)
    return control.process_info(pid)


def test_both_python_invocations_are_recognized_and_other_workspace_is_excluded(manager, tmp_path):
    fake_process(manager, 100, unbuffered=True)
    fake_process(manager, 101, unbuffered=False)
    other = tmp_path / "other_checkout"
    other.mkdir()
    fake_process(manager, 102, cwd=other)
    with manager.locked():
        assert {p["pid"] for p in manager.matching(control.MODULES[0])} == {100, 101}


def test_start_does_not_duplicate_previously_unmanaged_worker(manager, monkeypatch):
    original = fake_process(manager, 100)
    monkeypatch.setattr(control.subprocess, "Popen", lambda *a, **k: pytest.fail("Duplicate worker launch"))
    with manager.locked():
        manager.start(control.MODULES[0])
        manager.start(control.MODULES[0])
        assert manager.matching(control.MODULES[0]) == [original]
        assert manager.record_path(control.MODULES[0]).exists()


def test_pid_reuse_between_scan_and_signal_never_signals_the_replacement(manager, monkeypatch):
    original = fake_process(manager, 100)
    monkeypatch.setattr(control.os, "pidfd_open", lambda pid: 42, raising=False)
    closed = []
    monkeypatch.setattr(control.os, "close", closed.append)
    monkeypatch.setattr(control, "process_info", lambda pid: original | {"start_ticks": "99999"})
    monkeypatch.setattr(
        control.signal, "pidfd_send_signal", lambda *a: pytest.fail("Signalled reused PID"), raising=False
    )
    assert manager.terminate(original) is True
    assert closed == [42]


def test_stop_timeout_keeps_pid_record_and_does_not_report_success(manager, monkeypatch, capsys):
    original = fake_process(manager, 100)
    monkeypatch.setattr(manager, "terminate", lambda info: False)
    with manager.locked():
        with pytest.raises(RuntimeError, match="still alive"):
            manager.stop(control.MODULES[0])
        assert manager.record_path(control.MODULES[0]).exists()
    assert "Stopped" not in capsys.readouterr().out
    assert original["pid"] == 100


def test_dead_pid_record_is_removed_without_signalling(manager, monkeypatch):
    monkeypatch.setattr(manager, "terminate", lambda info: pytest.fail("Attempted to signal a dead worker"))
    with manager.locked():
        path = manager.record_path(control.MODULES[0])
        path.write_text('{"pid": 999, "module": "src.worker_main", "start_ticks": "old"}')
        manager.stop(control.MODULES[0])
        assert not path.exists()


def test_immediate_start_failure_is_not_reported_as_success(manager, monkeypatch):
    monkeypatch.setattr(control.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=100, poll=lambda: 1))
    monkeypatch.setattr(control.time, "sleep", lambda seconds: None)
    with manager.locked():
        with pytest.raises(RuntimeError, match="Failed to start"):
            manager.start(control.MODULES[0])
        assert not manager.record_path(control.MODULES[0]).exists()
