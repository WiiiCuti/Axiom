"""Linux host worker control, scoped to this checkout. Never imports the application."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

if not hasattr(os, "pidfd_open"):
    import ctypes

    _libc = ctypes.CDLL(None)

    def _pidfd_open(pid: int, flags: int = 0) -> int:
        fd = _libc.syscall(434, pid, flags)
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return fd

    os.pidfd_open = _pidfd_open

MODULES = ("src.worker_main", "src.workers.research_program_worker", "src.workers.experiment_worker")
PROC_ROOT = Path("/proc")


def process_info(pid):
    """Use argv boundaries and process birth identity, not a broad command regex."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    path = PROC_ROOT / str(pid)
    try:
        args = path.joinpath("cmdline").read_bytes().split(b"\0")
        args = [arg.decode(errors="replace") for arg in args if arg]
        if "-m" not in args:
            return None
        index = args.index("-m")
        if index + 1 >= len(args) or args[index + 1] not in MODULES:
            return None
        fields = path.joinpath("stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {
            "pid": pid,
            "module": args[index + 1],
            "start_ticks": fields[19],
            "cwd": str(path.joinpath("cwd").resolve(strict=True)),
            "boot_id": (PROC_ROOT / "sys/kernel/random/boot_id").read_text().strip(),
        }
    except (OSError, ValueError, IndexError):
        return None


class WorkerManager:
    def __init__(self, workspace):
        self.workspace = Path(workspace).resolve()
        self.log_dir = self.workspace / "logs"
        self.state_dir = self.log_dir / "campaign_workers"

    @contextmanager
    def locked(self):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with (self.state_dir / "manager.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def record_path(self, module):
        return self.state_dir / f"{module.rsplit('.', 1)[-1]}.pid.json"

    def remember(self, info):
        target = self.record_path(info["module"])
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(info) + "\n")
        temporary.replace(target)

    def matching(self, module):
        matches = {}
        record = self.record_path(module)
        if record.exists():
            try:
                saved = json.loads(record.read_text())
                actual = process_info(saved["pid"])
                if actual == saved and actual["module"] == module and actual["cwd"] == str(self.workspace):
                    matches[actual["pid"]] = actual
            except (ValueError, KeyError, TypeError, OSError):
                pass
        # Recognize workers from the previous scripts, with or without -u.
        # Other workspaces and containers are outside this scope.
        for path in PROC_ROOT.iterdir():
            if path.name.isdigit():
                info = process_info(int(path.name))
                if info and info["module"] == module and info["cwd"] == str(self.workspace):
                    matches[info["pid"]] = info
        return list(matches.values())

    def start(self, module):
        existing = self.matching(module)
        if existing:
            self.remember(existing[0])
            print(f"Already running {module}: {[p['pid'] for p in existing]}")
            return
        with (self.log_dir / f"{module.rsplit('.', 1)[-1]}.log").open("ab") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", "-m", module],
                cwd=self.workspace,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        # Immediate startup failure detection, not a backend readiness check.
        time.sleep(0.5)
        info = process_info(child.pid)
        if child.poll() is not None or not info or info["cwd"] != str(self.workspace) or info["module"] != module:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)
            raise RuntimeError(f"Failed to start {module}; inspect its log")
        self.remember(info)
        print(f"Started {module}: PID {child.pid}")

    def terminate(self, info, timeout=15):
        # Pin before checking identity again: a recycled PID cannot receive a
        # signal meant for a worker that just exited.
        try:
            descriptor = os.pidfd_open(info["pid"])
        except ProcessLookupError:
            return True
        try:
            if process_info(info["pid"]) != info:
                return True
            try:
                signal.pidfd_send_signal(descriptor, signal.SIGTERM)
            except ProcessLookupError:
                return True
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if process_info(info["pid"]) != info:
                    return True
                time.sleep(0.1)
            return False
        finally:
            os.close(descriptor)

    def stop(self, module):
        for info in self.matching(module):
            if not self.terminate(info):
                self.remember(info)
                raise RuntimeError(f"{module} PID {info['pid']} is still alive after SIGTERM; not claiming it stopped")
        remaining = self.matching(module)
        if remaining:
            raise RuntimeError(f"Workers still visible for {module}: {[p['pid'] for p in remaining]}")
        self.record_path(module).unlink(missing_ok=True)
        print(f"Stopped {module} in {self.workspace}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "stop", "status"))
    args = parser.parse_args()
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        parser.error("Linux with pidfd support is required")
    manager = WorkerManager(Path(__file__).resolve().parents[1])
    failures = []
    with manager.locked():
        for module in MODULES:
            try:
                if args.action == "status":
                    print(f"{module}: {[p['pid'] for p in manager.matching(module)]}")
                else:
                    getattr(manager, args.action)(module)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                failures.append(str(exc))
                print(str(exc), file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
