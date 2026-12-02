"""Multiplexed live log viewer for Axiom campaign workers and monitor.

Tails and colorizes:
  - logs/worker_main.log               [MAIN] (cyan)
  - logs/research_program_worker.log  [PROGRAM] (magenta)
  - logs/experiment_worker.log        [EXPERIMENT] (yellow)
  - logs/campaign_monitor.log         [MONITOR] (green)

Supports:
  --trace-only: Show only structured lifecycle trace_event records.
  --filter <text>: Filter log lines matching keyword or ID.
  --lines <N> (-n): Number of recent lines to display on startup (default 10).
  --no-follow: Dump recent history and exit.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# ANSI colors
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
MAGENTA = "\033[35m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
RED = "\033[31m"

SOURCES: list[tuple[str, str, str]] = [
    ("worker_main.log", "MAIN", CYAN),
    ("research_program_worker.log", "PROGRAM", MAGENTA),
    ("experiment_worker.log", "EXPERIMENT", YELLOW),
    ("campaign_monitor.log", "MONITOR", GREEN),
]


class LogStreamer:
    def __init__(
        self,
        log_dir: Path,
        *,
        trace_only: bool = False,
        filter_text: str | None = None,
        recent_lines: int = 10,
        no_color: bool = False,
    ):
        self.log_dir = log_dir
        self.trace_only = trace_only
        self.filter_text = filter_text.lower() if filter_text else None
        self.recent_lines = recent_lines
        self.no_color = no_color
        self.file_handles: dict[str, tuple[any, int]] = {}  # filename -> (handle, last_inode)

    def _format_prefix(self, tag: str, color: str) -> str:
        if self.no_color:
            return f"[{tag:^10}] "
        return f"{color}{BOLD}[{tag:^10}]{RESET} "

    def _line_matches(self, line: str) -> bool:
        if self.trace_only and "trace_event" not in line:
            return False
        if self.filter_text and self.filter_text not in line.lower():
            return False
        return True

    def _highlight_trace(self, line: str) -> str:
        if self.no_color:
            return line
        # Highlight trace_event markers for immediate visual scanning
        if "trace_event" in line:
            line = line.replace("trace_event", f"{BOLD}{GREEN}trace_event{RESET}")
            line = line.replace("status=ok", f"{GREEN}status=ok{RESET}")
            line = line.replace("status=error", f"{BOLD}{RED}status=error{RESET}")
            line = line.replace("status=failed", f"{BOLD}{RED}status=failed{RESET}")
            if "operation=attribution_audit" in line:
                line = line.replace("operation=attribution_audit", f"{BOLD}{YELLOW}operation=attribution_audit{RESET}")
            if "audit_status=inconclusive" in line or "risk_level=inconclusive" in line:
                line = line.replace(
                    "has_attribution_risk=False", f"{YELLOW}has_attribution_risk=False [AUDIT INCONCLUSIVE]{RESET}"
                )
            elif "has_attribution_risk=True" in line:
                line = line.replace(
                    "has_attribution_risk=True",
                    f"{BOLD}{RED}has_attribution_risk=True [ATTRIBUTION RISK: SUSPECTED CONFOUNDING]{RESET}",
                )
            elif "has_attribution_risk=False" in line:
                line = line.replace(
                    "has_attribution_risk=False",
                    f"{GREEN}has_attribution_risk=False [NO ATTRIBUTION SPIKE DETECTED]{RESET}",
                )
        if "ATTRIBUTION RISK" in line:
            line = line.replace("ATTRIBUTION RISK", f"{BOLD}{RED}ATTRIBUTION RISK{RESET}")
        return line

    def print_line(self, tag: str, color: str, raw_line: str) -> None:
        line = raw_line.rstrip("\r\n")
        if not self._line_matches(line):
            return
        formatted_prefix = self._format_prefix(tag, color)
        highlighted = self._highlight_trace(line)
        sys.stdout.write(f"{formatted_prefix}{highlighted}\n")
        sys.stdout.flush()

    def show_initial_history(self) -> None:
        if self.recent_lines <= 0:
            return
        for filename, tag, color in SOURCES:
            path = self.log_dir / filename
            if not path.exists():
                continue
            try:
                with path.open("r", encoding="utf-8", errors="replace") as f:
                    lines = f.readlines()
                    tail = lines[-self.recent_lines :] if len(lines) > self.recent_lines else lines
                    if tail:
                        sys.stdout.write(
                            f"{DIM}--- Recent {len(tail)} lines from {filename} ---{RESET}\n"
                            if not self.no_color
                            else f"--- Recent {len(tail)} lines from {filename} ---\n"
                        )
                        for line in tail:
                            self.print_line(tag, color, line)
            except OSError as exc:
                sys.stderr.write(f"Could not read {filename}: {exc}\n")

    def run_tail(self, follow: bool = True) -> None:
        self.show_initial_history()
        if not follow:
            return

        # Open files at current end
        open_files: dict[str, any] = {}
        for filename, tag, color in SOURCES:
            path = self.log_dir / filename
            if path.exists():
                try:
                    f = path.open("r", encoding="utf-8", errors="replace")
                    f.seek(0, os.SEEK_END)
                    open_files[filename] = f
                except OSError:
                    pass

        header = (
            f"👀 Tailing Axiom logs in {self.log_dir} "
            f"(trace_only={self.trace_only}, filter={self.filter_text or 'none'}) [Ctrl+C to stop]..."
        )
        sys.stdout.write(f"{BOLD}{header}{RESET}\n\n" if not self.no_color else f"{header}\n\n")
        sys.stdout.flush()

        try:
            while True:
                had_output = False
                for filename, tag, color in SOURCES:
                    path = self.log_dir / filename
                    if filename not in open_files:
                        if path.exists():
                            try:
                                f = path.open("r", encoding="utf-8", errors="replace")
                                open_files[filename] = f
                            except OSError:
                                continue
                        else:
                            continue

                    f = open_files[filename]
                    # Check if file was truncated or rotated
                    try:
                        curr_pos = f.tell()
                        size = path.stat().st_size
                        if size < curr_pos:
                            # File truncated
                            f.seek(0, os.SEEK_SET)
                    except OSError:
                        pass

                    while True:
                        line = f.readline()
                        if not line:
                            break
                        had_output = True
                        self.print_line(tag, color, line)

                if not had_output:
                    time.sleep(0.2)
        except KeyboardInterrupt:
            sys.stdout.write("\nStopped log tail.\n")
        finally:
            for f in open_files.values():
                try:
                    f.close()
                except OSError:
                    pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multiplex and tail Axiom worker and monitor logs in real-time.",
    )
    parser.add_argument(
        "--trace-only",
        action="store_true",
        help="Only display structured lifecycle trace_event lines",
    )
    parser.add_argument(
        "--filter",
        metavar="TEXT",
        help="Filter logs by keyword or correlation ID (case-insensitive)",
    )
    parser.add_argument(
        "-n",
        "--lines",
        type=int,
        default=10,
        help="Number of initial recent lines to show per log file (default: 10)",
    )
    parser.add_argument(
        "--no-follow",
        action="store_true",
        help="Output recent lines and exit without streaming",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Custom logs directory (default: workspace/logs)",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color codes",
    )

    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    log_dir = args.log_dir.resolve() if args.log_dir else (repo_root / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    streamer = LogStreamer(
        log_dir,
        trace_only=args.trace_only,
        filter_text=args.filter,
        recent_lines=args.lines,
        no_color=args.no_color,
    )
    streamer.run_tail(follow=not args.no_follow)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
