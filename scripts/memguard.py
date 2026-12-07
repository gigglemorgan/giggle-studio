#!/usr/bin/env python3
"""Process-tree RSS and host MemAvailable watchdog.

Runs a target command, checks host RAM availability before start, monitors
process-tree RSS and MemAvailable every second, and terminates the entire
process tree cleanly if safety thresholds are breached.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
from typing import NoReturn

import psutil

GIB = 1024**3


def _format_mem_summary() -> tuple[str, int]:
    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    summary = (
        f"Mem: total={vm.total / GIB:.1f}Gi used={vm.used / GIB:.1f}Gi "
        f"avail={vm.available / GIB:.1f}Gi | "
        f"Swap: used={sm.used / GIB:.1f}Gi/{sm.total / GIB:.1f}Gi"
    )
    return summary, int(vm.available)


def _tree_rss_bytes(root_pid: int) -> int:
    total = 0
    try:
        root = psutil.Process(root_pid)
        procs = [root, *root.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0

    for proc in procs:
        try:
            total += proc.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total


def _kill_process_tree(root_pid: int) -> None:
    procs: list[psutil.Process] = []
    try:
        root = psutil.Process(root_pid)
        procs = [*root.children(recursive=True), root]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

    for proc in procs:
        try:
            proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    _, alive = psutil.wait_procs(procs, timeout=2.5)
    for proc in alive:
        try:
            proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    try:
        os.killpg(root_pid, signal.SIGKILL)
    except OSError:
        pass


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run a command with process-tree RSS and MemAvailable limits.",
        add_help=True,
    )
    parser.add_argument(
        "--max-rss-gb",
        type=float,
        default=float(os.environ.get("GIGGLE_MEMGUARD_MAX_RSS_GB", "6.0")),
        help="Kill process tree if total RSS exceeds this GiB limit (default: 6.0)",
    )
    parser.add_argument(
        "--min-avail-gb",
        type=float,
        default=float(os.environ.get("GIGGLE_MEMGUARD_MIN_AVAIL_GB", "2.0")),
        help="Kill process tree if host MemAvailable drops below this GiB limit (default: 2.0)",
    )
    parser.add_argument(
        "--min-start-avail-gb",
        type=float,
        default=float(os.environ.get("GIGGLE_MEMGUARD_MIN_START_GB", "4.0")),
        help="Refuse to start if host MemAvailable is below this GiB limit (default: 4.0)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Polling interval in seconds (default: 1.0)",
    )
    parser.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Command to execute (optionally after --)",
    )
    args = parser.parse_args(argv)
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("No target command specified.")
    return args, cmd


def main() -> NoReturn:
    args, cmd = parse_args(sys.argv[1:])

    summary, avail_bytes = _format_mem_summary()
    print(
        f"[MEMGUARD] {summary} | limits: max_rss={args.max_rss_gb:.1f}GiB "
        f"min_avail={args.min_avail_gb:.1f}GiB",
        file=sys.stderr,
        flush=True,
    )

    min_start_bytes = int(args.min_start_avail_gb * GIB)
    if avail_bytes < min_start_bytes:
        print(
            f"[MEMGUARD ERROR] Refusing to start: MemAvailable={avail_bytes / GIB:.2f} GiB "
            f"< required {args.min_start_avail_gb:.2f} GiB.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(2)

    max_rss_bytes = int(args.max_rss_gb * GIB)
    min_avail_bytes = int(args.min_avail_gb * GIB)

    proc = subprocess.Popen(cmd, start_new_session=True)

    def _forward_signal(signum: int, _frame: object) -> None:
        _kill_process_tree(proc.pid)
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _forward_signal)
    signal.signal(signal.SIGTERM, _forward_signal)

    peak_rss = 0
    while True:
        rss_bytes = _tree_rss_bytes(proc.pid)
        if rss_bytes > peak_rss:
            peak_rss = rss_bytes
        avail_now = int(psutil.virtual_memory().available)

        if rss_bytes > max_rss_bytes:
            _kill_process_tree(proc.pid)
            print(
                f"[MEMGUARD ERROR] Killed process tree (pid={proc.pid}): "
                f"tree RSS {rss_bytes / GIB:.2f} GiB exceeded limit {args.max_rss_gb:.2f} GiB.",
                file=sys.stderr,
                flush=True,
            )
            sys.exit(137)

        if avail_now < min_avail_bytes:
            _kill_process_tree(proc.pid)
            print(
                f"[MEMGUARD ERROR] Killed process tree (pid={proc.pid}): "
                f"MemAvailable {avail_now / GIB:.2f} GiB dropped below {args.min_avail_gb:.2f} GiB "
                f"(tree RSS was {rss_bytes / GIB:.2f} GiB).",
                file=sys.stderr,
                flush=True,
            )
            sys.exit(137)

        try:
            rc = proc.wait(timeout=args.interval)
            print(
                f"[MEMGUARD] Completed (exit={rc}, peak_tree_rss={peak_rss / GIB:.2f} GiB).",
                file=sys.stderr,
                flush=True,
            )
            sys.exit(rc)
        except subprocess.TimeoutExpired:
            continue


if __name__ == "__main__":
    main()
