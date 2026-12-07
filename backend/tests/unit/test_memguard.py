"""Unit tests for scripts/memguard.py resource watchdog."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MEMGUARD = PROJECT_ROOT / "scripts" / "memguard.py"


def test_memguard_passes_normal_command() -> None:
    res = subprocess.run(
        [
            sys.executable,
            str(MEMGUARD),
            "--min-start-avail-gb",
            "0.01",
            "--min-avail-gb",
            "0.01",
            "--max-rss-gb",
            "4.0",
            "--",
            sys.executable,
            "-c",
            "print('memguard-ok')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "memguard-ok" in res.stdout
    assert "[MEMGUARD]" in res.stderr


def test_memguard_refuses_when_mem_available_too_low() -> None:
    res = subprocess.run(
        [
            sys.executable,
            str(MEMGUARD),
            "--min-start-avail-gb",
            "99999.0",
            "--",
            sys.executable,
            "-c",
            "print('should-not-run')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert "should-not-run" not in res.stdout
    assert "Refusing to start" in res.stderr


def test_memguard_kills_rss_exceeding_tree() -> None:
    res = subprocess.run(
        [
            sys.executable,
            str(MEMGUARD),
            "--min-start-avail-gb",
            "0.01",
            "--min-avail-gb",
            "0.01",
            "--max-rss-gb",
            "0.05",
            "--interval",
            "0.2",
            "--",
            sys.executable,
            "-c",
            "import time; b = bytearray(120 * 1024 * 1024); b[0] = 1; b[-1] = 1; time.sleep(5)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 137
    assert "Killed process tree" in res.stderr
