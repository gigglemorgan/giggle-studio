"""Portability, architecture dispatch, and selftest checks for M2h."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from engine.python.giggle_engine import _lib, get_runtime_arch_info
from engine.python.selftest import run_selftest

HAVE_LIB = _lib is not None


@pytest.mark.gpu
@pytest.mark.skipif(not HAVE_LIB, reason="libgiggle_engine.so not loaded")
def test_runtime_arch_info_and_force_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GIGGLE_FORCE_PATH", raising=False)
    native = get_runtime_arch_info()
    assert native["hw_cc"] >= 75
    assert native["emulated"] is False
    assert native["verification_tier"] == "hardware"
    assert native["features"]["dp4a"] is True

    monkeypatch.setenv("GIGGLE_FORCE_PATH", "sm75")
    turing = get_runtime_arch_info()
    assert turing["active_path_name"] == "sm75"
    assert turing["active_path_cc"] == 75
    assert turing["features"]["cp_async"] is False
    assert turing["features"]["native_bf16"] is False
    assert turing["emulated"] == (native["hw_cc"] != 75)

    monkeypatch.setenv("GIGGLE_FORCE_PATH", "invalid_arch")
    with pytest.raises(RuntimeError):
        get_runtime_arch_info()


@pytest.mark.gpu
@pytest.mark.skipif(not HAVE_LIB, reason="libgiggle_engine.so not loaded")
@pytest.mark.parametrize("path", ["sm75", "sm80", "sm89", "sm120"])
def test_selftest_kernels_under_forced_paths(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    monkeypatch.setenv("GIGGLE_FORCE_PATH", path)
    report = run_selftest(model_path="__none__", gen_tokens=8, runs=1)
    assert report["status"] == "passed", report
    assert report["dispatch"]["active_path"] == path
    assert all(k["passed"] for k in report["kernel_parity"])


def test_cli_selftest_help() -> None:
    out = subprocess.check_output(
        [sys.executable, "-m", "engine.python.cli", "selftest", "--help"],
        text=True,
    )
    assert "--json" in out
    assert "--model" in out
