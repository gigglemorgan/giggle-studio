"""Unit tests for tagged VRAM allocator accounting and CLI estimator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.python.cli import main as cli_main
from engine.python.giggle_engine import GiggleEngine
from engine.python.vram_estimator import estimate_vram

MODEL_05B = Path("data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")


@pytest.mark.skipif(not MODEL_05B.is_file(), reason="0.5B model not present")
def test_vram_estimator_cli_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(
        [
            "info",
            "--vram",
            str(MODEL_05B),
            "--ctx",
            "4096",
            "--kv-k",
            "q8_0",
            "--kv-v",
            "q4_0",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["n_ctx"] == 4096
    assert payload["config"]["kv_k"] == "q8_0"
    assert payload["config"]["kv_v"] == "q4_0"
    assert "formula" in payload
    assert "pool_floor" in payload["formula"]
    assert "weights_by_type_floor" in payload
    assert payload["config"]["kv_bytes_per_token"] > 0
    assert "pool_pct" in payload["delta_vs_floor"]
    assert (
        payload["predicted"]["kv_bytes"]
        < estimate_vram(MODEL_05B, n_ctx=4096)["predicted"]["kv_bytes"]
    )
    assert payload["floor"]["weights_embd_bytes"] == payload["predicted"]["weights_embd_bytes"]
    assert (
        payload["predicted"]["weights_embd_bytes"]
        < (
            estimate_vram(MODEL_05B, n_ctx=4096, embd_mode="f16_dequant")["predicted"][
                "weights_embd_bytes"
            ]
        )
    )


@pytest.mark.skipif(not MODEL_05B.is_file(), reason="0.5B model not present")
def test_tagged_pool_matches_prediction() -> None:
    n_ctx = 512
    pred = estimate_vram(MODEL_05B, n_ctx=n_ctx, kv_k="f16", kv_v="f16")["predicted"]
    engine = GiggleEngine(MODEL_05B, precision="native", max_seq_len=n_ctx)
    try:
        bd = engine.get_vram_breakdown()
        tag_sum = (
            bd["weights_embd_bytes"]
            + bd["weights_layer_bytes"]
            + bd["weights_output_bytes"]
            + bd["kv_bytes"]
            + bd["scratch_bytes"]
            + bd["other_bytes"]
        )
        assert tag_sum == bd["total_pool_bytes"]
        assert bd["total_pool_bytes"] == engine.vram_usage_bytes
        assert bd["peak_pool_bytes"] >= bd["total_pool_bytes"]

        # Tagged pool must match estimator prediction to within 1 MiB (actually exact)
        diff = abs(bd["total_pool_bytes"] - pred["pool_total_bytes"])
        assert diff <= 1024 * 1024, (
            f"Pool={bd['total_pool_bytes']} vs Pred={pred['pool_total_bytes']}"
        )
    finally:
        engine.close()
