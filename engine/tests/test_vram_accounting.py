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
    pred_load = estimate_vram(MODEL_05B, n_ctx=n_ctx, kv_k="f16", kv_v="f16", kv_tokens=0)[
        "predicted"
    ]
    pred_256 = estimate_vram(MODEL_05B, n_ctx=n_ctx, kv_k="f16", kv_v="f16", kv_tokens=256)[
        "predicted"
    ]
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
        assert bd["kv_bytes"] == 0

        # Tagged pool must match estimator prediction to within 1 MiB (actually < 50 KB)
        diff_load = abs(bd["total_pool_bytes"] - pred_load["pool_total_bytes"])
        assert diff_load <= 1024 * 1024, (
            f"Pool={bd['total_pool_bytes']} vs PredLoad={pred_load['pool_total_bytes']}"
        )
        assert bd["alloc_counts"]["weights_layer"] == 1
        assert bd["alloc_counts"]["scratch"] == 1
        assert bd["scratch_bytes"] <= 64 * 1024

        # Generate 256 tokens -> lazy KV grows to exactly 256 tokens (4 slabs * 64 tok)
        tok, _ = engine.prefill_sample([100], return_logits=False)
        for pos in range(1, 256):
            tok, _ = engine.decode_step(tok, pos, return_logits=False)
        bd256 = engine.get_vram_breakdown()
        assert bd256["kv_bytes"] == pred_256["kv_bytes"]
        assert bd256["peak_pool_bytes"] >= bd256["total_pool_bytes"]

        engine.release_kv_cache()
        bd_rel = engine.get_vram_breakdown()
        assert bd_rel["kv_bytes"] == 0
    finally:
        engine.close()


@pytest.mark.skipif(not MODEL_05B.is_file(), reason="0.5B model not present")
def test_fused_lm_head_argmax_and_chunked_prefill() -> None:
    prompt = [151644, 872, 198, 9707, 11, 1246, 525, 498, 30, 151645, 198, 151644, 77091, 198]
    eng_fused = GiggleEngine(MODEL_05B, precision="native", max_seq_len=128, prefill_chunk_size=4)
    try:
        toks_fused = eng_fused.generate(prompt, max_new_tokens=16)
        # Normal inference never allocates d_logits
        assert eng_fused.get_vram_breakdown()["scratch_bytes"] <= 64 * 1024
    finally:
        eng_fused.close()

    eng_ref = GiggleEngine(MODEL_05B, precision="native", max_seq_len=128, prefill_chunk_size=256)
    try:
        eng_ref.reset_kv_cache()
        t0, l0 = eng_ref.prefill_sample(prompt, return_logits=True)
        assert l0 is not None
        assert t0 == int(l0.argmax())
        toks_ref = [t0]
        cur = t0
        for step in range(15):
            cur, logits = eng_ref.decode_step(cur, len(prompt) + step, return_logits=True)
            assert logits is not None and cur == int(logits.argmax())
            toks_ref.append(cur)
        assert toks_fused == toks_ref
    finally:
        eng_ref.close()
