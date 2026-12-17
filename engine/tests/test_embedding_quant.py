"""Unit tests for quantized embedding row-gather-dequantize kernel and host/tied modes."""

from __future__ import annotations

import ctypes
from pathlib import Path

import gguf
import numpy as np
import pytest

from engine.python.giggle_engine import GiggleConfig, GiggleEngine, _require_lib

LIB_PATH = Path(__file__).resolve().parent.parent / "build" / "libgiggle_engine.so"
MODEL_05B = Path("data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
MODEL_3B = Path("data/models/qwen2.5-3b-instruct-q4_k_m.gguf")


def _can_test() -> bool:
    if not LIB_PATH.is_file() or not MODEL_05B.is_file():
        return False
    try:
        cudart = ctypes.CDLL("libcudart.so")
        cnt = ctypes.c_int()
        return cudart.cudaGetDeviceCount(ctypes.byref(cnt)) == 0 and cnt.value > 0
    except Exception:
        return False


CAN_TEST = _can_test()


@pytest.mark.gpu
@pytest.mark.skipif(not CAN_TEST, reason="libgiggle_engine.so, CUDA, or test model not available")
def test_embed_row_dequant_kernels_against_ggml() -> None:
    lib = ctypes.CDLL(str(LIB_PATH))
    cudart = ctypes.CDLL("libcudart.so")

    lib.launch_embed_row_dequant.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.launch_embed_row_dequant.restype = None

    cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cudart.cudaMalloc.restype = ctypes.c_int
    cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    cudart.cudaMemcpy.restype = ctypes.c_int
    cudart.cudaFree.argtypes = [ctypes.c_void_p]
    cudart.cudaDeviceSynchronize.restype = ctypes.c_int

    # Test Q5_0 (0.5B token_embd), Q8_0 (0.5B output.weight), Q4_K + Q6_K (0.5B blk.0)
    r05 = gguf.GGUFReader(str(MODEL_05B))
    tensors = {t.name: t for t in r05.tensors}
    test_cases = [
        ("Q5_0", tensors["token_embd.weight"], 77),
        ("Q8_0", tensors["output.weight"], 123),
        ("Q4_K", tensors["blk.0.attn_q.weight"], 5),
        ("Q6_K", tensors["blk.0.ffn_down.weight"], 3),
    ]

    for qname, t, row_idx in test_cases:
        rows = int(t.shape[1]) if len(t.shape) > 1 else 1
        cols = int(t.shape[0])
        assert row_idx < rows
        raw = np.ascontiguousarray(t.data)

        ref_row = gguf.quants.dequantize(t.data[row_idx : row_idx + 1], t.tensor_type).astype(
            np.float16
        )[0]

        d_table = ctypes.c_void_p()
        d_out = ctypes.c_void_p()
        assert cudart.cudaMalloc(ctypes.byref(d_table), raw.nbytes) == 0
        assert cudart.cudaMalloc(ctypes.byref(d_out), cols * 2) == 0
        try:
            assert cudart.cudaMemcpy(d_table, raw.ctypes.data, raw.nbytes, 1) == 0
            lib.launch_embed_row_dequant(
                d_table,
                ctypes.c_int32(int(t.tensor_type)),
                ctypes.c_int32(row_idx),
                d_out,
                cols,
                None,
            )
            assert cudart.cudaDeviceSynchronize() == 0
            got = np.empty(cols, dtype=np.float16)
            assert cudart.cudaMemcpy(got.ctypes.data, d_out, cols * 2, 2) == 0
            max_err = float(np.max(np.abs(got.astype(np.float32) - ref_row.astype(np.float32))))
            assert max_err < 1e-2, f"{qname} row-dequant max_err={max_err}"
        finally:
            cudart.cudaFree(d_table)
            cudart.cudaFree(d_out)


@pytest.mark.gpu
@pytest.mark.skipif(not CAN_TEST, reason="libgiggle_engine.so, CUDA, or test model not available")
def test_tied_quantized_embedding_shared_with_lm_head() -> None:
    """Verify tied models without output.weight share quantized token_embd with lm_head."""
    lib = _require_lib()
    r05 = gguf.GGUFReader(str(MODEL_05B))
    emb_t = next(t for t in r05.tensors if t.name == "blk.0.attn_q.weight")
    # Use a 256-col Q4_K slice [M=896, K=256] or full blk.0.attn_q.weight [896, 896]
    # Actually blk.0.attn_q.weight has shape [896, 896] (type=12 Q4_K), 0 layers -> pure norm+emb+lm_head!
    hidden = int(emb_t.shape[0])
    vocab = int(emb_t.shape[1])

    cfg = GiggleConfig()
    cfg.architecture = b"qwen2"
    cfg.hidden_size = hidden
    cfg.intermediate_size = 256
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = hidden // 4
    cfg.num_hidden_layers = 0
    cfg.vocab_size = vocab
    cfg.rms_norm_eps = 1e-6
    cfg.rope_freq_base = 1000000.0
    cfg.max_seq_len = 16
    cfg.has_qkv_bias = False
    cfg.quant_type = b"NATIVE"
    cfg.rope_type = 2
    cfg.rope_freq_scale = 1.0

    handle = lib.giggle_create_model(ctypes.byref(cfg), 16)
    assert handle
    try:
        raw_emb = np.ascontiguousarray(emb_t.data)
        shape_emb = (ctypes.c_int64 * 2)(hidden, vocab)
        assert lib.giggle_set_tensor(
            handle,
            b"token_embd.weight",
            ctypes.c_int32(int(emb_t.tensor_type)),
            ctypes.c_void_p(raw_emb.ctypes.data),
            ctypes.c_size_t(raw_emb.nbytes),
            shape_emb,
            2,
        )
        ones_norm = np.ones(hidden, dtype=np.float16)
        shape_norm = (ctypes.c_int64 * 1)(hidden)
        assert lib.giggle_set_tensor(
            handle,
            b"output_norm.weight",
            ctypes.c_int32(1),
            ctypes.c_void_p(ones_norm.ctypes.data),
            ctypes.c_size_t(ones_norm.nbytes),
            shape_norm,
            1,
        )
        # Do NOT set output.weight -> tied!
        assert lib.giggle_finalize_model(handle)

        from engine.python.giggle_engine import GiggleVramBreakdown

        bd = GiggleVramBreakdown()
        assert lib.giggle_get_vram_breakdown(handle, ctypes.byref(bd))
        # Tied output_weight must NOT duplicate token_embd (only output_norm.weight = hidden*2)
        assert bd.weights_embd_bytes == raw_emb.nbytes
        assert bd.weights_output_bytes == ones_norm.nbytes

        logits = np.zeros(vocab, dtype=np.float32)
        tok = lib.giggle_decode_step(
            handle, 42, 0, logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        assert 0 <= tok < vocab

        # CPU reference: rmsnorm(row[42]) @ W^T
        w_f32 = gguf.quants.dequantize(emb_t.data, emb_t.tensor_type).astype(np.float32)
        x = w_f32[42]
        x_norm = x / np.sqrt(np.mean(x * x) + 1e-6)
        ref_logits = w_f32 @ x_norm
        assert int(np.argmax(ref_logits)) == tok
        cos = float(
            np.dot(logits, ref_logits) / (np.linalg.norm(logits) * np.linalg.norm(ref_logits))
        )
        assert cos > 0.9999, f"Tied quantized cosine={cos}"
    finally:
        lib.giggle_free_model(handle)


@pytest.mark.gpu
@pytest.mark.skipif(not CAN_TEST, reason="libgiggle_engine.so, CUDA, or test model not available")
def test_host_embd_matches_gpu_quantized_embd() -> None:
    """Verify untied host_embd mode produces identical logits with 0 VRAM for weights.embd."""
    prompt = [151644, 872, 198, 9707, 11, 1246, 525, 498, 30]
    eng_gpu = GiggleEngine(MODEL_05B, precision="native", max_seq_len=128, host_embd=False)
    try:
        bd_gpu = eng_gpu.get_vram_breakdown()
        assert bd_gpu["weights_embd_bytes"] > 0
        t0_gpu, logits_gpu = eng_gpu.prefill_sample(prompt, return_logits=True)
        t1_gpu, logits1_gpu = eng_gpu.decode_step(t0_gpu, len(prompt), return_logits=True)
    finally:
        eng_gpu.close()

    eng_host = GiggleEngine(MODEL_05B, precision="native", max_seq_len=128, host_embd=True)
    try:
        bd_host = eng_host.get_vram_breakdown()
        assert bd_host["weights_embd_bytes"] == 0
        t0_host, logits_host = eng_host.prefill_sample(prompt, return_logits=True)
        t1_host, logits1_host = eng_host.decode_step(t0_host, len(prompt), return_logits=True)
    finally:
        eng_host.close()

    assert t0_gpu == t0_host
    assert t1_gpu == t1_host
    assert logits_gpu is not None and logits_host is not None
    assert logits1_gpu is not None and logits1_host is not None
    assert np.allclose(logits_gpu, logits_host, atol=1e-4)
    assert np.allclose(logits1_gpu, logits1_host, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not CAN_TEST, reason="libgiggle_engine.so, CUDA, or test model not available")
def test_tied_gguf_with_host_embd_flag_end_to_end(tmp_path: Path) -> None:
    """Prove truly tied GGUFs (no output.weight) safely disable host_embd and share GPU weights."""
    r05 = gguf.GGUFReader(str(MODEL_05B))
    emb_t = next(t for t in r05.tensors if t.name == "blk.0.attn_q.weight")
    hidden = int(emb_t.shape[0])
    vocab = int(emb_t.shape[1])

    tied_path = tmp_path / "synthetic_tied_q4k.gguf"
    writer = gguf.GGUFWriter(str(tied_path), "qwen2")
    writer.add_uint32("qwen2.block_count", 0)
    writer.add_uint32("qwen2.embedding_length", hidden)
    writer.add_uint32("qwen2.feed_forward_length", 256)
    writer.add_uint32("qwen2.attention.head_count", 4)
    writer.add_uint32("qwen2.attention.head_count_kv", 2)
    writer.add_uint32("qwen2.attention.key_length", hidden // 4)
    writer.add_float32("qwen2.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32("qwen2.rope.freq_base", 1000000.0)
    writer.add_tensor(
        "token_embd.weight",
        np.ascontiguousarray(emb_t.data),
        raw_dtype=emb_t.tensor_type,
    )
    ones_norm = np.ones(hidden, dtype=np.float32)
    writer.add_tensor(
        "output_norm.weight",
        ones_norm,
        raw_shape=(hidden,),
        raw_dtype=gguf.GGMLQuantizationType.F32,
    )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    eng = GiggleEngine(tied_path, precision="native", max_seq_len=32, host_embd=True)
    try:
        assert eng.host_embd is False
        bd = eng.get_vram_breakdown()
        assert bd["weights_embd_bytes"] == int(emb_t.n_bytes)
        assert bd["weights_output_bytes"] == hidden * 2

        tok, logits = eng.prefill_sample([42], return_logits=True)
        assert logits is not None
        w_f32 = gguf.quants.dequantize(emb_t.data, emb_t.tensor_type).astype(np.float32)
        x = w_f32[42]
        x_norm = x / np.sqrt(np.mean(x * x) + 1e-6)
        ref_logits = w_f32 @ x_norm
        assert tok == int(np.argmax(ref_logits))
        cos = float(
            np.dot(logits, ref_logits) / (np.linalg.norm(logits) * np.linalg.norm(ref_logits))
        )
        assert cos > 0.9999
    finally:
        eng.close()
