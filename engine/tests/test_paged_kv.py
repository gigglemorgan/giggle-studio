"""Unit tests for lazy paged KV cache (f16, q8_0, q4_0), online softmax, and n_ctx=32768."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest
import torch

from engine.python.giggle_engine import KV_TYPE_MAP, GiggleEngine, _require_lib

LIB_PATH = Path(__file__).resolve().parent.parent / "build" / "libgiggle_engine.so"
MODEL_05B = Path("data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")


def _can_test() -> bool:
    if not LIB_PATH.is_file():
        return False
    try:
        cudart = ctypes.CDLL("libcudart.so")
        cnt = ctypes.c_int()
        return cudart.cudaGetDeviceCount(ctypes.byref(cnt)) == 0 and cnt.value > 0
    except Exception:
        return False


CAN_TEST = _can_test()


def _kv_vec_bytes(kv_type: int, head_dim: int) -> int:
    if kv_type == KV_TYPE_MAP["q8_0"]:
        return head_dim + (head_dim // 32) * 2
    if kv_type == KV_TYPE_MAP["q4_0"]:
        return (head_dim // 2) + (head_dim // 32) * 2
    return head_dim * 2


def _apply_rope_cpu(x: torch.Tensor, pos: int, base: float, rope_type: int) -> torch.Tensor:
    head_dim = x.shape[-1]
    half_dim = head_dim // 2
    idx = torch.arange(half_dim, dtype=torch.float32)
    theta = float(pos) * torch.exp(-(2.0 * idx / head_dim) * float(np.log(base)))
    c = torch.cos(theta)
    s = torch.sin(theta)
    out = x.clone()
    if rope_type == 0:
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out[..., 0::2] = x1 * c - x2 * s
        out[..., 1::2] = x1 * s + x2 * c
    else:
        x1 = x[..., :half_dim]
        x2 = x[..., half_dim:]
        out[..., :half_dim] = x1 * c - x2 * s
        out[..., half_dim:] = x1 * s + x2 * c
    return out


@pytest.mark.gpu
@pytest.mark.skipif(not CAN_TEST, reason="libgiggle_engine.so or CUDA unavailable")
@pytest.mark.parametrize(
    "kv_k,kv_v,head_dim,rope_type,min_cos",
    [
        ("f16", "f16", 64, 2, 0.9999),
        ("f16", "f16", 128, 0, 0.9999),
        ("q8_0", "q8_0", 64, 2, 0.9995),
        ("q8_0", "q4_0", 128, 0, 0.9900),
        ("q4_0", "q4_0", 64, 2, 0.9850),
    ],
)
def test_paged_rope_and_attention_kernels(
    kv_k: str, kv_v: str, head_dim: int, rope_type: int, min_cos: float
) -> None:
    lib = _require_lib()
    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cudart.cudaMalloc.restype = ctypes.c_int
    cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    cudart.cudaMemcpy.restype = ctypes.c_int
    cudart.cudaFree.argtypes = [ctypes.c_void_p]
    cudart.cudaDeviceSynchronize.restype = ctypes.c_int

    lib.launch_rope_paged.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.launch_decode_attention_paged.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]

    torch.manual_seed(123)
    seq_len = 37  # spans 3 pages (16 + 16 + 5)
    num_q_heads = 8
    num_kv_heads = 2
    num_layers = 2
    layer_idx = 1
    page_tokens = 16
    num_pages = (seq_len + page_tokens - 1) // page_tokens

    tk = KV_TYPE_MAP[kv_k]
    tv = KV_TYPE_MAP[kv_v]
    k_page_bytes = num_layers * num_kv_heads * page_tokens * _kv_vec_bytes(tk, head_dim)
    v_page_bytes = num_layers * num_kv_heads * page_tokens * _kv_vec_bytes(tv, head_dim)

    k_page_ptrs = []
    v_page_ptrs = []
    for _ in range(num_pages):
        kp, vp = ctypes.c_void_p(), ctypes.c_void_p()
        assert cudart.cudaMalloc(ctypes.byref(kp), k_page_bytes) == 0
        assert cudart.cudaMalloc(ctypes.byref(vp), v_page_bytes) == 0
        k_page_ptrs.append(kp.value)
        v_page_ptrs.append(vp.value)

    h_k_tbl = (ctypes.c_void_p * num_pages)(*k_page_ptrs)
    h_v_tbl = (ctypes.c_void_p * num_pages)(*v_page_ptrs)
    d_k_tbl, d_v_tbl = ctypes.c_void_p(), ctypes.c_void_p()
    assert cudart.cudaMalloc(ctypes.byref(d_k_tbl), num_pages * 8) == 0
    assert cudart.cudaMalloc(ctypes.byref(d_v_tbl), num_pages * 8) == 0
    assert cudart.cudaMemcpy(d_k_tbl, h_k_tbl, num_pages * 8, 1) == 0
    assert cudart.cudaMemcpy(d_v_tbl, h_v_tbl, num_pages * 8, 1) == 0

    d_q, d_k, d_v, d_out = (
        ctypes.c_void_p(),
        ctypes.c_void_p(),
        ctypes.c_void_p(),
        ctypes.c_void_p(),
    )
    assert cudart.cudaMalloc(ctypes.byref(d_q), num_q_heads * head_dim * 2) == 0
    assert cudart.cudaMalloc(ctypes.byref(d_k), num_kv_heads * head_dim * 2) == 0
    assert cudart.cudaMalloc(ctypes.byref(d_v), num_kv_heads * head_dim * 2) == 0
    assert cudart.cudaMalloc(ctypes.byref(d_out), num_q_heads * head_dim * 2) == 0

    try:
        q_all = torch.randn(seq_len, num_q_heads, head_dim, dtype=torch.float32) * 0.5
        k_all = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.float32) * 0.5
        v_all = torch.randn(seq_len, num_kv_heads, head_dim, dtype=torch.float32) * 0.5
        freq_base = 100000.0

        k_ref_list = []
        for pos in range(seq_len):
            q_np = np.ascontiguousarray(q_all[pos].half().numpy())
            k_np = np.ascontiguousarray(k_all[pos].half().numpy())
            v_np = np.ascontiguousarray(v_all[pos].half().numpy())
            assert cudart.cudaMemcpy(d_q, q_np.ctypes.data, q_np.nbytes, 1) == 0
            assert cudart.cudaMemcpy(d_k, k_np.ctypes.data, k_np.nbytes, 1) == 0
            assert cudart.cudaMemcpy(d_v, v_np.ctypes.data, v_np.nbytes, 1) == 0

            lib.launch_rope_paged(
                d_q,
                d_k,
                d_v,
                d_k_tbl,
                d_v_tbl,
                layer_idx,
                pos,
                num_q_heads,
                num_kv_heads,
                head_dim,
                ctypes.c_float(freq_base),
                rope_type,
                None,
                tk,
                tv,
                None,
            )
            k_ref_list.append(_apply_rope_cpu(k_all[pos], pos, freq_base, rope_type))

        lib.launch_decode_attention_paged(
            d_q,
            d_k_tbl,
            d_v_tbl,
            d_out,
            layer_idx,
            seq_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            tk,
            tv,
            None,
        )
        assert cudart.cudaDeviceSynchronize() == 0

        got = np.empty((num_q_heads, head_dim), dtype=np.float16)
        assert cudart.cudaMemcpy(got.ctypes.data, d_out, got.nbytes, 2) == 0
        got_f32 = got.astype(np.float32).reshape(-1)

        # CPU reference for last position
        q_last = _apply_rope_cpu(q_all[seq_len - 1], seq_len - 1, freq_base, rope_type)
        k_hist = torch.stack(k_ref_list, dim=0)  # [seq_len, kv_heads, head_dim]
        gqa = num_q_heads // num_kv_heads
        ref_out = []
        for qh in range(num_q_heads):
            kvh = qh // gqa
            scores = (k_hist[:, kvh, :] @ q_last[qh]) / float(np.sqrt(head_dim))
            probs = torch.softmax(scores, dim=0)
            ref_out.append(probs @ v_all[:, kvh, :])
        ref_f32 = torch.stack(ref_out, dim=0).numpy().reshape(-1)

        cos = float(np.dot(got_f32, ref_f32) / (np.linalg.norm(got_f32) * np.linalg.norm(ref_f32)))
        assert cos >= min_cos, f"({kv_k},{kv_v},d={head_dim}) cosine={cos} < {min_cos}"
    finally:
        for p in k_page_ptrs + v_page_ptrs:
            cudart.cudaFree(ctypes.c_void_p(p))
        for d in (d_k_tbl, d_v_tbl, d_q, d_k, d_v, d_out):
            cudart.cudaFree(d)


@pytest.mark.gpu
@pytest.mark.skipif(not (CAN_TEST and MODEL_05B.is_file()), reason="0.5B model or CUDA unavailable")
def test_lazy_kv_32k_cap_and_quant_kv_sizing() -> None:
    """Verify n_ctx=32768 allocates 0 KV at load, grows lazily, and respects KV quant sizes."""
    eng_f16 = GiggleEngine(MODEL_05B, precision="native", max_seq_len=32768, kv_k="f16", kv_v="f16")
    try:
        bd0 = eng_f16.get_vram_breakdown()
        assert bd0["kv_bytes"] == 0
        tok, _ = eng_f16.prefill_sample([100], return_logits=False)
        for pos in range(1, 256):
            tok, _ = eng_f16.decode_step(tok, pos, return_logits=False)
        bd256 = eng_f16.get_vram_breakdown()
        assert bd256["kv_bytes"] == 256 * 12288  # 3.00 MiB exact at 256 tokens
        eng_f16.release_kv_cache()
        assert eng_f16.get_vram_breakdown()["kv_bytes"] == 0
    finally:
        eng_f16.close()

    eng_q8_q4 = GiggleEngine(
        MODEL_05B, precision="native", max_seq_len=32768, kv_k="q8_0", kv_v="q4_0"
    )
    try:
        assert eng_q8_q4.get_vram_breakdown()["kv_bytes"] == 0
        tok, _ = eng_q8_q4.prefill_sample([100], return_logits=False)
        for pos in range(1, 256):
            tok, _ = eng_q8_q4.decode_step(tok, pos, return_logits=False)
        bd256 = eng_q8_q4.get_vram_breakdown()
        # K: 34/32 B/elem, V: 18/32 B/elem -> (34+18)/64 * 4 * 256 * (24*2*64/2) -> 256 * (24*2*2*(34+18)) = 1,277,952 B
        expected_256 = 256 * 24 * 2 * (64 + 4 + 32 + 4)
        assert bd256["kv_bytes"] == expected_256
    finally:
        eng_q8_q4.close()
