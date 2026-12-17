"""Unit test for individual quantized GEMV CUDA kernels against GGML dequantization."""

from __future__ import annotations

import ctypes
from pathlib import Path

import gguf
import numpy as np
import pytest

LIB_PATH = Path(__file__).resolve().parent.parent / "build" / "libgiggle_engine.so"
MODEL_PATH = Path("data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")


def _can_test() -> bool:
    if not LIB_PATH.is_file() or not MODEL_PATH.is_file():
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
def test_quantized_gemv_kernels_against_ggml() -> None:
    lib = ctypes.CDLL(str(LIB_PATH))
    cudart = ctypes.CDLL("libcudart.so")

    for fn_name in (
        "launch_gemv_f16",
        "launch_gemv_q5_0",
        "launch_gemv_q8_0",
        "launch_gemv_q4_k",
        "launch_gemv_q6_k",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]

    def cuda_malloc(size_bytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        err = cudart.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(size_bytes))
        assert err == 0
        return ptr

    def cuda_memcpy_h2d(d_ptr: ctypes.c_void_p, h_arr: np.ndarray) -> None:
        err = cudart.cudaMemcpy(
            d_ptr, h_arr.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(h_arr.nbytes), 1
        )
        assert err == 0

    def cuda_memcpy_d2h(h_arr: np.ndarray, d_ptr: ctypes.c_void_p) -> None:
        err = cudart.cudaMemcpy(
            h_arr.ctypes.data_as(ctypes.c_void_p), d_ptr, ctypes.c_size_t(h_arr.nbytes), 2
        )
        assert err == 0

    reader = gguf.GGUFReader(str(MODEL_PATH))
    tested = 0
    target_tensors = {
        "blk.0.attn_v.weight",
        "blk.0.attn_q.weight",
        "blk.0.ffn_down.weight",
        "blk.11.ffn_down.weight",
    }

    for t in reader.tensors:
        if t.name not in target_tensors:
            continue
        t_type = int(t.tensor_type)
        shape = list(t.shape)
        k_dim, m_dim = int(shape[0]), int(shape[1])

        deq = gguf.quants.dequantize(t.data, t.tensor_type)
        x = np.ones(k_dim, dtype=np.float16)
        ref_y = deq.dot(x.astype(np.float32)).astype(np.float32)

        raw = np.ascontiguousarray(t.data)
        d_w = cuda_malloc(raw.nbytes)
        d_x = cuda_malloc(x.nbytes)
        y_gpu = np.zeros(m_dim, dtype=np.float16)
        d_y = cuda_malloc(y_gpu.nbytes)
        try:
            cuda_memcpy_h2d(d_w, raw)
            cuda_memcpy_h2d(d_x, x)

            if t_type == 8:
                lib.launch_gemv_q8_0(d_w, d_x, None, None, d_y, m_dim, k_dim, None)
            elif t_type == 6:
                lib.launch_gemv_q5_0(d_w, d_x, None, None, d_y, m_dim, k_dim, None)
            elif t_type == 12:
                lib.launch_gemv_q4_k(d_w, d_x, None, None, d_y, m_dim, k_dim, None)
            elif t_type == 14:
                lib.launch_gemv_q6_k(d_w, d_x, None, None, d_y, m_dim, k_dim, None)
            else:
                continue

            assert cudart.cudaDeviceSynchronize() == 0
            cuda_memcpy_d2h(y_gpu, d_y)
        finally:
            cudart.cudaFree(d_w)
            cudart.cudaFree(d_x)
            cudart.cudaFree(d_y)

        y_gpu_f32 = y_gpu.astype(np.float32)
        assert not np.isnan(y_gpu_f32).any(), f"NaN in {t.name}"
        cos = float(
            np.dot(y_gpu_f32, ref_y)
            / ((np.linalg.norm(y_gpu_f32) + 1e-12) * (np.linalg.norm(ref_y) + 1e-12))
        )
        assert cos > 0.999, f"{t.name} cosine sim too low: {cos}"
        tested += 1

    assert tested > 0


@pytest.mark.gpu
@pytest.mark.skipif(not CAN_TEST, reason="libgiggle_engine.so, CUDA, or test model not available")
def test_q4_k_q8_1_dp4a_against_ggml() -> None:
    lib = ctypes.CDLL(str(LIB_PATH))
    cudart = ctypes.CDLL("libcudart.so")
    lib.launch_quantize_q8_1.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    for fn_name in (
        "launch_gemv_q5_0_q8_1",
        "launch_gemv_q8_0_q8_1",
        "launch_gemv_q4_k_q8_1",
        "launch_gemv_q6_k_q8_1",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
        ]

    def cuda_malloc(n: int) -> ctypes.c_void_p:
        p = ctypes.c_void_p()
        assert cudart.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n)) == 0
        return p

    reader = gguf.GGUFReader(str(MODEL_PATH))
    rng = np.random.default_rng(1234)
    target_tensors = {
        "blk.0.attn_v.weight",     # Q8_0
        "blk.0.attn_q.weight",     # Q5_0
        "blk.0.ffn_down.weight",   # Q4_K
        "blk.11.ffn_down.weight",  # Q6_K
    }
    tested = 0
    for t in reader.tensors:
        if t.name not in target_tensors:
            continue
        t_type = int(t.tensor_type)
        k_dim, m_dim = int(t.shape[0]), int(t.shape[1])
        deq = gguf.quants.dequantize(t.data, t.tensor_type)
        x = rng.normal(0.0, 1.0, size=(k_dim,)).astype(np.float16)
        ref_y = deq.dot(x.astype(np.float32)).astype(np.float32)

        raw = np.ascontiguousarray(t.data)
        q8_bytes = (k_dim // 32) * 48
        d_w = cuda_malloc(raw.nbytes)
        d_x = cuda_malloc(x.nbytes)
        d_q8 = cuda_malloc(q8_bytes)
        y_gpu = np.zeros(m_dim, dtype=np.float16)
        d_y = cuda_malloc(y_gpu.nbytes)
        try:
            assert cudart.cudaMemcpy(d_w, raw.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(raw.nbytes), 1) == 0
            assert cudart.cudaMemcpy(d_x, x.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(x.nbytes), 1) == 0
            lib.launch_quantize_q8_1(d_x, d_q8, k_dim, None)
            if t_type == 6:
                lib.launch_gemv_q5_0_q8_1(d_w, d_q8, None, None, d_y, m_dim, k_dim, None)
            elif t_type == 8:
                lib.launch_gemv_q8_0_q8_1(d_w, d_q8, None, None, d_y, m_dim, k_dim, None)
            elif t_type == 12:
                lib.launch_gemv_q4_k_q8_1(d_w, d_q8, None, None, d_y, m_dim, k_dim, None)
            elif t_type == 14:
                lib.launch_gemv_q6_k_q8_1(d_w, d_q8, None, None, d_y, m_dim, k_dim, None)
            else:
                continue
            assert cudart.cudaDeviceSynchronize() == 0
            assert cudart.cudaMemcpy(y_gpu.ctypes.data_as(ctypes.c_void_p), d_y, ctypes.c_size_t(y_gpu.nbytes), 2) == 0
        finally:
            cudart.cudaFree(d_w)
            cudart.cudaFree(d_x)
            cudart.cudaFree(d_q8)
            cudart.cudaFree(d_y)

        y_f32 = y_gpu.astype(np.float32)
        cos = float(np.dot(y_f32, ref_y) / ((np.linalg.norm(y_f32) + 1e-12) * (np.linalg.norm(ref_y) + 1e-12)))
        assert cos > 0.999, f"{t.name} (type={t_type}) dp4a cosine sim too low: {cos}"
        tested += 1
    assert tested == len(target_tensors)


@pytest.mark.gpu
@pytest.mark.skipif(not CAN_TEST, reason="libgiggle_engine.so, CUDA, or test model not available")
def test_q6_k_repacked_128bit_q8_1_against_ggml() -> None:
    lib = ctypes.CDLL(str(LIB_PATH))
    cudart = ctypes.CDLL("libcudart.so")
    lib.launch_quantize_q8_1.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.launch_gemv_q6_k_repacked_q8_1.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]

    reader = gguf.GGUFReader(str(MODEL_PATH))
    rng = np.random.default_rng(5678)
    for t in reader.tensors:
        if int(t.tensor_type) != 14 or "ffn_down" not in t.name:
            continue
        k_dim, m_dim = int(t.shape[0]), int(t.shape[1])
        deq = gguf.quants.dequantize(t.data, t.tensor_type)
        x = rng.normal(0.0, 1.0, size=(k_dim,)).astype(np.float16)
        ref_y = deq.dot(x.astype(np.float32)).astype(np.float32)

        raw = np.ascontiguousarray(t.data).view(np.uint8).reshape(-1, 210)
        repacked = np.concatenate([raw[:, :208].reshape(-1), raw[:, 208:].reshape(-1)])
        d_w, d_x, d_q8, d_y = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        y_gpu = np.zeros(m_dim, dtype=np.float16)
        for ptr, sz in ((d_w, repacked.nbytes), (d_x, x.nbytes), (d_q8, (k_dim // 32) * 48), (d_y, y_gpu.nbytes)):
            assert cudart.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(sz)) == 0
        try:
            assert cudart.cudaMemcpy(d_w, repacked.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(repacked.nbytes), 1) == 0
            assert cudart.cudaMemcpy(d_x, x.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(x.nbytes), 1) == 0
            lib.launch_quantize_q8_1(d_x, d_q8, k_dim, None)
            lib.launch_gemv_q6_k_repacked_q8_1(d_w, d_q8, None, None, d_y, m_dim, k_dim, None)
            assert cudart.cudaDeviceSynchronize() == 0
            assert cudart.cudaMemcpy(y_gpu.ctypes.data_as(ctypes.c_void_p), d_y, ctypes.c_size_t(y_gpu.nbytes), 2) == 0
        finally:
            for ptr in (d_w, d_x, d_q8, d_y):
                cudart.cudaFree(ptr)

        y_f32 = y_gpu.astype(np.float32)
        cos = float(np.dot(y_f32, ref_y) / ((np.linalg.norm(y_f32) + 1e-12) * (np.linalg.norm(ref_y) + 1e-12)))
        assert cos > 0.999, f"repacked Q6_K cosine sim too low: {cos}"
        return
    pytest.fail("blk.11.ffn_down.weight not found")


@pytest.mark.gpu
@pytest.mark.skipif(not CAN_TEST, reason="libgiggle_engine.so, CUDA, or test model not available")
def test_fused_gate_up_swiglu_against_ggml() -> None:
    lib = ctypes.CDLL(str(LIB_PATH))
    cudart = ctypes.CDLL("libcudart.so")
    lib.launch_quantize_q8_1.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.launch_gemv_gate_up_swiglu_q5_0_q8_1.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    reader = gguf.GGUFReader(str(MODEL_PATH))
    tensors = {t.name: t for t in reader.tensors}
    tg = tensors["blk.0.ffn_gate.weight"]
    tu = tensors["blk.0.ffn_up.weight"]
    k_dim, m_dim = int(tg.shape[0]), int(tg.shape[1])
    deq_g = gguf.quants.dequantize(tg.data, tg.tensor_type)
    deq_u = gguf.quants.dequantize(tu.data, tu.tensor_type)
    rng = np.random.default_rng(999)
    x = rng.normal(0.0, 0.5, size=(k_dim,)).astype(np.float16)
    g_ref = deq_g.dot(x.astype(np.float32))
    u_ref = deq_u.dot(x.astype(np.float32))
    ref = (g_ref / (1.0 + np.exp(-g_ref))) * u_ref

    raw_g = np.ascontiguousarray(tg.data)
    raw_u = np.ascontiguousarray(tu.data)
    d_g, d_u, d_x, d_q8, d_y = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    y_gpu = np.zeros(m_dim, dtype=np.float16)
    for ptr, sz in ((d_g, raw_g.nbytes), (d_u, raw_u.nbytes), (d_x, x.nbytes), (d_q8, (k_dim // 32) * 48), (d_y, y_gpu.nbytes)):
        assert cudart.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(sz)) == 0
    try:
        assert cudart.cudaMemcpy(d_g, raw_g.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(raw_g.nbytes), 1) == 0
        assert cudart.cudaMemcpy(d_u, raw_u.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(raw_u.nbytes), 1) == 0
        assert cudart.cudaMemcpy(d_x, x.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(x.nbytes), 1) == 0
        lib.launch_quantize_q8_1(d_x, d_q8, k_dim, None)
        lib.launch_gemv_gate_up_swiglu_q5_0_q8_1(d_g, d_u, d_q8, d_y, m_dim, k_dim, None)
        assert cudart.cudaDeviceSynchronize() == 0
        assert cudart.cudaMemcpy(y_gpu.ctypes.data_as(ctypes.c_void_p), d_y, ctypes.c_size_t(y_gpu.nbytes), 2) == 0
    finally:
        for ptr in (d_g, d_u, d_x, d_q8, d_y):
            cudart.cudaFree(ptr)
    y_f32 = y_gpu.astype(np.float32)
    cos = float(np.dot(y_f32, ref) / ((np.linalg.norm(y_f32) + 1e-12) * (np.linalg.norm(ref) + 1e-12)))
    assert cos > 0.998, f"fused gate+up+swiglu cosine sim too low: {cos}"


if __name__ == "__main__":
    test_quantized_gemv_kernels_against_ggml()
    print("All quantized GEMV kernel checks passed.")
