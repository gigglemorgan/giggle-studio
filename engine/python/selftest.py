"""Hardware portability and per-kernel/quant selftest for Giggle Engine."""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import gguf
import numpy as np

from engine.python.giggle_engine import (
    GiggleEngine,
    _require_lib,
    get_runtime_arch_info,
)

DEFAULT_SELFTEST_MODEL = Path("data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")


def _detect_nvcc_version() -> str:
    cuda_home = os.environ.get("CUDA_HOME")
    nvcc = shutil.which("nvcc")
    if not nvcc and cuda_home:
        cand = Path(cuda_home) / "bin" / "nvcc"
        if cand.is_file():
            nvcc = str(cand)
    if not nvcc:
        for fallback in ("/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"):
            if Path(fallback).is_file():
                nvcc = fallback
                break
    if not nvcc:
        return "not found"
    try:
        out = subprocess.check_output([nvcc, "--version"], text=True, timeout=5)
        m = re.search(r"release\s+([0-9]+\.[0-9]+)", out)
        return f"CUDA {m.group(1)} ({nvcc})" if m else nvcc
    except Exception:
        return f"{nvcc} (query failed)"


def _cuda_helpers() -> tuple[ctypes.CDLL, Any, Any, Any, Any]:
    cudart = ctypes.CDLL("libcudart.so")

    def malloc(nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        err = cudart.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes))
        if err != 0:
            raise RuntimeError(f"cudaMalloc({nbytes}) failed: {err}")
        return ptr

    def h2d(d_ptr: ctypes.c_void_p, arr: np.ndarray) -> None:
        err = cudart.cudaMemcpy(
            d_ptr, arr.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(arr.nbytes), 1
        )
        if err != 0:
            raise RuntimeError(f"cudaMemcpy H2D failed: {err}")

    def d2h(arr: np.ndarray, d_ptr: ctypes.c_void_p) -> None:
        err = cudart.cudaMemcpy(
            arr.ctypes.data_as(ctypes.c_void_p), d_ptr, ctypes.c_size_t(arr.nbytes), 2
        )
        if err != 0:
            raise RuntimeError(f"cudaMemcpy D2H failed: {err}")

    def free(d_ptr: ctypes.c_void_p) -> None:
        if d_ptr and d_ptr.value:
            cudart.cudaFree(d_ptr)

    return cudart, malloc, h2d, d2h, free


def _make_synthetic_k_blocks(
    rng: np.random.Generator, rows: int, cols: int, qtype: gguf.GGMLQuantizationType
) -> np.ndarray:
    assert cols % 256 == 0
    n_blocks = rows * (cols // 256)
    if qtype == gguf.GGMLQuantizationType.Q4_K:
        # block_q4_K: half d (2B), half dmin (2B), uint8 scales[12], uint8 qs[128] -> 144B
        raw = np.zeros((n_blocks, 144), dtype=np.uint8)
        d = np.full(n_blocks, 0.03, dtype=np.float16).view(np.uint8).reshape(n_blocks, 2)
        dmin = np.full(n_blocks, 0.015, dtype=np.float16).view(np.uint8).reshape(n_blocks, 2)
        raw[:, 0:2] = d
        raw[:, 2:4] = dmin
        raw[:, 4:16] = rng.integers(0, 64, size=(n_blocks, 12), dtype=np.uint8)
        raw[:, 16:144] = rng.integers(0, 256, size=(n_blocks, 128), dtype=np.uint8)
        return raw.reshape(rows, -1)
    if qtype == gguf.GGMLQuantizationType.Q6_K:
        # block_q6_K: uint8 ql[128], uint8 qh[64], int8 scales[16], half d (2B) -> 210B
        raw = np.zeros((n_blocks, 210), dtype=np.uint8)
        raw[:, 0:192] = rng.integers(0, 256, size=(n_blocks, 192), dtype=np.uint8)
        scales = rng.integers(-16, 16, size=(n_blocks, 16), dtype=np.int8).view(np.uint8)
        raw[:, 192:208] = scales
        raw[:, 208:210] = (
            np.full(n_blocks, 0.02, dtype=np.float16).view(np.uint8).reshape(n_blocks, 2)
        )
        return raw.reshape(rows, -1)
    raise ValueError(f"Unsupported synthetic K-quant: {qtype}")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        np.dot(a, b) / ((np.linalg.norm(a) + 1e-12) * (np.linalg.norm(b) + 1e-12))
    )


def run_selftest(
    model_path: str | Path | None = None,
    gen_tokens: int = 64,
    runs: int = 3,
) -> dict[str, Any]:
    """Run hardware capability, per-kernel/quant parity, and optional short decode benchmark."""
    lib = _require_lib()
    arch_info = get_runtime_arch_info()
    cudart, cuda_malloc, cuda_h2d, cuda_d2h, cuda_free = _cuda_helpers()

    lib.launch_rmsnorm_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.launch_swiglu.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.launch_embed_row_dequant.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
    ]
    for fn_name in (
        "launch_gemv_f16",
        "launch_gemv_q5_0",
        "launch_gemv_q8_0",
        "launch_gemv_q4_k",
        "launch_gemv_q6_k",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
        ]
    lib.launch_lm_head_argmax.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_lm_head_argmax.restype = ctypes.c_int32

    rng = np.random.default_rng(2026)
    kernel_results: list[dict[str, Any]] = []

    # 1. RMSNorm
    h = 512
    x_rms = rng.normal(0.0, 1.0, size=(h,)).astype(np.float32)
    w_rms = rng.normal(1.0, 0.1, size=(h,)).astype(np.float32)
    eps = 1e-6
    ref_rms = (x_rms / np.sqrt(np.mean(x_rms ** 2) + eps) * w_rms).astype(np.float16).astype(np.float32)
    out_rms = np.zeros(h, dtype=np.float16)
    d_x, d_w, d_o = cuda_malloc(h * 2), cuda_malloc(h * 2), cuda_malloc(h * 2)
    try:
        cuda_h2d(d_x, x_rms.astype(np.float16))
        cuda_h2d(d_w, w_rms.astype(np.float16))
        lib.launch_rmsnorm_fp16(d_x, d_w, d_o, 1, h, ctypes.c_float(eps), None)
        cudart.cudaDeviceSynchronize()
        cuda_d2h(out_rms, d_o)
    finally:
        cuda_free(d_x)
        cuda_free(d_w)
        cuda_free(d_o)
    rms_diff = float(np.max(np.abs(out_rms.astype(np.float32) - ref_rms)))
    kernel_results.append({
        "name": "rmsnorm_fp16",
        "max_abs_diff": round(rms_diff, 6),
        "passed": bool(not np.isnan(rms_diff) and rms_diff < 0.01),
    })

    # 2. SwiGLU
    inter = 512
    g_arr = rng.normal(0.0, 1.0, size=(inter,)).astype(np.float32)
    u_arr = rng.normal(0.0, 1.0, size=(inter,)).astype(np.float32)
    sig = 1.0 / (1.0 + np.exp(-g_arr))
    ref_sw = ((g_arr * sig) * u_arr).astype(np.float16).astype(np.float32)
    out_sw = np.zeros(inter, dtype=np.float16)
    d_g, d_u, d_o = cuda_malloc(inter * 2), cuda_malloc(inter * 2), cuda_malloc(inter * 2)
    try:
        cuda_h2d(d_g, g_arr.astype(np.float16))
        cuda_h2d(d_u, u_arr.astype(np.float16))
        lib.launch_swiglu(d_g, d_u, d_o, inter, None)
        cudart.cudaDeviceSynchronize()
        cuda_d2h(out_sw, d_o)
    finally:
        cuda_free(d_g)
        cuda_free(d_u)
        cuda_free(d_o)
    sw_diff = float(np.max(np.abs(out_sw.astype(np.float32) - ref_sw)))
    kernel_results.append({
        "name": "swiglu_fp16",
        "max_abs_diff": round(sw_diff, 6),
        "passed": bool(not np.isnan(sw_diff) and sw_diff < 0.005),
    })

    # 3. GEMV + Embedding row gather per quant type (F16, Q5_0, Q8_0, Q4_K, Q6_K)
    rows, cols = 64, 512
    x_vec = rng.normal(0.0, 0.5, size=(cols,)).astype(np.float16)
    quant_specs = [
        ("F16", gguf.GGMLQuantizationType.F16, "launch_gemv_f16", 1),
        ("Q5_0", gguf.GGMLQuantizationType.Q5_0, "launch_gemv_q5_0", 6),
        ("Q8_0", gguf.GGMLQuantizationType.Q8_0, "launch_gemv_q8_0", 8),
        ("Q4_K", gguf.GGMLQuantizationType.Q4_K, "launch_gemv_q4_k", 12),
        ("Q6_K", gguf.GGMLQuantizationType.Q6_K, "launch_gemv_q6_k", 14),
    ]
    w_f32 = rng.normal(0.0, 0.25, size=(rows, cols)).astype(np.float32)
    q4k_raw_cache: np.ndarray | None = None
    q4k_deq_cache: np.ndarray | None = None

    for qname, qtype, launch_name, type_id in quant_specs:
        if qtype in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.Q5_0, gguf.GGMLQuantizationType.Q8_0):
            qraw = np.ascontiguousarray(gguf.quants.quantize(w_f32, qtype))
        else:
            qraw = np.ascontiguousarray(_make_synthetic_k_blocks(rng, rows, cols, qtype))
        deq = gguf.quants.dequantize(qraw, qtype).astype(np.float32)
        if qtype == gguf.GGMLQuantizationType.Q4_K:
            q4k_raw_cache = qraw
            q4k_deq_cache = deq

        ref_y = deq.dot(x_vec.astype(np.float32))
        y_gpu = np.zeros(rows, dtype=np.float16)
        emb_gpu = np.zeros(cols, dtype=np.float16)
        d_w = cuda_malloc(qraw.nbytes)
        d_x = cuda_malloc(x_vec.nbytes)
        d_y = cuda_malloc(y_gpu.nbytes)
        d_emb = cuda_malloc(emb_gpu.nbytes)
        try:
            cuda_h2d(d_w, qraw)
            cuda_h2d(d_x, x_vec)
            getattr(lib, launch_name)(d_w, d_x, None, None, d_y, rows, cols, None)
            lib.launch_embed_row_dequant(d_w, type_id, 7, d_emb, cols, None)
            cudart.cudaDeviceSynchronize()
            cuda_d2h(y_gpu, d_y)
            cuda_d2h(emb_gpu, d_emb)
        finally:
            cuda_free(d_w)
            cuda_free(d_x)
            cuda_free(d_y)
            cuda_free(d_emb)

        y_f32 = y_gpu.astype(np.float32)
        cos = _cosine(y_f32, ref_y)
        emb_diff = float(np.max(np.abs(emb_gpu.astype(np.float32) - deq[7])))
        kernel_results.append({
            "name": f"gemv_{qname.lower()}",
            "cosine_sim": round(cos, 6),
            "embd_max_abs_diff": round(emb_diff, 6),
            "passed": bool(not np.isnan(cos) and cos > 0.999 and emb_diff < 1e-2),
        })

    # 4. Fused LM-Head + Argmax
    assert q4k_raw_cache is not None and q4k_deq_cache is not None
    ref_logits = q4k_deq_cache.dot(x_vec.astype(np.float32))
    expected_tok = int(np.argmax(ref_logits))
    d_w = cuda_malloc(q4k_raw_cache.nbytes)
    d_x = cuda_malloc(x_vec.nbytes)
    d_pv = cuda_malloc(256 * 4)
    d_pi = cuda_malloc(256 * 4)
    d_out = cuda_malloc(4)
    try:
        cuda_h2d(d_w, q4k_raw_cache)
        cuda_h2d(d_x, x_vec)
        got_tok = int(lib.launch_lm_head_argmax(d_w, 12, d_x, rows, cols, d_pv, d_pi, d_out, None))
    finally:
        cuda_free(d_w)
        cuda_free(d_x)
        cuda_free(d_pv)
        cuda_free(d_pi)
        cuda_free(d_out)
    kernel_results.append({
        "name": "lm_head_argmax_q4_k",
        "expected_token": expected_tok,
        "got_token": got_tok,
        "passed": got_tok == expected_tok,
    })

    # 5. Optional short decode micro-benchmark
    bench_report: dict[str, Any] = {"status": "skipped", "reason": "No GGUF model provided/found"}
    resolved_model: Path | None = None
    if model_path is not None:
        resolved_model = Path(model_path)
    elif DEFAULT_SELFTEST_MODEL.is_file():
        resolved_model = DEFAULT_SELFTEST_MODEL

    if resolved_model is not None and resolved_model.is_file():
        eng = GiggleEngine(resolved_model, precision="quant", max_seq_len=512, host_embd=True)
        try:
            prompt = [151644, 8948, 198, 2610, 525, 264]
            tps_list: list[float] = []
            # 1 warmup
            eng.generate(prompt, max_new_tokens=16)
            for _ in range(max(1, runs)):
                eng.reset_kv_cache()
                first_tok, _ = eng.prefill_sample(prompt, return_logits=False)
                cur_tok = first_tok
                cur_pos = len(prompt)
                t0 = time.perf_counter()
                for _step in range(gen_tokens):
                    cur_tok, _ = eng.decode_step(cur_tok, cur_pos)
                    cur_pos += 1
                dt = time.perf_counter() - t0
                tps_list.append(float(gen_tokens) / max(dt, 1e-9))
            med = float(np.median(tps_list))
            cv = float((np.std(tps_list) / np.mean(tps_list)) * 100.0) if len(tps_list) > 1 else 0.0
            bd = eng.get_vram_breakdown()
            bench_report = {
                "status": "passed",
                "model": resolved_model.name,
                "gen_tokens": gen_tokens,
                "runs": max(1, runs),
                "median_tps": round(med, 2),
                "cv_percent": round(cv, 2),
                "pool_mb": round(bd["total_pool_bytes"] / 1048576.0, 2),
            }
        finally:
            eng.close()

    all_kernels_ok = all(r["passed"] for r in kernel_results)
    return {
        "schema_version": 1,
        "status": "passed" if all_kernels_ok else "failed",
        "nvcc_toolkit": _detect_nvcc_version(),
        "gpu": {
            "name": arch_info["device_name"],
            "compute_capability": arch_info["compute_capability"],
            "cuda_driver_version": arch_info["cuda_driver_version"],
            "cuda_runtime_version": arch_info["cuda_runtime_version"],
            "multi_processor_count": arch_info["multi_processor_count"],
            "total_vram_mb": round(arch_info["total_global_mem_bytes"] / 1048576.0, 2),
            "free_vram_mb": round(arch_info["free_global_mem_bytes"] / 1048576.0, 2),
        },
        "dispatch": {
            "active_path": arch_info["active_path_name"],
            "active_path_cc": arch_info["active_path_cc"],
            "force_path_env": arch_info["force_path_env"],
            "verification_tier": arch_info["verification_tier"],
            "emulated": arch_info["emulated"],
            "shared_mem_per_block_bytes": arch_info["shared_mem_per_block"],
            "shared_mem_optin_bytes": arch_info["shared_mem_per_block_optin"],
            "features": arch_info["features"],
        },
        "kernel_parity": kernel_results,
        "short_benchmark": bench_report,
    }
