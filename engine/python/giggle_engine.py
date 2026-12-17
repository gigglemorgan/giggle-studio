"""Python ctypes bindings and high-level loader for Giggle Engine.

Provides direct access to Giggle Engine CUDA C++ inference engine.
"""

from __future__ import annotations

import ctypes
import logging
import math
import mmap
import os
from ctypes import (
    POINTER,
    Structure,
    c_bool,
    c_char,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_int64,
    c_size_t,
    c_uint32,
    c_uint64,
    c_void_p,
)
from pathlib import Path
from typing import Any

import gguf
import numpy as np

logger = logging.getLogger("giggle_engine")

ROPE_TYPE_NORM = 0
ROPE_TYPE_NEOX = 2

KV_TYPE_MAP: dict[str, int] = {
    "f16": 1,
    "fp16": 1,
    "q4_0": 2,
    "q8_0": 8,
}

SUPPORTED_ARCHITECTURES = frozenset({"qwen2", "llama"})

# Ensure CUDA lazy module loading before initializing CUDA runtime / primary context
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")

# Locate libgiggle_engine.so
LIB_PATHS = []
_env_lib = os.environ.get("GIGGLE_ENGINE_LIB")
if _env_lib:
    LIB_PATHS.append(Path(_env_lib))
LIB_PATHS.extend([
    Path(__file__).resolve().parent.parent / "build" / "libgiggle_engine.so",
    Path(__file__).resolve().parent.parent / "lib" / "libgiggle_engine.so",
])

_lib: ctypes.CDLL | None = None
for p in LIB_PATHS:
    if p.is_file():
        try:
            _lib = ctypes.CDLL(str(p))
            break
        except Exception as e:
            logger.warning("Failed to load libgiggle_engine from %s: %s", p, e)


def _require_lib() -> ctypes.CDLL:
    if _lib is None:
        raise RuntimeError(
            "libgiggle_engine.so not found or failed to load. Run CMake build first."
        )
    return _lib


class GiggleConfig(Structure):
    _fields_ = [
        ("architecture", c_char * 32),
        ("hidden_size", c_int32),
        ("intermediate_size", c_int32),
        ("num_attention_heads", c_int32),
        ("num_key_value_heads", c_int32),
        ("head_dim", c_int32),
        ("num_hidden_layers", c_int32),
        ("vocab_size", c_int32),
        ("rms_norm_eps", c_float),
        ("rope_freq_base", c_float),
        ("max_seq_len", c_int32),
        ("has_qkv_bias", c_bool),
        ("quant_type", c_char * 16),
        ("rope_type", c_int32),
        ("rope_freq_scale", c_float),
        ("kv_type_k", c_int32),
        ("kv_type_v", c_int32),
        ("prefill_chunk_size", c_int32),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture.decode("utf-8"),
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "num_hidden_layers": self.num_hidden_layers,
            "vocab_size": self.vocab_size,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_freq_base": self.rope_freq_base,
            "max_seq_len": self.max_seq_len,
            "has_qkv_bias": self.has_qkv_bias,
            "quant_type": self.quant_type.decode("utf-8"),
            "rope_type": self.rope_type,
            "rope_freq_scale": self.rope_freq_scale,
            "kv_type_k": self.kv_type_k,
            "kv_type_v": self.kv_type_v,
            "prefill_chunk_size": self.prefill_chunk_size,
        }


class GiggleVramBreakdown(Structure):
    _fields_ = [
        ("weights_embd_bytes", c_uint64),
        ("weights_layer_bytes", c_uint64),
        ("weights_output_bytes", c_uint64),
        ("kv_bytes", c_uint64),
        ("scratch_bytes", c_uint64),
        ("other_bytes", c_uint64),
        ("total_pool_bytes", c_uint64),
        ("peak_pool_bytes", c_uint64),
        ("pre_model_cuda_used_bytes", c_uint64),
        ("cuda_free_bytes", c_uint64),
        ("cuda_total_bytes", c_uint64),
        ("alloc_counts", c_uint32 * 6),
    ]

    def to_dict(self) -> dict[str, Any]:
        cuda_used = (
            int(self.cuda_total_bytes - self.cuda_free_bytes)
            if self.cuda_total_bytes >= self.cuda_free_bytes
            else 0
        )
        cuda_delta = (
            int(cuda_used - self.pre_model_cuda_used_bytes)
            if cuda_used >= self.pre_model_cuda_used_bytes
            else 0
        )
        return {
            "weights_embd_bytes": int(self.weights_embd_bytes),
            "weights_layer_bytes": int(self.weights_layer_bytes),
            "weights_output_bytes": int(self.weights_output_bytes),
            "weights_total_bytes": int(
                self.weights_embd_bytes + self.weights_layer_bytes + self.weights_output_bytes
            ),
            "kv_bytes": int(self.kv_bytes),
            "scratch_bytes": int(self.scratch_bytes),
            "other_bytes": int(self.other_bytes),
            "total_pool_bytes": int(self.total_pool_bytes),
            "peak_pool_bytes": int(self.peak_pool_bytes),
            "pre_model_cuda_used_bytes": int(self.pre_model_cuda_used_bytes),
            "cuda_free_bytes": int(self.cuda_free_bytes),
            "cuda_total_bytes": int(self.cuda_total_bytes),
            "cuda_used_bytes": cuda_used,
            "cuda_delta_bytes": cuda_delta,
            "alloc_counts": {
                "weights_embd": int(self.alloc_counts[0]),
                "weights_layer": int(self.alloc_counts[1]),
                "weights_output": int(self.alloc_counts[2]),
                "kv": int(self.alloc_counts[3]),
                "scratch": int(self.alloc_counts[4]),
                "other": int(self.alloc_counts[5]),
            },
        }


class GiggleRuntimeArchInfo(Structure):
    _fields_ = [
        ("device_name", c_char * 256),
        ("device_index", c_int32),
        ("cc_major", c_int32),
        ("cc_minor", c_int32),
        ("hw_cc", c_int32),
        ("active_path_cc", c_int32),
        ("cuda_driver_version", c_int32),
        ("cuda_runtime_version", c_int32),
        ("multi_processor_count", c_int32),
        ("total_global_mem_bytes", c_uint64),
        ("free_global_mem_bytes", c_uint64),
        ("shared_mem_per_block", c_uint64),
        ("shared_mem_per_block_optin", c_uint64),
        ("emulated", c_bool),
        ("has_cp_async", c_bool),
        ("has_native_bf16", c_bool),
        ("has_dp4a", c_bool),
        ("has_fp8_tc", c_bool),
        ("has_fp4_tc", c_bool),
        ("active_path_name", c_char * 16),
        ("force_path_env", c_char * 32),
    ]

    def to_dict(self) -> dict[str, Any]:
        drv = int(self.cuda_driver_version)
        rt = int(self.cuda_runtime_version)
        return {
            "device_name": self.device_name.decode("utf-8", errors="replace"),
            "device_index": int(self.device_index),
            "compute_capability": f"sm_{self.cc_major}{self.cc_minor}",
            "hw_cc": int(self.hw_cc),
            "active_path_cc": int(self.active_path_cc),
            "active_path_name": self.active_path_name.decode("utf-8", errors="replace"),
            "force_path_env": self.force_path_env.decode("utf-8", errors="replace"),
            "emulated": bool(self.emulated),
            "verification_tier": "emulated" if self.emulated else "hardware",
            "cuda_driver_version": f"{drv // 1000}.{(drv % 1000) // 10}",
            "cuda_runtime_version": f"{rt // 1000}.{(rt % 1000) // 10}",
            "multi_processor_count": int(self.multi_processor_count),
            "total_global_mem_bytes": int(self.total_global_mem_bytes),
            "free_global_mem_bytes": int(self.free_global_mem_bytes),
            "shared_mem_per_block": int(self.shared_mem_per_block),
            "shared_mem_per_block_optin": int(self.shared_mem_per_block_optin),
            "features": {
                "cp_async": bool(self.has_cp_async),
                "native_bf16": bool(self.has_native_bf16),
                "dp4a": bool(self.has_dp4a),
                "fp8_tc": bool(self.has_fp8_tc),
                "fp4_tc": bool(self.has_fp4_tc),
            },
        }


PROFILE_CATEGORIES = (
    "embd_lookup",
    "rmsnorm",
    "q_proj",
    "k_proj",
    "v_proj",
    "rope_kv",
    "attention",
    "o_proj",
    "gate_proj",
    "up_proj",
    "swiglu",
    "down_proj",
    "lm_head_argmax",
)


class GiggleDecodeProfile(Structure):
    _fields_ = [
        ("avg_ms", c_double * 13),
        ("bytes_per_token", c_uint64 * 13),
        ("calls_per_token", c_uint32 * 13),
        ("quant_mask", c_uint32 * 13),
        ("total_gpu_ms_per_tok", c_double),
        ("wall_ms_per_tok", c_double),
        ("profiled_tokens", c_int32),
    ]


if _lib is not None:
    _lib.giggle_create_model.argtypes = [POINTER(GiggleConfig), c_int32]
    _lib.giggle_create_model.restype = c_void_p

    _lib.giggle_reserve_weight_arena.argtypes = [c_void_p, c_size_t, c_size_t, c_size_t]
    _lib.giggle_reserve_weight_arena.restype = c_bool

    _lib.giggle_set_tensor.argtypes = [
        c_void_p,
        c_char_p,
        c_int32,
        c_void_p,
        c_size_t,
        POINTER(c_int64),
        c_int32,
    ]
    _lib.giggle_set_tensor.restype = c_bool

    _lib.giggle_set_host_tensor.argtypes = [
        c_void_p,
        c_char_p,
        c_int32,
        c_void_p,
        c_size_t,
        POINTER(c_int64),
        c_int32,
    ]
    _lib.giggle_set_host_tensor.restype = c_bool

    _lib.giggle_finalize_model.argtypes = [c_void_p]
    _lib.giggle_finalize_model.restype = c_bool

    _lib.giggle_free_model.argtypes = [c_void_p]
    _lib.giggle_free_model.restype = None

    _lib.giggle_get_config.argtypes = [c_void_p, POINTER(GiggleConfig)]
    _lib.giggle_get_config.restype = c_bool

    _lib.giggle_reset_kv_cache.argtypes = [c_void_p]
    _lib.giggle_reset_kv_cache.restype = None

    _lib.giggle_release_kv_cache.argtypes = [c_void_p]
    _lib.giggle_release_kv_cache.restype = None

    _lib.giggle_prefill.argtypes = [
        c_void_p,
        POINTER(c_int32),
        c_int32,
        POINTER(c_float),
    ]
    _lib.giggle_prefill.restype = c_bool

    _lib.giggle_prefill_sample.argtypes = [
        c_void_p,
        POINTER(c_int32),
        c_int32,
        POINTER(c_float),
    ]
    _lib.giggle_prefill_sample.restype = c_int32

    _lib.giggle_decode_step.argtypes = [
        c_void_p,
        c_int32,
        c_int32,
        POINTER(c_float),
    ]
    _lib.giggle_decode_step.restype = c_int32

    _lib.giggle_get_vram_usage.argtypes = [c_void_p]
    _lib.giggle_get_vram_usage.restype = c_size_t

    _lib.giggle_get_vram_breakdown.argtypes = [c_void_p, POINTER(GiggleVramBreakdown)]
    _lib.giggle_get_vram_breakdown.restype = c_bool

    _lib.giggle_cuda_init_context.argtypes = []
    _lib.giggle_cuda_init_context.restype = c_bool

    _lib.giggle_get_cuda_mem_info.argtypes = [POINTER(c_size_t), POINTER(c_size_t)]
    _lib.giggle_get_cuda_mem_info.restype = c_bool

    _lib.giggle_get_runtime_arch_info.argtypes = [POINTER(GiggleRuntimeArchInfo)]
    _lib.giggle_get_runtime_arch_info.restype = c_bool

    _lib.giggle_measure_d2d_bandwidth.argtypes = [c_size_t, c_int32, POINTER(c_double), POINTER(c_double)]
    _lib.giggle_measure_d2d_bandwidth.restype = c_bool

    _lib.giggle_profile_decode.argtypes = [c_void_p, c_int32, c_int32, POINTER(GiggleDecodeProfile)]
    _lib.giggle_profile_decode.restype = c_bool


def cuda_init_context() -> bool:
    """Explicitly initialize the primary CUDA context."""
    lib = _require_lib()
    return bool(lib.giggle_cuda_init_context())


def cuda_mem_get_info() -> tuple[int, int]:
    """Return (free_bytes, total_bytes) from cudaMemGetInfo."""
    if _lib is None:
        raise RuntimeError("libgiggle_engine.so is not loaded")
    free_b = c_size_t()
    total_b = c_size_t()
    if not _lib.giggle_get_cuda_mem_info(ctypes.byref(free_b), ctypes.byref(total_b)):
        raise RuntimeError("cudaMemGetInfo failed")
    return int(free_b.value), int(total_b.value)


def get_runtime_arch_info() -> dict[str, Any]:
    """Inspect active GPU compute capability, driver/runtime versions, and dispatch path."""
    lib = _require_lib()
    info = GiggleRuntimeArchInfo()
    if not lib.giggle_get_runtime_arch_info(ctypes.byref(info)):
        raise RuntimeError(
            "GPU compute capability < sm_75 or invalid GIGGLE_FORCE_PATH override"
        )
    return info.to_dict()


def measure_d2d_bandwidth(buffer_mb: int = 128, iters: int = 50) -> dict[str, float]:
    """Measure achievable GPU D2D copy bandwidth (kernel uint4 copy & cudaMemcpyAsync)."""
    lib = _require_lib()
    kern_gbps = c_double()
    memcpy_gbps = c_double()
    ok = lib.giggle_measure_d2d_bandwidth(
        c_size_t(buffer_mb * 1024 * 1024),
        c_int32(iters),
        ctypes.byref(kern_gbps),
        ctypes.byref(memcpy_gbps),
    )
    if not ok:
        raise RuntimeError("giggle_measure_d2d_bandwidth failed")
    return {
        "buffer_mb": float(buffer_mb),
        "iters": float(iters),
        "kernel_uint4_gbps": float(kern_gbps.value),
        "cuda_memcpy_d2d_gbps": float(memcpy_gbps.value),
        "peak_gbps": float(max(kern_gbps.value, memcpy_gbps.value)),
    }


def _get_field(reader: gguf.GGUFReader, key: str, default: Any = None) -> Any:
    field = reader.get_field(key)
    if field is None:
        return default
    val = field.parts[-1]
    if isinstance(val, (bytes, bytearray)):
        return bytes(val).decode("utf-8", errors="replace")
    if hasattr(val, "dtype") and str(val.dtype).startswith("uint8"):
        try:
            return bytes(val).decode("utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(val, "__len__") and len(val) == 1:
        return val[0]
    return val


def compute_llama3_rope_factors(
    head_dim: int,
    rope_base: float,
    factor: float = 8.0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    old_context_len: int = 8192,
) -> np.ndarray:
    """Compute per-frequency divisor factors matching Llama 3.1 RoPE scaling."""
    half_dim = head_dim // 2
    factors = np.ones(half_dim, dtype=np.float32)
    low_wavelen = old_context_len / low_freq_factor
    high_wavelen = old_context_len / high_freq_factor
    for i in range(half_dim):
        inv_freq = 1.0 / (rope_base ** ((2.0 * i) / head_dim))
        wavelen = 2.0 * math.pi / inv_freq
        if wavelen < high_wavelen:
            factors[i] = 1.0
        elif wavelen > low_wavelen:
            factors[i] = factor
        else:
            smooth = (old_context_len / wavelen - low_freq_factor) / (
                high_freq_factor - low_freq_factor
            )
            # inv_freq_scaled = (1 - smooth) * inv_freq / factor + smooth * inv_freq
            # divisor = inv_freq / inv_freq_scaled
            ratio = (1.0 - smooth) / factor + smooth
            factors[i] = 1.0 / ratio
    return factors


class GiggleEngine:
    """High-level Python wrapper for Giggle Engine inference."""

    def __init__(
        self,
        model_path: str | Path,
        precision: str = "f16",
        max_seq_len: int = 2048,
        limit_layers: int | None = None,
        host_embd: bool = False,
        kv_k: str = "f16",
        kv_v: str = "f16",
        prefill_chunk_size: int = 256,
    ) -> None:
        self._lib = _require_lib()
        self._handle: Any = None
        self._kept_reader: gguf.GGUFReader | None = None
        self._embd_host_view: np.ndarray | None = None

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.precision = precision.lower()
        self.max_seq_len = max_seq_len
        self.host_embd = host_embd
        self.kv_k = kv_k.strip().lower()
        self.kv_v = kv_v.strip().lower()
        if self.kv_k not in KV_TYPE_MAP or self.kv_v not in KV_TYPE_MAP:
            raise ValueError(
                f"Unsupported KV type (kv_k={kv_k}, kv_v={kv_v}); choose f16, q8_0, or q4_0"
            )

        reader = gguf.GGUFReader(str(self.model_path))
        arch = str(_get_field(reader, "general.architecture", "qwen2")).lower()
        if arch not in SUPPORTED_ARCHITECTURES:
            raise RuntimeError(
                f"Desteklenmeyen model mimarisi: '{arch}'. "
                "giggle-engine şu anda yalnızca qwen2 ve llama mimarilerini destekliyor; "
                "lütfen model yükleme penceresinden llama.cpp backend'ini manuel seçin."
            )

        hidden_size = int(_get_field(reader, f"{arch}.embedding_length", 896))
        num_heads = int(_get_field(reader, f"{arch}.attention.head_count", 14))
        num_kv_heads = int(_get_field(reader, f"{arch}.attention.head_count_kv", num_heads))
        intermediate_size = int(_get_field(reader, f"{arch}.feed_forward_length", 4864))
        num_layers = int(_get_field(reader, f"{arch}.block_count", 24))
        head_dim = int(_get_field(reader, f"{arch}.attention.key_length", hidden_size // num_heads))

        rms_eps = float(_get_field(reader, f"{arch}.attention.layer_norm_rms_epsilon", 1e-6))
        rope_base = float(
            _get_field(
                reader,
                f"{arch}.rope.freq_base",
                500000.0 if arch == "llama" else 1000000.0,
            )
        )
        rope_type = ROPE_TYPE_NORM if arch == "llama" else ROPE_TYPE_NEOX

        if limit_layers is not None:
            num_layers = min(num_layers, limit_layers)

        tensor_names = {t.name for t in reader.tensors}
        has_qkv_bias = "blk.0.attn_q.bias" in tensor_names
        has_output_weight = "output.weight" in tensor_names
        if self.host_embd and not has_output_weight:
            logger.info("Tied output.weight detected; keeping token_embd.weight quantized in VRAM.")
            self.host_embd = False

        vocab_size = 151936
        for t in reader.tensors:
            if t.name == "token_embd.weight":
                vocab_size = int(t.shape[1] if len(t.shape) > 1 else t.shape[0])
                break

        cfg = GiggleConfig()
        cfg.architecture = arch.encode("utf-8")[:31]
        cfg.hidden_size = hidden_size
        cfg.intermediate_size = intermediate_size
        cfg.num_attention_heads = num_heads
        cfg.num_key_value_heads = num_kv_heads
        cfg.head_dim = head_dim
        cfg.num_hidden_layers = num_layers
        cfg.vocab_size = vocab_size
        cfg.rms_norm_eps = rms_eps
        cfg.rope_freq_base = rope_base
        cfg.max_seq_len = max_seq_len
        cfg.has_qkv_bias = has_qkv_bias
        cfg.quant_type = precision.upper().encode("utf-8")[:15]
        cfg.rope_type = rope_type
        cfg.rope_freq_scale = 1.0
        cfg.kv_type_k = KV_TYPE_MAP[self.kv_k]
        cfg.kv_type_v = KV_TYPE_MAP[self.kv_v]
        cfg.prefill_chunk_size = int(prefill_chunk_size)

        self._handle = self._lib.giggle_create_model(ctypes.byref(cfg), max_seq_len)
        if not self._handle:
            raise RuntimeError(f"Failed to create model in Giggle Engine: {self.model_path}")

        self.config = cfg.to_dict()
        self._load_tensors(reader, num_layers, arch, head_dim, rope_base)
        mm = getattr(getattr(reader, "data", None), "base", None)
        if isinstance(mm, mmap.mmap) and hasattr(mm, "madvise"):
            try:
                mm.madvise(mmap.MADV_DONTNEED)
            except OSError:
                pass
        if self._embd_host_view is not None:
            self._kept_reader = reader
        else:
            del reader

        ok = self._lib.giggle_finalize_model(self._handle)
        if not ok:
            raise RuntimeError("Failed to finalize Giggle Engine model setup")

    @staticmethod
    def _dequantize_tensor_f16(t: gguf.ReaderTensor) -> np.ndarray:
        """Dequantize a GGUF tensor to contiguous float16 without large FP32 temporaries."""
        t_type = int(t.tensor_type)
        if t_type == 0:
            return np.ascontiguousarray(t.data.astype(np.float16))
        if t_type == 1:
            return np.ascontiguousarray(t.data)

        chunk_rows = 8192
        if t.data.ndim == 2 and len(t.shape) == 2 and t.data.shape[0] > chunk_rows:
            rows = int(t.data.shape[0])
            cols = int(t.shape[0])
            out = np.empty((rows, cols), dtype=np.float16)
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                deq = gguf.quants.dequantize(t.data[r0:r1], t.tensor_type)
                out[r0:r1] = deq.astype(np.float16, copy=False)
                del deq
            return out

        deq = gguf.quants.dequantize(t.data, t.tensor_type)
        return np.ascontiguousarray(deq.astype(np.float16))

    def _load_tensors(
        self,
        reader: gguf.GGUFReader,
        num_layers: int,
        arch: str,
        head_dim: int,
        rope_base: float,
    ) -> None:
        """Upload model tensors to coalesced GPU arenas without holding host copies."""
        has_rope_freqs = False
        mm = getattr(getattr(reader, "data", None), "base", None)

        def _align256(n: int) -> int:
            return (n + 255) & ~255

        embd_arena = 0
        layer_arena = 0
        output_arena = 0
        for t in reader.tensors:
            name = t.name
            if name.startswith("blk."):
                parts = name.split(".")
                if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) >= num_layers:
                    continue
            t_type = int(t.tensor_type)
            n_elem = int(t.n_elements)
            if self.precision == "f16" and name != "rope_freqs.weight":
                dev_b = n_elem * 2
            elif t_type in (0, 1):
                dev_b = n_elem * (4 if name == "rope_freqs.weight" else 2)
            elif t_type in (6, 8, 12, 14):
                dev_b = int(t.n_bytes)
            else:
                dev_b = n_elem * 2

            if name == "token_embd.weight":
                if not (self.host_embd and t_type in (0, 1, 6, 8, 12, 14)):
                    embd_arena += _align256(dev_b)
            elif name in ("output_norm.weight", "rope_freqs.weight", "output.weight"):
                output_arena += _align256(dev_b)
            elif name.startswith("blk."):
                layer_arena += _align256(dev_b)

        if not has_rope_freqs and not any(t.name == "rope_freqs.weight" for t in reader.tensors):
            scaling_type = str(_get_field(reader, f"{arch}.rope.scaling.type", "")).lower()
            if scaling_type == "llama3":
                output_arena += _align256((head_dim // 2) * 4)

        self._lib.giggle_reserve_weight_arena(
            self._handle,
            c_size_t(embd_arena),
            c_size_t(layer_arena),
            c_size_t(output_arena),
        )

        for idx, t in enumerate(reader.tensors):
            name = t.name

            if name.startswith("blk."):
                parts = name.split(".")
                if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) >= num_layers:
                    continue

            t_type = int(t.tensor_type)
            shape = list(t.shape)
            shape_arr = (c_int64 * len(shape))(*shape)

            if name == "rope_freqs.weight":
                has_rope_freqs = True
                arr_f32 = np.ascontiguousarray(
                    gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
                    if t_type != 0
                    else t.data.astype(np.float32)
                )
                self._lib.giggle_set_tensor(
                    self._handle,
                    name.encode("utf-8"),
                    c_int32(0),
                    c_void_p(arr_f32.ctypes.data),
                    c_size_t(arr_f32.nbytes),
                    shape_arr,
                    c_int32(len(shape)),
                )
                del arr_f32
                continue

            if self.precision == "f16":
                data_f16 = self._dequantize_tensor_f16(t)
                self._lib.giggle_set_tensor(
                    self._handle,
                    name.encode("utf-8"),
                    c_int32(1),
                    c_void_p(data_f16.ctypes.data),
                    c_size_t(data_f16.nbytes),
                    shape_arr,
                    c_int32(len(shape)),
                )
                del data_f16
            elif name == "token_embd.weight" and self.host_embd and t_type in (0, 1, 6, 8, 12, 14):
                # Keep input embedding table in mmap host memory; only needed rows are staged
                view = t.data if t.data.flags["C_CONTIGUOUS"] else np.ascontiguousarray(t.data)
                self._embd_host_view = view
                ok_host = self._lib.giggle_set_host_tensor(
                    self._handle,
                    name.encode("utf-8"),
                    c_int32(t_type),
                    c_void_p(view.ctypes.data),
                    c_size_t(view.nbytes),
                    shape_arr,
                    c_int32(len(shape)),
                )
                if not ok_host:
                    raise RuntimeError("Failed to register host token_embd.weight")
            else:
                if t_type in (0, 1):
                    data_f16 = self._dequantize_tensor_f16(t)
                    self._lib.giggle_set_tensor(
                        self._handle,
                        name.encode("utf-8"),
                        c_int32(1),
                        c_void_p(data_f16.ctypes.data),
                        c_size_t(data_f16.nbytes),
                        shape_arr,
                        c_int32(len(shape)),
                    )
                    del data_f16
                elif t_type in (6, 8, 12, 14):
                    raw_data = np.ascontiguousarray(t.data)
                    self._lib.giggle_set_tensor(
                        self._handle,
                        name.encode("utf-8"),
                        c_int32(t_type),
                        c_void_p(raw_data.ctypes.data),
                        c_size_t(raw_data.nbytes),
                        shape_arr,
                        c_int32(len(shape)),
                    )
                    del raw_data
                else:
                    data_f16 = self._dequantize_tensor_f16(t)
                    self._lib.giggle_set_tensor(
                        self._handle,
                        name.encode("utf-8"),
                        c_int32(1),
                        c_void_p(data_f16.ctypes.data),
                        c_size_t(data_f16.nbytes),
                        shape_arr,
                        c_int32(len(shape)),
                    )
                    del data_f16

            if idx > 0 and idx % 40 == 0 and isinstance(mm, mmap.mmap) and hasattr(mm, "madvise"):
                try:
                    mm.madvise(mmap.MADV_DONTNEED)
                except OSError:
                    pass

        if not has_rope_freqs:
            scaling_type = str(_get_field(reader, f"{arch}.rope.scaling.type", "")).lower()
            if scaling_type == "llama3":
                factor = float(_get_field(reader, f"{arch}.rope.scaling.factor", 8.0))
                orig_ctx = int(
                    _get_field(reader, f"{arch}.rope.scaling.original_context_length", 8192)
                )
                factors = compute_llama3_rope_factors(
                    head_dim=head_dim,
                    rope_base=rope_base,
                    factor=factor,
                    old_context_len=orig_ctx,
                )
                shape_arr = (c_int64 * 1)(len(factors))
                self._lib.giggle_set_tensor(
                    self._handle,
                    b"rope_freqs.weight",
                    c_int32(0),
                    c_void_p(factors.ctypes.data),
                    c_size_t(factors.nbytes),
                    shape_arr,
                    c_int32(1),
                )

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None) and getattr(self, "_lib", None):
            self._lib.giggle_free_model(self._handle)
            self._handle = None
        self._embd_host_view = None
        self._kept_reader = None

    @property
    def vram_usage_bytes(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.giggle_get_vram_usage(self._handle))

    def get_vram_breakdown(self) -> dict[str, Any]:
        """Return tagged VRAM pool accounting breakdown for the loaded model."""
        if not self._handle:
            raise RuntimeError("Model is closed")
        bd = GiggleVramBreakdown()
        if not self._lib.giggle_get_vram_breakdown(self._handle, ctypes.byref(bd)):
            raise RuntimeError("giggle_get_vram_breakdown failed")
        return bd.to_dict()

    def profile_decode(
        self, prompt_len: int = 32, profile_tokens: int = 64
    ) -> dict[str, Any]:
        """Measure per-kernel cudaEvent latency and achieved GB/s across decode steps."""
        if not self._handle:
            raise RuntimeError("Model is closed")
        prof = GiggleDecodeProfile()
        if not self._lib.giggle_profile_decode(
            self._handle, c_int32(prompt_len), c_int32(profile_tokens), ctypes.byref(prof)
        ):
            raise RuntimeError("giggle_profile_decode failed")
        type_names = {1: "F16", 6: "Q5_0", 8: "Q8_0", 12: "Q4_K", 14: "Q6_K"}
        categories = []
        for idx, name in enumerate(PROFILE_CATEGORIES):
            avg_ms = float(prof.avg_ms[idx])
            bpt = int(prof.bytes_per_token[idx])
            gbps = (float(bpt) / (avg_ms * 1e6)) if avg_ms > 0.0 else 0.0
            qmask = int(prof.quant_mask[idx])
            qtypes = [tname for tid, tname in type_names.items() if qmask & (1 << tid)]
            categories.append({
                "category": name,
                "calls_per_token": int(prof.calls_per_token[idx]),
                "quant_types": "+".join(qtypes) if qtypes else "-",
                "avg_ms": avg_ms,
                "pct_gpu_time": (
                    (avg_ms / float(prof.total_gpu_ms_per_tok)) * 100.0
                    if prof.total_gpu_ms_per_tok > 0
                    else 0.0
                ),
                "bytes_per_token": bpt,
                "achieved_gbps": gbps,
            })
        return {
            "prompt_len": prompt_len,
            "profiled_tokens": int(prof.profiled_tokens),
            "total_gpu_ms_per_tok": float(prof.total_gpu_ms_per_tok),
            "wall_ms_per_tok": float(prof.wall_ms_per_tok),
            "categories": categories,
        }

    def reset_kv_cache(self) -> None:
        if not self._handle:
            raise RuntimeError("Model is closed")
        self._lib.giggle_reset_kv_cache(self._handle)

    def release_kv_cache(self) -> None:
        if not self._handle:
            raise RuntimeError("Model is closed")
        self._lib.giggle_release_kv_cache(self._handle)

    def prefill(self, tokens: list[int], return_logits: bool = False) -> np.ndarray | None:
        if not self._handle:
            raise RuntimeError("Model is closed")
        arr = (c_int32 * len(tokens))(*tokens)
        out_logits = None
        logits_ptr = None
        if return_logits:
            out_logits = np.zeros(self.config["vocab_size"], dtype=np.float32)
            logits_ptr = out_logits.ctypes.data_as(POINTER(c_float))

        ok = self._lib.giggle_prefill(self._handle, arr, len(tokens), logits_ptr)
        if not ok:
            raise RuntimeError("Prefill failed")
        return out_logits

    def prefill_sample(
        self, tokens: list[int], return_logits: bool = False
    ) -> tuple[int, np.ndarray | None]:
        """Prefill prompt tokens and return (first_greedy_token, optional_logits)."""
        if not self._handle:
            raise RuntimeError("Model is closed")
        if not tokens:
            raise ValueError("Cannot prefill empty token list")
        arr = (c_int32 * len(tokens))(*tokens)
        out_logits = None
        logits_ptr = None
        if return_logits:
            out_logits = np.zeros(self.config["vocab_size"], dtype=np.float32)
            logits_ptr = out_logits.ctypes.data_as(POINTER(c_float))

        next_tok = self._lib.giggle_prefill_sample(self._handle, arr, len(tokens), logits_ptr)
        if next_tok < 0:
            raise RuntimeError("Prefill failed")
        return int(next_tok), out_logits

    def decode_step(
        self, token_id: int, pos: int, return_logits: bool = False
    ) -> tuple[int, np.ndarray | None]:
        if not self._handle:
            raise RuntimeError("Model is closed")

        out_logits = None
        logits_ptr = None
        if return_logits:
            out_logits = np.zeros(self.config["vocab_size"], dtype=np.float32)
            logits_ptr = out_logits.ctypes.data_as(POINTER(c_float))

        next_tok = self._lib.giggle_decode_step(
            self._handle, c_int32(token_id), c_int32(pos), logits_ptr
        )
        return int(next_tok), out_logits

    def generate(self, prompt_tokens: list[int], max_new_tokens: int = 128) -> list[int]:
        """Generate tokens autoregressively from a prompt without duplicating the last prompt token."""
        if not prompt_tokens or max_new_tokens <= 0:
            return []

        self.reset_kv_cache()
        first_tok, _ = self.prefill_sample(prompt_tokens, return_logits=False)
        generated = [first_tok]

        cur_token = first_tok
        cur_pos = len(prompt_tokens)
        for _ in range(max_new_tokens - 1):
            next_tok, _ = self.decode_step(cur_token, cur_pos)
            generated.append(next_tok)
            cur_token = next_tok
            cur_pos += 1

        return generated
