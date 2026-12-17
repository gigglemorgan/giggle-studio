"""GGUF VRAM estimator and theoretical floor model for Giggle Engine.

Reads only GGUF metadata and tensor headers (no weight payload loading and no
CUDA initialization) to predict per-tag VRAM usage and compare against the
theoretical floor before loading a model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gguf

# Measured empty CUDA-context baseline on RTX 5070 (Driver 620.85.02 / CUDA 13.5):
# nvidia-smi per-process used_memory = 162 MiB.
DEFAULT_CUDA_CONTEXT_BYTES = 162 * 1024 * 1024

KV_TYPE_BPE: dict[str, float] = {
    "f16": 2.0,
    "fp16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

# Supported native weight types currently kept quantized in GPU VRAM
_NATIVE_QUANT_TYPES = {1, 6, 8, 12, 14}  # F16, Q5_0, Q8_0, Q4_K, Q6_K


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


def _kv_bpe(kv_type: str) -> float:
    key = kv_type.strip().lower()
    if key not in KV_TYPE_BPE:
        raise ValueError(f"Unsupported KV cache type '{kv_type}'. Choose from: f16, q8_0, q4_0")
    return KV_TYPE_BPE[key]


def _num_elements(shape: Any) -> int:
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


def estimate_vram(
    model_path: str | Path,
    n_ctx: int = 4096,
    kv_k: str = "f16",
    kv_v: str = "f16",
    *,
    embd_mode: str = "quantized",
    kv_tokens: int | None = None,
    cuda_context_bytes: int = DEFAULT_CUDA_CONTEXT_BYTES,
) -> dict[str, Any]:
    """Predict VRAM breakdown and theoretical floor from GGUF headers.

    Args:
        model_path: Path to GGUF file.
        n_ctx: Context capacity in tokens.
        kv_k: Key cache element type ('f16', 'q8_0', 'q4_0').
        kv_v: Value cache element type ('f16', 'q8_0', 'q4_0').
        embd_mode: 'f16_dequant' (M1b), 'quantized' (M2a.b), or 'host_pinned'.
        kv_tokens: Active tokens allocated in KV (defaults to n_ctx).
        cuda_context_bytes: Measured empty worker CUDA context overhead in bytes.
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    if n_ctx <= 0:
        raise ValueError("n_ctx must be positive")
    if embd_mode not in {"f16_dequant", "quantized", "host_pinned"}:
        raise ValueError(f"Unsupported embd_mode: {embd_mode}")

    effective_kv_tokens = n_ctx if kv_tokens is None else kv_tokens
    if effective_kv_tokens < 0 or effective_kv_tokens > n_ctx:
        raise ValueError("kv_tokens must be between 0 and n_ctx")

    k_bpe = _kv_bpe(kv_k)
    v_bpe = _kv_bpe(kv_v)

    reader = gguf.GGUFReader(str(path))
    arch = str(_get_field(reader, "general.architecture", "qwen2")).lower()
    hidden_size = int(_get_field(reader, f"{arch}.embedding_length", 896))
    num_heads = int(_get_field(reader, f"{arch}.attention.head_count", 14))
    num_kv_heads = int(_get_field(reader, f"{arch}.attention.head_count_kv", num_heads))
    intermediate_size = int(_get_field(reader, f"{arch}.feed_forward_length", 4864))
    num_layers = int(_get_field(reader, f"{arch}.block_count", 24))
    head_dim = int(_get_field(reader, f"{arch}.attention.key_length", hidden_size // num_heads))

    vocab_size = 0
    embd_gguf_bytes = 0
    embd_f16_bytes = 0
    embd_type_name = "unknown"
    output_type_name = "tied"
    has_output_weight = False
    weights_layer_bytes = 0
    weights_output_bytes = 0
    weights_by_type_floor: dict[str, dict[str, int]] = {}

    def _add_type_stat(type_name: str, n_bytes: int) -> None:
        entry = weights_by_type_floor.setdefault(type_name, {"tensors": 0, "bytes": 0})
        entry["tensors"] += 1
        entry["bytes"] += int(n_bytes)

    for t in reader.tensors:
        name = t.name
        t_type = int(t.tensor_type)
        t_type_name = t.tensor_type.name
        n_bytes = int(t.n_bytes)
        n_elem = _num_elements(t.shape)

        if name == "token_embd.weight":
            vocab_size = int(t.shape[1] if len(t.shape) > 1 else t.shape[0])
            embd_gguf_bytes = n_bytes
            embd_f16_bytes = n_elem * 2
            embd_type_name = t_type_name
        elif name == "output.weight":
            has_output_weight = True
            output_type_name = t_type_name
            stored = n_bytes if t_type in _NATIVE_QUANT_TYPES else n_elem * 2
            weights_output_bytes += stored
            _add_type_stat(t_type_name if t_type in _NATIVE_QUANT_TYPES else "F16(dequant)", stored)
        elif name == "output_norm.weight":
            stored = n_elem * 2 if t_type == 0 else n_bytes
            weights_output_bytes += stored
            _add_type_stat("F16(from F32)" if t_type == 0 else t_type_name, stored)
        elif name == "rope_freqs.weight":
            stored = n_elem * 4
            weights_output_bytes += stored
            _add_type_stat("F32", stored)
        elif name.startswith("blk."):
            if name.endswith(("_norm.weight", ".bias")):
                stored = n_elem * 2 if t_type == 0 else n_bytes
                weights_layer_bytes += stored
                _add_type_stat("F16(from F32)" if t_type == 0 else t_type_name, stored)
            else:
                stored = n_bytes if t_type in _NATIVE_QUANT_TYPES else n_elem * 2
                weights_layer_bytes += stored
                _add_type_stat(
                    t_type_name if t_type in _NATIVE_QUANT_TYPES else "F16(dequant)", stored
                )

    if vocab_size == 0:
        vocab_size = int(_get_field(reader, "tokenizer.ggml.tokens_count", 151936))

    effective_embd_mode = embd_mode
    if not has_output_weight and effective_embd_mode == "host_pinned":
        effective_embd_mode = "quantized"

    if effective_embd_mode == "f16_dequant":
        pred_embd_bytes = embd_f16_bytes
    elif effective_embd_mode == "quantized":
        pred_embd_bytes = embd_gguf_bytes
    else:
        pred_embd_bytes = 0

    floor_embd_bytes = 0 if effective_embd_mode == "host_pinned" else embd_gguf_bytes
    if floor_embd_bytes > 0:
        _add_type_stat(f"{embd_type_name}(embd)", floor_embd_bytes)

    # KV Cache: exact per-token bytes * active tokens
    kv_k_bytes_per_token = num_layers * num_kv_heads * head_dim * k_bpe
    kv_v_bytes_per_token = num_layers * num_kv_heads * head_dim * v_bpe
    kv_bytes_per_token = kv_k_bytes_per_token + kv_v_bytes_per_token
    kv_k_bytes = int(round(kv_k_bytes_per_token * effective_kv_tokens))
    kv_v_bytes = int(round(kv_v_bytes_per_token * effective_kv_tokens))
    kv_bytes = kv_k_bytes + kv_v_bytes

    # Static liveness scratch arena in GiggleModel (non-overlapping work + page tables; no d_logits)
    def _a256(n: int) -> int:
        return (n + 255) & ~255

    max_pages = (n_ctx + 15) // 16
    sz_x = _a256(hidden_size * 2)
    sz_norm = _a256(hidden_size * 2)
    sz_q = _a256(num_heads * head_dim * 2)
    sz_kv = _a256(num_kv_heads * head_dim * 2)
    sz_attn = sz_q + 2 * sz_kv + sz_q
    sz_mlp = 2 * _a256(intermediate_size * 2)
    sz_arg = _a256(256 * 4) + _a256(256 * 4) + _a256(4)
    sz_work = max(sz_attn, sz_mlp, sz_arg)
    sz_page_tbl = _a256(max_pages * 8)
    pred_scratch_bytes = sz_x + sz_norm + sz_work + 2 * sz_page_tbl

    # Theoretical scratch floor (non-overlapping decode activations + fused norm/lm_head/sampling)
    floor_scratch_bytes = (
        hidden_size * 2
        + num_heads * head_dim * 2
        + num_kv_heads * head_dim * 2
        + intermediate_size * 2
    ) * 2 + 4096

    pred_weights_total = pred_embd_bytes + weights_layer_bytes + weights_output_bytes
    floor_weights_total = floor_embd_bytes + weights_layer_bytes + weights_output_bytes

    pred_pool_total = pred_weights_total + kv_bytes + pred_scratch_bytes
    floor_pool_total = floor_weights_total + kv_bytes + floor_scratch_bytes

    pred_process_total = pred_pool_total + cuda_context_bytes
    floor_process_total = floor_pool_total + cuda_context_bytes

    pool_delta_bytes = pred_pool_total - floor_pool_total
    pool_delta_pct = (pool_delta_bytes / floor_pool_total * 100.0) if floor_pool_total > 0 else 0.0

    delta_bytes = pred_process_total - floor_process_total
    delta_pct = (delta_bytes / floor_process_total * 100.0) if floor_process_total > 0 else 0.0

    return {
        "model_path": str(path),
        "model_name": path.name,
        "file_size_bytes": path.stat().st_size,
        "config": {
            "architecture": arch,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "num_hidden_layers": num_layers,
            "vocab_size": vocab_size,
            "tied_embeddings": not has_output_weight,
            "embd_gguf_type": embd_type_name,
            "output_gguf_type": output_type_name,
            "n_ctx": n_ctx,
            "kv_tokens": effective_kv_tokens,
            "kv_k": kv_k.lower(),
            "kv_v": kv_v.lower(),
            "kv_k_bytes_per_token": kv_k_bytes_per_token,
            "kv_v_bytes_per_token": kv_v_bytes_per_token,
            "kv_bytes_per_token": kv_bytes_per_token,
            "embd_mode": effective_embd_mode,
        },
        "weights_by_type_floor": weights_by_type_floor,
        "formula": {
            "pool_floor": "W_embd + sum_t W_layer(t) + W_output + (L * n_kv * d_head * (BPE_K + BPE_V) * kv_tokens) + S_floor",
            "process_floor": "Pool_Floor + CUDA_Context",
            "kv_per_token_formula": f"{num_layers} * {num_kv_heads} * {head_dim} * ({k_bpe} + {v_bpe}) = {kv_bytes_per_token:.2f} B/tok",
            "scratch_floor_formula": f"(2*{hidden_size} + 2*{num_heads * head_dim} + 2*{num_kv_heads * head_dim} + 2*{intermediate_size})*2 + 4096 = {floor_scratch_bytes} B",
            "cuda_context_formula": f"empty worker primary context = {cuda_context_bytes} B ({cuda_context_bytes / (1024 * 1024):.1f} MiB)",
        },
        "predicted": {
            "weights_embd_bytes": pred_embd_bytes,
            "weights_layer_bytes": weights_layer_bytes,
            "weights_output_bytes": pred_weights_total - pred_embd_bytes - weights_layer_bytes,
            "weights_total_bytes": pred_weights_total,
            "kv_k_bytes": kv_k_bytes,
            "kv_v_bytes": kv_v_bytes,
            "kv_bytes": kv_bytes,
            "scratch_bytes": pred_scratch_bytes,
            "cuda_context_bytes": cuda_context_bytes,
            "other_bytes": 0,
            "pool_total_bytes": pred_pool_total,
            "process_total_bytes": pred_process_total,
        },
        "floor": {
            "weights_embd_bytes": floor_embd_bytes,
            "weights_layer_bytes": weights_layer_bytes,
            "weights_output_bytes": weights_output_bytes,
            "weights_total_bytes": floor_weights_total,
            "kv_k_bytes": kv_k_bytes,
            "kv_v_bytes": kv_v_bytes,
            "kv_bytes": kv_bytes,
            "scratch_bytes": floor_scratch_bytes,
            "cuda_context_bytes": cuda_context_bytes,
            "other_bytes": 0,
            "pool_total_bytes": floor_pool_total,
            "process_total_bytes": floor_process_total,
        },
        "delta_vs_floor": {
            "pool_bytes": pool_delta_bytes,
            "pool_pct": round(pool_delta_pct, 2),
            "bytes": delta_bytes,
            "pct": round(delta_pct, 2),
            "embd_dequant_overhead_bytes": pred_embd_bytes - floor_embd_bytes,
            "scratch_overhead_bytes": pred_scratch_bytes - floor_scratch_bytes,
        },
    }
