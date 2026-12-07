"""Loader to instantiate ReferenceCausalLM from a GGUF file.

Extracts architecture metadata, dequantizes quantized weights (Q4_K, Q6_K, Q8_0, etc.)
to FP32, and binds them into PyTorch parameters.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import mmap
from pathlib import Path
from typing import Any

import gguf
import torch

from engine.reference.model import ModelConfig, ReferenceCausalLM

logger = logging.getLogger("giggle_engine.loader")


def get_field_val(reader: gguf.GGUFReader, key: str, default: Any = None) -> Any:
    """Extract a metadata field value from GGUFReader."""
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


def parse_model_config(reader: gguf.GGUFReader) -> ModelConfig:
    """Parse GGUF metadata into a ModelConfig instance."""
    arch = str(get_field_val(reader, "general.architecture", "qwen2")).lower()

    hidden_size = int(get_field_val(reader, f"{arch}.embedding_length", 896))
    num_heads = int(get_field_val(reader, f"{arch}.attention.head_count", 14))
    num_kv_heads = int(get_field_val(reader, f"{arch}.attention.head_count_kv", num_heads))
    intermediate_size = int(get_field_val(reader, f"{arch}.feed_forward_length", 4864))
    num_layers = int(get_field_val(reader, f"{arch}.block_count", 24))

    head_dim = int(get_field_val(reader, f"{arch}.attention.key_length", hidden_size // num_heads))
    rms_eps = float(get_field_val(reader, f"{arch}.attention.layer_norm_rms_epsilon", 1e-6))
    rope_base = float(
        get_field_val(
            reader,
            f"{arch}.rope.freq_base",
            500000.0 if arch == "llama" else 1000000.0,
        )
    )
    rope_type = 0 if arch == "llama" else 2
    ctx_len = int(get_field_val(reader, f"{arch}.context_length", 32768))

    tensor_map = {t.name: t for t in reader.tensors}
    has_qkv_bias = "blk.0.attn_q.bias" in tensor_map

    rope_freq_factors: list[float] | None = None
    if "rope_freqs.weight" in tensor_map:
        rope_freq_factors = [
            float(x) for x in load_tensor_data(tensor_map["rope_freqs.weight"]).tolist()
        ]
    elif str(get_field_val(reader, f"{arch}.rope.scaling.type", "")).lower() == "llama3":
        from engine.python.giggle_engine import compute_llama3_rope_factors

        factor = float(get_field_val(reader, f"{arch}.rope.scaling.factor", 8.0))
        orig_ctx = int(get_field_val(reader, f"{arch}.rope.scaling.original_context_length", 8192))
        rope_freq_factors = [
            float(x)
            for x in compute_llama3_rope_factors(
                head_dim=head_dim,
                rope_base=rope_base,
                factor=factor,
                old_context_len=orig_ctx,
            ).tolist()
        ]

    vocab_size = 151936
    if "token_embd.weight" in tensor_map:
        t = tensor_map["token_embd.weight"]
        vocab_size = int(t.shape[1] if len(t.shape) > 1 else t.shape[0])

    return ModelConfig(
        architecture=arch,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        num_hidden_layers=num_layers,
        vocab_size=vocab_size,
        rms_norm_eps=rms_eps,
        rope_freq_base=rope_base,
        max_position_embeddings=ctx_len,
        has_qkv_bias=has_qkv_bias,
        rope_type=rope_type,
        rope_freq_factors=rope_freq_factors,
    )


def load_tensor_data(tensor: gguf.ReaderTensor) -> torch.Tensor:
    """Dequantize or copy tensor data into a float32 PyTorch tensor."""
    # tensor_type: 0 is F32, 1 is F16
    if tensor.tensor_type == 0:
        arr = tensor.data.astype("float32")
    elif tensor.tensor_type == 1:
        arr = tensor.data.astype("float16").astype("float32")
    else:
        # Quantized type (Q4_K, Q6_K, Q8_0, etc.)
        arr = gguf.quants.dequantize(tensor.data, tensor.tensor_type).astype("float32")

    return torch.from_numpy(arr)


def load_reference_model(
    model_path: str | Path,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    limit_layers: int | None = None,
) -> tuple[ReferenceCausalLM, ModelConfig]:
    """Load a GGUF file into the pure PyTorch ReferenceCausalLM model.

    Args:
        model_path: Path to the .gguf model file.
        device: PyTorch device ('cpu' or 'cuda').
        dtype: Desired parameter dtype.
        limit_layers: If set, only loads up to N layers (useful for testing).

    Returns:
        (model, config)
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"GGUF model file not found: {path}")

    reader = gguf.GGUFReader(str(path))
    config = parse_model_config(reader)

    if limit_layers is not None:
        config.num_hidden_layers = min(config.num_hidden_layers, limit_layers)

    # Instantiate on meta device first so we never allocate full FP32 weights in host RAM or VRAM
    with torch.device("meta"):
        model = ReferenceCausalLM(config)
    model = model.to(dtype=dtype).to_empty(device=device)
    for layer in model.layers:
        layer.attn.rotary_emb.reset_parameters(device=device)

    # Index tensors by name
    tensor_map = {t.name: t for t in reader.tensors}

    def _release_host_memory() -> None:
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass

    reader_mm = getattr(getattr(reader, "data", None), "base", None)

    def _madvise_dontneed(mm_obj: Any) -> None:
        if isinstance(mm_obj, mmap.mmap) and hasattr(mm_obj, "madvise"):
            try:
                mm_obj.madvise(mmap.MADV_DONTNEED)
            except OSError:
                pass

    def _dequant_chunk(raw_data: Any, tensor_type: int, target_dtype: torch.dtype) -> torch.Tensor:
        if tensor_type == 0:
            arr = raw_data.astype("float32")
        elif tensor_type == 1:
            arr = raw_data.astype("float16") if target_dtype == torch.float16 else raw_data.astype("float32")
        else:
            arr = gguf.quants.dequantize(raw_data, tensor_type)
            arr = arr.astype("float16" if target_dtype == torch.float16 else "float32", copy=False)
        return torch.from_numpy(arr).to(dtype=target_dtype)

    def _copy_tensor(dst: torch.Tensor, t_map: dict[str, gguf.ReaderTensor], key: str) -> None:
        tensor = t_map[key]
        chunk_rows = 8192
        if (
            tensor.data.ndim == 2
            and dst.ndim == 2
            and tensor.data.shape[0] == dst.shape[0]
            and dst.shape[0] > chunk_rows
        ):
            total_rows = dst.shape[0]
            for r0 in range(0, total_rows, chunk_rows):
                r1 = min(r0 + chunk_rows, total_rows)
                t_chunk = _dequant_chunk(tensor.data[r0:r1], tensor.tensor_type, dtype)
                dst.data[r0:r1].copy_(t_chunk, non_blocking=False)
                del t_chunk
        else:
            t = _dequant_chunk(tensor.data, tensor.tensor_type, dtype)
            dst.data.copy_(t, non_blocking=False)
            del t

    # Load Embeddings
    if "token_embd.weight" in tensor_map:
        _copy_tensor(model.token_embd.weight, tensor_map, "token_embd.weight")

    # Load Layers
    for i in range(config.num_hidden_layers):
        layer = model.layers[i]

        # Norms
        attn_norm_key = f"blk.{i}.attn_norm.weight"
        if attn_norm_key in tensor_map:
            _copy_tensor(layer.attn_norm.weight, tensor_map, attn_norm_key)

        ffn_norm_key = f"blk.{i}.ffn_norm.weight"
        if ffn_norm_key in tensor_map:
            _copy_tensor(layer.ffn_norm.weight, tensor_map, ffn_norm_key)

        # Attention weights
        q_weight_key = f"blk.{i}.attn_q.weight"
        if q_weight_key in tensor_map:
            _copy_tensor(layer.attn.q_proj.weight, tensor_map, q_weight_key)

        k_weight_key = f"blk.{i}.attn_k.weight"
        if k_weight_key in tensor_map:
            _copy_tensor(layer.attn.k_proj.weight, tensor_map, k_weight_key)

        v_weight_key = f"blk.{i}.attn_v.weight"
        if v_weight_key in tensor_map:
            _copy_tensor(layer.attn.v_proj.weight, tensor_map, v_weight_key)

        o_weight_key = f"blk.{i}.attn_output.weight"
        if o_weight_key in tensor_map:
            _copy_tensor(layer.attn.o_proj.weight, tensor_map, o_weight_key)

        # Attention biases (if present)
        if config.has_qkv_bias:
            q_bias_key = f"blk.{i}.attn_q.bias"
            if q_bias_key in tensor_map and layer.attn.q_proj.bias is not None:
                _copy_tensor(layer.attn.q_proj.bias, tensor_map, q_bias_key)

            k_bias_key = f"blk.{i}.attn_k.bias"
            if k_bias_key in tensor_map and layer.attn.k_proj.bias is not None:
                _copy_tensor(layer.attn.k_proj.bias, tensor_map, k_bias_key)

            v_bias_key = f"blk.{i}.attn_v.bias"
            if v_bias_key in tensor_map and layer.attn.v_proj.bias is not None:
                _copy_tensor(layer.attn.v_proj.bias, tensor_map, v_bias_key)

        # MLP weights
        gate_key = f"blk.{i}.ffn_gate.weight"
        if gate_key in tensor_map:
            _copy_tensor(layer.mlp.gate_proj.weight, tensor_map, gate_key)

        up_key = f"blk.{i}.ffn_up.weight"
        if up_key in tensor_map:
            _copy_tensor(layer.mlp.up_proj.weight, tensor_map, up_key)

        down_key = f"blk.{i}.ffn_down.weight"
        if down_key in tensor_map:
            _copy_tensor(layer.mlp.down_proj.weight, tensor_map, down_key)

        if i % 4 == 3:
            _madvise_dontneed(reader_mm)

    # Output norm
    if "output_norm.weight" in tensor_map:
        _copy_tensor(model.output_norm.weight, tensor_map, "output_norm.weight")

    # LM Head (output.weight or tied to token_embd.weight)
    if "output.weight" in tensor_map:
        _copy_tensor(model.output.weight, tensor_map, "output.weight")
    else:
        model.output.weight.data.copy_(model.token_embd.weight.data)

    del tensor_map, reader, reader_mm
    gc.collect()
    _release_host_memory()
    model.eval()
    return model, config
