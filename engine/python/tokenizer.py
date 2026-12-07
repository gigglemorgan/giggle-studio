"""Standalone GGUF tokenizer for giggle-engine (zero llama_cpp dependency).

Parses GGUF tokenizer metadata directly from the binary header and constructs
a native BPE / Unigram / WordPiece tokenizer using the `tokenizers` library,
preserving exact GPT-2 byte-level mapping so streaming UTF-8 tokens decode
losslessly byte-for-byte.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

_GGUF_MAGIC = b"GGUF"
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_FIXED_SIZES: dict[int, tuple[str, int]] = {
    _GGUF_TYPE_UINT8: ("<B", 1),
    _GGUF_TYPE_INT8: ("<b", 1),
    _GGUF_TYPE_UINT16: ("<H", 2),
    _GGUF_TYPE_INT16: ("<h", 2),
    _GGUF_TYPE_UINT32: ("<I", 4),
    _GGUF_TYPE_INT32: ("<i", 4),
    _GGUF_TYPE_FLOAT32: ("<f", 4),
    _GGUF_TYPE_BOOL: ("<?", 1),
    _GGUF_TYPE_UINT64: ("<Q", 8),
    _GGUF_TYPE_INT64: ("<q", 8),
    _GGUF_TYPE_FLOAT64: ("<d", 8),
}

_KEEP_ARRAY_KEYS = frozenset(
    {
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.scores",
    }
)

# Pre-tokenizer regexes matching llama.cpp / HuggingFace GPT-2 byte-level BPE families
_QWEN2_SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_LLAMA3_SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs), strict=True))


_BYTE_TO_CHAR = _bytes_to_unicode()
_CHAR_TO_BYTE = {ch: b for b, ch in _BYTE_TO_CHAR.items()}


def _read_string(f: Any) -> str:
    length = struct.unpack("<Q", f.read(8))[0]
    if length > 32 * 1024 * 1024:
        raise ValueError(f"GGUF string too large: {length}")
    return bytes(f.read(length)).decode("utf-8", errors="replace")


def _skip_value(f: Any, val_type: int) -> None:
    if val_type in _FIXED_SIZES:
        f.seek(_FIXED_SIZES[val_type][1], 1)
    elif val_type == _GGUF_TYPE_STRING:
        length = struct.unpack("<Q", f.read(8))[0]
        f.seek(length, 1)
    elif val_type == _GGUF_TYPE_ARRAY:
        item_type, arr_len = struct.unpack("<IQ", f.read(12))
        if item_type in _FIXED_SIZES:
            f.seek(arr_len * _FIXED_SIZES[item_type][1], 1)
        elif item_type == _GGUF_TYPE_STRING:
            for _ in range(arr_len):
                slen = struct.unpack("<Q", f.read(8))[0]
                f.seek(slen, 1)
        else:
            for _ in range(arr_len):
                _skip_value(f, item_type)
    else:
        raise ValueError(f"Unsupported GGUF value type: {val_type}")


def _read_value(f: Any, val_type: int) -> Any:
    if val_type in _FIXED_SIZES:
        fmt, size = _FIXED_SIZES[val_type]
        return struct.unpack(fmt, f.read(size))[0]
    if val_type == _GGUF_TYPE_STRING:
        return _read_string(f)
    if val_type == _GGUF_TYPE_ARRAY:
        item_type, arr_len = struct.unpack("<IQ", f.read(12))
        if item_type in _FIXED_SIZES:
            fmt, size = _FIXED_SIZES[item_type]
            raw = f.read(arr_len * size)
            return [v[0] for v in struct.iter_unpack(fmt, raw)]
        if item_type == _GGUF_TYPE_STRING:
            return [_read_string(f) for _ in range(arr_len)]
        return [_read_value(f, item_type) for _ in range(arr_len)]
    raise ValueError(f"Unsupported GGUF value type: {val_type}")


def read_tokenizer_metadata(model_path: str | Path) -> dict[str, Any]:
    """Read tokenizer and basic header metadata from a GGUF file in <0.2s."""
    path = Path(model_path)
    meta: dict[str, Any] = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF file: {path}")
        version = struct.unpack("<I", f.read(4))[0]
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")
        _tensor_count, kv_count = struct.unpack("<QQ", f.read(16))

        for _ in range(kv_count):
            key = _read_string(f)
            val_type = struct.unpack("<I", f.read(4))[0]
            should_read = (
                key.startswith("tokenizer.")
                or key == "general.architecture"
                or key == "general.name"
            )
            if val_type == _GGUF_TYPE_ARRAY and key not in _KEEP_ARRAY_KEYS:
                should_read = False
            if should_read:
                meta[key] = _read_value(f, val_type)
            else:
                _skip_value(f, val_type)
    return meta


class GiggleTokenizer:
    """Standalone GGUF tokenizer compatible with llama.cpp tokenize/detokenize API."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        meta = read_tokenizer_metadata(self.model_path)

        self.model_type: str = str(meta.get("tokenizer.ggml.model", "gpt2")).lower()
        self.pre_type: str = str(meta.get("tokenizer.ggml.pre", "default")).lower()
        self.tokens: list[str] = list(meta.get("tokenizer.ggml.tokens", []))
        if not self.tokens:
            raise ValueError(f"Missing tokenizer.ggml.tokens in {self.model_path}")

        self.token_types: list[int] = list(meta.get("tokenizer.ggml.token_type", []))
        self.scores: list[float] = list(meta.get("tokenizer.ggml.scores", []))
        self.chat_template: str | None = meta.get("tokenizer.chat_template")

        self.bos_token_id: int | None = (
            int(meta["tokenizer.ggml.bos_token_id"])
            if "tokenizer.ggml.bos_token_id" in meta
            else None
        )
        self.eos_token_id: int | None = (
            int(meta["tokenizer.ggml.eos_token_id"])
            if "tokenizer.ggml.eos_token_id" in meta
            else None
        )
        self.pad_token_id: int | None = (
            int(meta["tokenizer.ggml.padding_token_id"])
            if "tokenizer.ggml.padding_token_id" in meta
            else None
        )
        self.add_bos_token: bool = bool(meta.get("tokenizer.ggml.add_bos_token", False))
        self.add_eos_token: bool = bool(meta.get("tokenizer.ggml.add_eos_token", False))

        self.eos_token_ids: set[int] = set()
        if self.eos_token_id is not None:
            self.eos_token_ids.add(self.eos_token_id)
        for idx, ttype in enumerate(self.token_types):
            if ttype == 3 and self.tokens[idx] in (
                "<|im_end|>",
                "<|endoftext|>",
                "<|eot_id|>",
                "<|end_of_text|>",
                "<eos>",
                "<end_of_turn>",
                "</s>",
            ):
                self.eos_token_ids.add(idx)

        self._tokenizer = self._build_backend_tokenizer(meta)

    def _build_backend_tokenizer(self, meta: dict[str, Any]) -> Tokenizer:
        vocab = {tok: i for i, tok in enumerate(self.tokens)}

        if self.model_type in ("gpt2", "bpe"):
            raw_merges = meta.get("tokenizer.ggml.merges", [])
            merges: list[tuple[str, str]] = []
            for m in raw_merges:
                parts = str(m).split(" ")
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))

            tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=False))
            regex_pat = (
                _LLAMA3_SPLIT_REGEX
                if self.pre_type in ("llama-bpe", "llama3", "falcon", "deepseek-llm")
                else _QWEN2_SPLIT_REGEX
            )
            tok.pre_tokenizer = pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Split(
                        Regex(regex_pat),
                        behavior="isolated",
                        invert=False,
                    ),
                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                ]
            )
            tok.decoder = decoders.ByteLevel()

        elif self.model_type in ("llama", "spm", "t5", "ugm"):
            unk_id = int(meta.get("tokenizer.ggml.unknown_token_id", 0))
            if self.scores and len(self.scores) == len(self.tokens):
                unigram_vocab = [(t, float(s)) for t, s in zip(self.tokens, self.scores, strict=True)]
            else:
                unigram_vocab = [(t, -float(i)) for i, t in enumerate(self.tokens)]
            tok = Tokenizer(models.Unigram(unigram_vocab, unk_id=unk_id, byte_fallback=True))
            add_space = bool(meta.get("tokenizer.ggml.add_space_prefix", True))
            prepend = "always" if add_space else "never"
            tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme=prepend)
            tok.decoder = decoders.Sequence(
                [
                    decoders.Replace("▁", " "),
                    decoders.ByteFallback(),
                    decoders.Fuse(),
                ]
            )

        elif self.model_type in ("bert", "wpm"):
            unk_tok = self.tokens[int(meta.get("tokenizer.ggml.unknown_token_id", 0))]
            tok = Tokenizer(models.WordPiece(vocab=vocab, unk_token=unk_tok))
            tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
            tok.decoder = decoders.WordPiece()

        else:
            raise ValueError(f"Unsupported GGUF tokenizer.ggml.model: {self.model_type}")

        # Register control (3) and user-defined (4) tokens so special syntax is never split by BPE
        if self.token_types:
            added: list[AddedToken] = []
            for idx, ttype in enumerate(self.token_types):
                if ttype in (3, 4):
                    added.append(
                        AddedToken(
                            self.tokens[idx],
                            special=(ttype == 3),
                            normalized=False,
                        )
                    )
            if added:
                tok.add_tokens(added)

        return tok

    def tokenize(self, data: bytes | str, add_bos: bool = True) -> list[int]:
        text = data.decode("utf-8", errors="replace") if isinstance(data, (bytes, bytearray)) else data
        ids = list(self._tokenizer.encode(text, add_special_tokens=True).ids)
        if add_bos and self.add_bos_token and self.bos_token_id is not None:
            if not ids or ids[0] != self.bos_token_id:
                ids = [self.bos_token_id, *ids]
        if self.add_eos_token and self.eos_token_id is not None:
            if not ids or ids[-1] != self.eos_token_id:
                ids.append(self.eos_token_id)
        return ids

    def detokenize(self, tokens: list[int]) -> bytes:
        if self.model_type in ("gpt2", "bpe"):
            out = bytearray()
            for tid in tokens:
                if tid < 0 or tid >= len(self.tokens):
                    continue
                piece = self.tokens[tid]
                if self.token_types and tid < len(self.token_types) and self.token_types[tid] in (3, 4):
                    out.extend(piece.encode("utf-8"))
                    continue
                for ch in piece:
                    b = _CHAR_TO_BYTE.get(ch)
                    if b is not None:
                        out.append(b)
                    else:
                        out.extend(ch.encode("utf-8"))
            return bytes(out)

        text = self._tokenizer.decode(tokens, skip_special_tokens=False)
        return text.encode("utf-8")

    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        return self.tokenize(text, add_bos=add_bos)

    def decode(self, tokens: list[int]) -> str:
        return self.detokenize(tokens).decode("utf-8", errors="replace")

    def token_eos(self) -> int:
        return self.eos_token_id if self.eos_token_id is not None else 0

    def token_bos(self) -> int | None:
        return self.bos_token_id

    def n_vocab(self) -> int:
        return len(self.tokens)
