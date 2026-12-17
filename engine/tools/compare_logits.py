"""Streaming logits comparison and parity verification tool.

Compares logits and greedy generation between a reference model (PyTorch FP16/FP32
or same-quant llama.cpp) and a target engine (giggle-engine or llama.cpp) in
streaming chunks (64-128 positions per chunk) to avoid materializing full
[seq_len, vocab_size] tensors in host RAM.

Pipeline for memory safety on 16 GB hosts:
  1. Engine pass: run target engine in chunks of 64-128 positions, save each chunk
     and per-chunk summary stats to disk, collect greedy generation IDs, then
     unload the engine completely and free memory.
  2. Reference pass: load reference model (engine already unloaded), compute
     reference chunks one by one, compare incrementally against each saved
     engine chunk, delete consumed chunk files, and free memory between chunks.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LLAMA_PROBE_BIN = PROJECT_ROOT / "engine" / "build" / "llama_probe"
LLAMA_BACKEND_DIR = PROJECT_ROOT / "data" / "third_party" / "llama.cpp" / "build" / "bin"


@dataclass
class LogitsComparisonResult:
    """Quantitative comparison metrics between two sets of logits."""

    num_tokens: int
    vocab_size: int
    max_abs_diff: float
    mean_abs_diff: float
    median_abs_diff: float
    mean_kl_divergence: float
    cosine_similarity: float
    top1_agreement: float
    top5_agreement: float
    top10_agreement: float
    perplexity_ref: float | None = None
    perplexity_llama: float | None = None
    first_divergence_256: int | None = None
    first_divergence_1000: int | None = None
    passed: bool = True
    failures: list[str] | None = None
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def print_summary(self) -> None:
        print("=" * 70)
        print("GIGGLE STUDIO - LOGITS PARITY & VERIFICATION REPORT")
        print("=" * 70)
        print(f"Prompt Tokens Evaluated : {self.num_tokens}")
        print(f"Vocab Size              : {self.vocab_size}")
        print(f"Max Abs Diff            : {self.max_abs_diff:.6f}")
        print(f"Mean Abs Diff           : {self.mean_abs_diff:.6f}")
        print(f"Median Abs Diff         : {self.median_abs_diff:.6f}")
        print(f"Mean KL Divergence      : {self.mean_kl_divergence:.6f}")
        print(f"Cosine Similarity       : {self.cosine_similarity:.6f}")
        print(f"Top-1 Agreement         : {self.top1_agreement * 100:.2f}%")
        print(f"Top-5 Agreement         : {self.top5_agreement * 100:.2f}%")
        print(f"Top-10 Agreement        : {self.top10_agreement * 100:.2f}%")
        if self.perplexity_ref is not None and self.perplexity_llama is not None:
            print(f"Perplexity (Reference)  : {self.perplexity_ref:.4f}")
            print(f"Perplexity (Target)     : {self.perplexity_llama:.4f}")
            diff_ppl = abs(self.perplexity_ref - self.perplexity_llama)
            print(f"Perplexity Difference   : {diff_ppl:.4f}")

        div256_str = (
            f"Divergence at token {self.first_divergence_256}"
            if self.first_divergence_256 is not None
            else "No divergence (100% identical)"
        )
        print(f"Greedy Parity (256 tok) : {div256_str}")

        gen_checked = int((self.details or {}).get("gen_tokens_checked", 0))
        if gen_checked >= 1000:
            div1000_str = (
                f"Divergence at token {self.first_divergence_1000}"
                if self.first_divergence_1000 is not None
                else "No divergence (100% identical)"
            )
            print(f"Greedy Parity (1000 tok): {div1000_str}")

        print("-" * 70)
        if self.passed:
            print("OVERALL STATUS          : PASSED")
        else:
            print("OVERALL STATUS          : FAILED")
            if self.failures:
                print("Failed Criteria:")
                for failure in self.failures:
                    print(f"  - {failure}")
        print("=" * 70)


TOLERANCE_SPECS: dict[str, dict[str, float]] = {
    "F16": {
        "max_abs": 1e-3,
        "cosine": 0.9999,
        "top1": 1.0,
        "min_first_div": 256,
    },
    "Q8_0": {
        "max_abs": 0.05,
        "cosine": 0.999,
        "top1": 0.995,
        "min_first_div": 200,
    },
    "Q4_K_M": {
        "max_abs": 0.50,
        "cosine": 0.995,
        "top1": 0.980,
        "min_first_div": 200,
    },
    "default": {
        "max_abs": 0.50,
        "cosine": 0.995,
        "top1": 0.980,
        "min_first_div": 200,
    },
}


def compute_perplexity(logits: np.ndarray, tokens: list[int]) -> float:
    """Compute perplexity given logits [seq_len, vocab_size] and token IDs."""
    if len(tokens) <= 1:
        return 1.0

    n_preds = min(len(logits) - 1, len(tokens) - 1)
    if n_preds <= 0:
        return 1.0

    total_nll = 0.0
    for i in range(n_preds):
        target_token = tokens[i + 1]
        row = logits[i].astype(np.float64)
        max_val = np.max(row)
        log_sum_exp = max_val + np.log(np.sum(np.exp(row - max_val)))
        target_log_prob = row[target_token] - log_sum_exp
        total_nll -= target_log_prob

    avg_nll = total_nll / n_preds
    return float(math.exp(min(avg_nll, 100.0)))


class StreamingLogitsAccumulator:
    """Incremental chunk-wise logits comparison and perplexity accumulator."""

    def __init__(
        self,
        quant_type: str = "Q4_K_M",
        tokens: list[int] | None = None,
        tolerance_max_abs: float | None = None,
        tolerance_top1: float | None = None,
        tolerance_cosine: float | None = None,
        tolerance_first_div: int | None = None,
        chunk_stats_jsonl: Path | None = None,
    ) -> None:
        spec = TOLERANCE_SPECS.get(quant_type.upper(), TOLERANCE_SPECS["default"])
        self.tol_max_abs = tolerance_max_abs if tolerance_max_abs is not None else spec["max_abs"]
        self.tol_top1 = tolerance_top1 if tolerance_top1 is not None else spec["top1"]
        self.tol_cosine = tolerance_cosine if tolerance_cosine is not None else spec["cosine"]
        self.tol_first_div = (
            tolerance_first_div
            if tolerance_first_div is not None
            else int(spec.get("min_first_div", 200))
        )
        self.tokens = tokens
        self.chunk_stats_jsonl = chunk_stats_jsonl

        self.total_positions = 0
        self.vocab_size: int | None = None
        self.max_abs = 0.0
        self.row_mean_abs_diffs: list[float] = []
        self.row_cosines: list[float] = []
        self.row_kls: list[float] = []
        self.top1_matches = 0
        self.top5_matches = 0.0
        self.top10_matches = 0.0

        self.nll_a_total = 0.0
        self.nll_b_total = 0.0
        self.nll_count = 0
        self.chunk_summaries: list[dict[str, Any]] = []
        self.sampled_positions: list[dict[str, Any]] = []
        self._sample_targets = {0, 63, 255, 511, 1023, 1535, 2047}

    def update_chunk(
        self,
        chunk_idx: int,
        logits_a: np.ndarray,
        logits_b: np.ndarray,
        start_pos: int,
    ) -> dict[str, Any]:
        """Accumulate metrics for a single chunk [chunk_len, vocab_size]."""
        if logits_a.shape != logits_b.shape:
            raise ValueError(
                f"Shape mismatch: logits_a {logits_a.shape} vs logits_b {logits_b.shape}"
            )
        if logits_a.ndim != 2:
            raise ValueError(f"Expected 2D chunk logits, got shape {logits_a.shape}")

        chunk_len, vocab_size = logits_a.shape
        if self.vocab_size is None:
            self.vocab_size = vocab_size
        elif self.vocab_size != vocab_size:
            raise ValueError(f"Vocab mismatch across chunks: {vocab_size} vs {self.vocab_size}")

        chunk_max_abs = 0.0
        chunk_abs_means: list[float] = []
        chunk_cos: list[float] = []
        chunk_kl: list[float] = []
        chunk_top1 = 0
        chunk_top5 = 0.0
        chunk_top10 = 0.0

        for i in range(chunk_len):
            row_a = np.asarray(logits_a[i], dtype=np.float32)
            row_b = np.asarray(logits_b[i], dtype=np.float32)

            diff_row = np.abs(row_a - row_b)
            row_max = float(np.max(diff_row))
            if row_max > self.max_abs:
                self.max_abs = row_max
            if row_max > chunk_max_abs:
                chunk_max_abs = row_max

            row_mean = float(np.mean(diff_row))
            self.row_mean_abs_diffs.append(row_mean)
            chunk_abs_means.append(row_mean)

            norm_a = float(np.linalg.norm(row_a)) + 1e-12
            norm_b = float(np.linalg.norm(row_b)) + 1e-12
            cos = float(np.dot(row_a, row_b) / (norm_a * norm_b))
            self.row_cosines.append(cos)
            chunk_cos.append(cos)

            k_top = min(10, vocab_size)
            idx_a10 = np.argpartition(row_a, -k_top)[-k_top:]
            idx_b10 = np.argpartition(row_b, -k_top)[-k_top:]
            idx_a10 = idx_a10[np.argsort(row_a[idx_a10])[::-1]]
            idx_b10 = idx_b10[np.argsort(row_b[idx_b10])[::-1]]

            if idx_a10[0] == idx_b10[0]:
                self.top1_matches += 1
                chunk_top1 += 1
            k5 = min(5, k_top)
            t5 = len(set(idx_a10[:k5]).intersection(set(idx_b10[:k5]))) / float(k5)
            t10 = len(set(idx_a10).intersection(set(idx_b10))) / float(k_top)
            self.top5_matches += t5
            self.top10_matches += t10
            chunk_top5 += t5
            chunk_top10 += t10

            row_a64 = row_a.astype(np.float64)
            row_b64 = row_b.astype(np.float64)
            ma = float(np.max(row_a64))
            mb = float(np.max(row_b64))
            log_sum_a = ma + float(np.log(np.sum(np.exp(row_a64 - ma))))
            log_sum_b = mb + float(np.log(np.sum(np.exp(row_b64 - mb))))
            lp = row_a64 - log_sum_a
            lq = row_b64 - log_sum_b
            p = np.exp(lp)
            kl = max(0.0, float(np.sum(p * (lp - lq))))
            self.row_kls.append(kl)
            chunk_kl.append(kl)

            global_pos = start_pos + i
            if global_pos in self._sample_targets:
                self.sampled_positions.append(
                    {
                        "pos": global_pos,
                        "token_id": int(self.tokens[global_pos]) if self.tokens else None,
                        "max_abs_diff": round(row_max, 6),
                        "mean_abs_diff": round(row_mean, 6),
                        "cosine_similarity": round(cos, 6),
                        "kl_divergence": round(kl, 6),
                        "ref_top1": int(idx_a10[0]),
                        "target_top1": int(idx_b10[0]),
                        "top5_overlap": round(t5, 4),
                    }
                )
            if self.tokens is not None and global_pos < len(self.tokens) - 1:
                target_tok = self.tokens[global_pos + 1]
                self.nll_a_total -= float(lp[target_tok])
                self.nll_b_total -= float(lq[target_tok])
                self.nll_count += 1

        self.total_positions += chunk_len
        summary = {
            "chunk_idx": chunk_idx,
            "start_pos": start_pos,
            "count": chunk_len,
            "max_abs_diff": chunk_max_abs,
            "mean_abs_diff": float(np.mean(chunk_abs_means)) if chunk_abs_means else 0.0,
            "mean_kl_divergence": float(np.mean(chunk_kl)) if chunk_kl else 0.0,
            "cosine_similarity": float(np.mean(chunk_cos)) if chunk_cos else 0.0,
            "top1_agreement": chunk_top1 / chunk_len if chunk_len else 0.0,
            "top5_agreement": chunk_top5 / chunk_len if chunk_len else 0.0,
            "top10_agreement": chunk_top10 / chunk_len if chunk_len else 0.0,
        }
        self.chunk_summaries.append(summary)
        if self.chunk_stats_jsonl is not None:
            self.chunk_stats_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with open(self.chunk_stats_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(summary) + "\n")
        return summary

    def finalize(
        self,
        first_div_256: int | None = None,
        first_div_1000: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> LogitsComparisonResult:
        if self.total_positions == 0 or self.vocab_size is None:
            raise ValueError("No logit chunks were accumulated.")

        mean_abs = float(np.mean(self.row_mean_abs_diffs))
        median_abs = float(np.median(self.row_mean_abs_diffs))
        mean_cos = float(np.mean(self.row_cosines))
        mean_kl = float(np.mean(self.row_kls))
        top1_rate = self.top1_matches / self.total_positions
        top5_rate = self.top5_matches / self.total_positions
        top10_rate = self.top10_matches / self.total_positions

        ppl_a = (
            float(math.exp(min(self.nll_a_total / self.nll_count, 100.0)))
            if self.nll_count > 0
            else None
        )
        ppl_b = (
            float(math.exp(min(self.nll_b_total / self.nll_count, 100.0)))
            if self.nll_count > 0
            else None
        )

        failures: list[str] = []
        if self.max_abs > self.tol_max_abs:
            failures.append(
                f"max_abs_diff ({self.max_abs:.6f}) exceeds tolerance ({self.tol_max_abs})"
            )
        if top1_rate < self.tol_top1:
            failures.append(
                f"top1_agreement ({top1_rate * 100:.2f}%) below tolerance ({self.tol_top1 * 100:.2f}%)"
            )
        if mean_cos < self.tol_cosine:
            failures.append(
                f"cosine_similarity ({mean_cos:.6f}) below tolerance ({self.tol_cosine})"
            )
        if first_div_256 is not None and first_div_256 < self.tol_first_div:
            failures.append(
                f"first_divergence_256 ({first_div_256}) below minimum threshold ({self.tol_first_div})"
            )

        return LogitsComparisonResult(
            num_tokens=self.total_positions,
            vocab_size=self.vocab_size,
            max_abs_diff=self.max_abs,
            mean_abs_diff=mean_abs,
            median_abs_diff=median_abs,
            mean_kl_divergence=mean_kl,
            cosine_similarity=mean_cos,
            top1_agreement=top1_rate,
            top5_agreement=top5_rate,
            top10_agreement=top10_rate,
            perplexity_ref=ppl_a,
            perplexity_llama=ppl_b,
            first_divergence_256=first_div_256,
            first_divergence_1000=first_div_1000,
            passed=len(failures) == 0,
            failures=failures,
            details=details,
        )


def compare_logits(
    logits_a: np.ndarray,
    logits_b: np.ndarray,
    tokens: list[int] | None = None,
    quant_type: str = "Q4_K_M",
    first_div_256: int | None = None,
    first_div_1000: int | None = None,
    tolerance_max_abs: float | None = None,
    tolerance_top1: float | None = None,
    tolerance_cosine: float | None = None,
    tolerance_first_div: int | None = None,
    chunk_size: int = 64,
) -> LogitsComparisonResult:
    """Compare two sets of logits [seq_len, vocab_size] incrementally in chunks."""
    if logits_a.shape != logits_b.shape:
        raise ValueError(
            f"Shape mismatch: logits_a {logits_a.shape} vs logits_b {logits_b.shape}"
        )

    acc = StreamingLogitsAccumulator(
        quant_type=quant_type,
        tokens=tokens,
        tolerance_max_abs=tolerance_max_abs,
        tolerance_top1=tolerance_top1,
        tolerance_cosine=tolerance_cosine,
        tolerance_first_div=tolerance_first_div,
    )
    seq_len = logits_a.shape[0]
    for chunk_idx, start in enumerate(range(0, seq_len, chunk_size)):
        end = min(start + chunk_size, seq_len)
        acc.update_chunk(chunk_idx, logits_a[start:end], logits_b[start:end], start_pos=start)

    return acc.finalize(first_div_256=first_div_256, first_div_1000=first_div_1000)


def build_mixed_prompt(tokenizer: Any, min_tokens: int = 2000) -> tuple[str, list[int]]:
    """Build a multi-language, multi-domain prompt (code, Markdown, Turkish)."""
    files_to_read = [
        PROJECT_ROOT / "docs" / "ENGINE_SPEC.md",
        PROJECT_ROOT / "frontend" / "src" / "i18n" / "tr.json",
        PROJECT_ROOT / "backend" / "app" / "inference" / "llama_backend.py",
        PROJECT_ROOT / "engine" / "reference" / "model.py",
        PROJECT_ROOT / "docs" / "GUI_SPEC.md",
        PROJECT_ROOT / "backend" / "app" / "core" / "config.py",
    ]

    parts: list[str] = [
        "### TURKISH CORPUS SAMPLE\n"
        "Giggle Studio yerel çıkarım motoru için Türkçe doğrulama metni: "
        "ç, ğ, ı, ö, ş, ü, Ç, Ğ, İ, Ö, Ş, Ü harfleri ve teknik analiz.\n"
    ]
    for f in files_to_read:
        if f.is_file():
            content = f.read_text(encoding="utf-8", errors="replace")
            parts.append(f"### FILE: {f.name}\n{content}\n")

    full_text = "\n".join(parts)
    tokens = tokenizer.tokenize(full_text.encode("utf-8"))

    while len(tokens) < min_tokens:
        full_text = full_text + "\n" + full_text
        tokens = tokenizer.tokenize(full_text.encode("utf-8"))

    target_count = max(min_tokens, 2048) if min_tokens >= 2000 else min_tokens
    trimmed_tokens = tokens[:target_count]
    trimmed_text = tokenizer.detokenize(trimmed_tokens).decode("utf-8", errors="replace")
    return trimmed_text, trimmed_tokens


class _GGUFBPEFallbackTokenizer:
    """Minimal byte-level BPE / GGUF tokenizer fallback when llama_cpp is absent."""

    def __init__(self, model_path: str | Path) -> None:
        import gguf
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers

        reader = gguf.GGUFReader(str(model_path))
        tok_field = reader.get_field("tokenizer.ggml.tokens")
        if tok_field is None:
            raise RuntimeError("Missing tokenizer.ggml.tokens in GGUF metadata")

        vocab_list: list[str] = []
        for idx in tok_field.data:
            raw = bytes(tok_field.parts[idx])
            vocab_list.append(raw.decode("utf-8", errors="replace"))
        vocab = {tok: i for i, tok in enumerate(vocab_list)}

        merges: list[tuple[str, str]] = []
        merges_field = reader.get_field("tokenizer.ggml.merges")
        if merges_field is not None:
            for idx in merges_field.data:
                line = bytes(merges_field.parts[idx]).decode("utf-8", errors="replace")
                parts = line.split(" ")
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))

        tok_obj = Tokenizer(models.BPE(vocab=vocab, merges=merges))
        tok_obj.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok_obj.decoder = decoders.ByteLevel()
        self._tok = tok_obj

        bos_field = reader.get_field("tokenizer.ggml.bos_token_id")
        self._bos_id = int(bos_field.parts[-1][0]) if bos_field is not None else None
        add_bos_field = reader.get_field("tokenizer.ggml.add_bos_token")
        self._add_bos = (
            bool(add_bos_field.parts[-1][0]) if add_bos_field is not None else False
        )

    def tokenize(self, data: bytes, add_bos: bool = True) -> list[int]:
        text = data.decode("utf-8", errors="replace")
        ids = self._tok.encode(text).ids
        if add_bos and self._add_bos and self._bos_id is not None:
            return [self._bos_id, *ids]
        return ids

    def detokenize(self, tokens: list[int]) -> bytes:
        return self._tok.decode(tokens, skip_special_tokens=False).encode("utf-8")


def _load_tokenizer(model_path: str | Path) -> Any:
    try:
        from engine.python.tokenizer import GiggleTokenizer  # type: ignore[import-not-found]

        return GiggleTokenizer(model_path)
    except ImportError:
        pass

    try:
        from llama_cpp import Llama

        return Llama(
            model_path=str(model_path),
            n_gpu_layers=0,
            vocab_only=True,
            verbose=False,
        )
    except ImportError:
        return _GGUFBPEFallbackTokenizer(model_path)


def _first_divergence(seq_a: list[int], seq_b: list[int], limit: int) -> int | None:
    n = min(len(seq_a), len(seq_b), limit)
    for idx in range(n):
        if seq_a[idx] != seq_b[idx]:
            return idx
    return None


def _run_greedy_pytorch(ref_model: Any, prompt_tokens: list[int], max_new_tokens: int) -> list[int]:
    import torch

    device = next(ref_model.parameters()).device
    ref_tokens: list[int] = []
    with torch.no_grad():
        inp = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
        logits, kv = ref_model(inp, return_kv_cache=True)
        next_tok = int(torch.argmax(logits[0, -1]).item())
        ref_tokens.append(next_tok)

        for i in range(max_new_tokens - 1):
            next_inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            logits, kv = ref_model(
                next_inp,
                pos_offset=len(prompt_tokens) + i,
                kv_caches=kv,
                return_kv_cache=True,
            )
            next_tok = int(torch.argmax(logits[0, -1]).item())
            ref_tokens.append(next_tok)
        del kv, logits
    return ref_tokens


def _run_greedy_llama_cpp(llm: Any, prompt_tokens: list[int], max_new_tokens: int) -> list[int]:
    llm.reset()
    llm.eval(prompt_tokens)
    tokens_out: list[int] = []
    for _ in range(max_new_tokens):
        next_tok = int(np.argmax(llm.scores[llm.n_tokens - 1]))
        tokens_out.append(next_tok)
        llm.eval([next_tok])
    return tokens_out


def run_greedy_generation(
    target_engine: Any,
    ref_model: Any,
    prompt_tokens: list[int],
    max_new_tokens: int = 256,
) -> tuple[list[int], list[int], int | None]:
    """Run greedy autoregressive decoding on target engine and PyTorch reference."""
    if hasattr(target_engine, "generate"):
        target_tokens = target_engine.generate(prompt_tokens, max_new_tokens=max_new_tokens)
    else:
        target_tokens = _run_greedy_llama_cpp(target_engine, prompt_tokens, max_new_tokens)

    ref_tokens = _run_greedy_pytorch(ref_model, prompt_tokens, max_new_tokens)
    first_div = _first_divergence(target_tokens, ref_tokens, max_new_tokens)
    return target_tokens, ref_tokens, first_div


def _run_engine_pass(
    args: argparse.Namespace,
    tokens: list[int],
    short_prompt: list[int],
    work_dir: Path,
) -> tuple[int, list[int], list[dict[str, Any]]]:
    """Run target engine pass first, write chunk logits & engine stats to disk, then unload."""
    chunk_size = args.chunk_size
    n_tokens = len(tokens)
    n_ctx = max(4096, n_tokens + args.gen_tokens + 64)
    engine_chunks_meta: list[dict[str, Any]] = []
    target_gen_tokens: list[int] = []
    vocab_size = 0

    if args.engine == "giggle-engine":
        from engine.python.giggle_engine import GiggleEngine

        precision = "f16" if args.quant_type.upper() == "F16" else "native"
        print(
            f"[PASS 1/2] Initializing GiggleEngine ({args.model}, precision={precision}, "
            f"host_embd={args.host_embd}, kv_k={args.kv_k}, kv_v={args.kv_v})..."
        )
        engine = GiggleEngine(
            args.model,
            precision=precision,
            max_seq_len=n_ctx,
            limit_layers=args.limit_layers,
            host_embd=args.host_embd,
            kv_k=args.kv_k,
            kv_v=args.kv_v,
        )
        try:
            vocab_size = int(engine.config["vocab_size"])
            print(
                f"[PASS 1/2] Streaming GiggleEngine logits ({n_tokens} tokens, chunk_size={chunk_size})..."
            )
            for chunk_idx, start in enumerate(range(0, n_tokens, chunk_size)):
                end = min(start + chunk_size, n_tokens)
                chunk_rows = np.empty((end - start, vocab_size), dtype=np.float32)
                for local_i, pos in enumerate(range(start, end)):
                    _, logits_row = engine.decode_step(tokens[pos], pos, return_logits=True)
                    assert logits_row is not None
                    chunk_rows[local_i] = logits_row

                np.save(work_dir / f"eng_{chunk_idx:04d}.npy", chunk_rows)
                meta = {
                    "chunk_idx": chunk_idx,
                    "start_pos": start,
                    "count": end - start,
                    "min": float(np.min(chunk_rows)),
                    "max": float(np.max(chunk_rows)),
                    "mean_l2": float(np.mean(np.linalg.norm(chunk_rows, axis=-1))),
                }
                engine_chunks_meta.append(meta)
                del chunk_rows
                gc.collect()

            if not args.skip_generation:
                print(
                    f"[PASS 1/2] Running GiggleEngine greedy generation ({args.gen_tokens} tokens)..."
                )
                target_gen_tokens = engine.generate(short_prompt, max_new_tokens=args.gen_tokens)
        finally:
            engine.close()
            del engine
            gc.collect()
    else:
        from llama_cpp import Llama

        print(f"[PASS 1/2] Initializing llama_cpp ({args.model})...")
        llm = Llama(
            model_path=args.model,
            n_gpu_layers=99,
            n_ctx=n_ctx,
            n_batch=chunk_size,
            logits_all=True,
            verbose=False,
        )
        try:
            vocab_size = int(llm.n_vocab())
            for chunk_idx, start in enumerate(range(0, n_tokens, chunk_size)):
                end = min(start + chunk_size, n_tokens)
                llm.eval(tokens[start:end])
                chunk_rows = np.array(llm.scores[start:end], dtype=np.float32)
                np.save(work_dir / f"eng_{chunk_idx:04d}.npy", chunk_rows)
                engine_chunks_meta.append(
                    {
                        "chunk_idx": chunk_idx,
                        "start_pos": start,
                        "count": end - start,
                        "min": float(np.min(chunk_rows)),
                        "max": float(np.max(chunk_rows)),
                        "mean_l2": float(np.mean(np.linalg.norm(chunk_rows, axis=-1))),
                    }
                )
                del chunk_rows
                gc.collect()

            if not args.skip_generation:
                target_gen_tokens = _run_greedy_llama_cpp(llm, short_prompt, args.gen_tokens)
        finally:
            del llm
            gc.collect()

    with open(work_dir / "engine_chunks.json", "w", encoding="utf-8") as f:
        json.dump(engine_chunks_meta, f, indent=2)
    with open(work_dir / "target_gen.json", "w", encoding="utf-8") as f:
        json.dump(target_gen_tokens, f)

    return vocab_size, target_gen_tokens, engine_chunks_meta


def _run_llama_probe_logits(
    model_path: str,
    tokens: list[int],
    short_prompt: list[int],
    chunk_size: int,
    gen_tokens: int,
    n_ctx: int,
    out_dir: Path,
) -> tuple[int, list[int]]:
    """Invoke source-built llama_probe logits subcommand and return (vocab_size, gen_tokens)."""
    tokens_bin = out_dir / "probe_tokens.bin"
    short_bin = out_dir / "probe_short.bin"
    np.asarray(tokens, dtype=np.int32).tofile(tokens_bin)
    np.asarray(short_prompt, dtype=np.int32).tofile(short_bin)

    cmd = [
        str(LLAMA_PROBE_BIN),
        "logits",
        "--model",
        model_path,
        "--backend-dir",
        str(LLAMA_BACKEND_DIR),
        "--tokens-bin",
        str(tokens_bin),
        "--short-tokens-bin",
        str(short_bin),
        "--out-dir",
        str(out_dir),
        "--chunk-size",
        str(chunk_size),
        "--gen-tokens",
        str(gen_tokens),
        "--n-ctx",
        str(n_ctx),
    ]
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{LLAMA_BACKEND_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    subprocess.run(cmd, check=True, env=env)
    meta = json.loads((out_dir / "ref_meta.json").read_text(encoding="utf-8"))
    tokens_bin.unlink(missing_ok=True)
    short_bin.unlink(missing_ok=True)
    return int(meta["vocab_size"]), [int(t) for t in meta.get("gen_tokens", [])]


def _run_reference_pass(
    args: argparse.Namespace,
    tokens: list[int],
    short_prompt: list[int],
    target_gen_tokens: list[int],
    work_dir: Path,
) -> tuple[LogitsComparisonResult, list[int]]:
    """Run reference pass chunk-by-chunk after target engine has been unloaded."""
    chunk_size = args.chunk_size
    n_tokens = len(tokens)
    parity_jsonl = (
        Path(args.chunk_stats_json)
        if args.chunk_stats_json
        else work_dir / "parity_chunks.jsonl"
    )
    if parity_jsonl.exists():
        parity_jsonl.unlink()

    acc = StreamingLogitsAccumulator(
        quant_type=args.quant_type,
        tokens=tokens,
        tolerance_max_abs=args.tolerance_max_abs,
        tolerance_top1=args.tolerance_top1,
        tolerance_cosine=args.tolerance_cosine,
        tolerance_first_div=args.tolerance_first_div,
        chunk_stats_jsonl=parity_jsonl,
    )

    ref_gen_tokens: list[int] = []

    if args.ref_backend == "pytorch":
        import torch

        from engine.reference.loader import load_reference_model

        ref_device = args.ref_device
        if ref_device == "auto":
            ref_device = "cuda" if torch.cuda.is_available() else "cpu"

        if args.dtype == "auto":
            torch_dtype = torch.float16 if ref_device == "cuda" else torch.float32
        elif args.dtype == "float16":
            torch_dtype = torch.float16
        elif args.dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float32

        print(
            f"[PASS 2/2] Loading PyTorch reference model (device={ref_device}, dtype={torch_dtype})..."
        )
        ref_model, _ = load_reference_model(
            args.model,
            device=ref_device,
            dtype=torch_dtype,
            limit_layers=args.limit_layers,
        )
        kv_caches = None
        try:
            print(
                f"[PASS 2/2] Streaming PyTorch reference logits ({n_tokens} tokens, chunk_size={chunk_size})..."
            )
            with torch.no_grad():
                for chunk_idx, start in enumerate(range(0, n_tokens, chunk_size)):
                    end = min(start + chunk_size, n_tokens)
                    inp = torch.tensor([tokens[start:end]], dtype=torch.long, device=ref_device)
                    out, kv_caches = ref_model(
                        inp,
                        pos_offset=start,
                        kv_caches=kv_caches,
                        return_kv_cache=True,
                    )
                    ref_chunk = out[0].float().cpu().numpy()
                    del out, inp

                    eng_file = work_dir / f"eng_{chunk_idx:04d}.npy"
                    eng_chunk = np.load(eng_file)
                    acc.update_chunk(chunk_idx, ref_chunk, eng_chunk, start_pos=start)

                    del ref_chunk, eng_chunk
                    eng_file.unlink(missing_ok=True)
                    gc.collect()
                    if ref_device == "cuda":
                        torch.cuda.empty_cache()

            del kv_caches
            kv_caches = None
            gc.collect()
            if ref_device == "cuda":
                torch.cuda.empty_cache()

            if not args.skip_generation:
                print(
                    f"[PASS 2/2] Running PyTorch greedy generation ({args.gen_tokens} tokens)..."
                )
                ref_gen_tokens = _run_greedy_pytorch(ref_model, short_prompt, args.gen_tokens)
        finally:
            del ref_model
            gc.collect()
            if ref_device == "cuda":
                torch.cuda.empty_cache()
    else:
        n_ctx = max(4096, n_tokens + args.gen_tokens + 64)
        if LLAMA_PROBE_BIN.is_file():
            probe_dir = work_dir / "llama_probe_ref"
            probe_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[PASS 2/2] Running source-built llama.cpp (llama_probe) cross-check on {args.model}..."
            )
            probe_gen = 0 if args.skip_generation else args.gen_tokens
            vocab_size, ref_gen_tokens = _run_llama_probe_logits(
                model_path=args.model,
                tokens=tokens,
                short_prompt=short_prompt,
                chunk_size=chunk_size,
                gen_tokens=probe_gen,
                n_ctx=n_ctx,
                out_dir=probe_dir,
            )
            for chunk_idx, start in enumerate(range(0, n_tokens, chunk_size)):
                end = min(start + chunk_size, n_tokens)
                count = end - start
                ref_file = probe_dir / f"ref_{chunk_idx:04d}.bin"
                ref_chunk = np.fromfile(ref_file, dtype=np.float32).reshape(count, vocab_size)

                eng_file = work_dir / f"eng_{chunk_idx:04d}.npy"
                eng_chunk = np.load(eng_file)
                acc.update_chunk(chunk_idx, ref_chunk, eng_chunk, start_pos=start)

                del ref_chunk, eng_chunk
                ref_file.unlink(missing_ok=True)
                eng_file.unlink(missing_ok=True)
                gc.collect()
            shutil.rmtree(probe_dir, ignore_errors=True)
        else:
            from llama_cpp import Llama

            print(f"[PASS 2/2] Loading llama_cpp reference model ({args.model})...")
            llm = Llama(
                model_path=args.model,
                n_gpu_layers=99,
                n_ctx=n_ctx,
                n_batch=chunk_size,
                logits_all=True,
                verbose=False,
            )
            try:
                for chunk_idx, start in enumerate(range(0, n_tokens, chunk_size)):
                    end = min(start + chunk_size, n_tokens)
                    llm.eval(tokens[start:end])
                    ref_chunk = np.array(llm.scores[start:end], dtype=np.float32)

                    eng_file = work_dir / f"eng_{chunk_idx:04d}.npy"
                    eng_chunk = np.load(eng_file)
                    acc.update_chunk(chunk_idx, ref_chunk, eng_chunk, start_pos=start)

                    del ref_chunk, eng_chunk
                    eng_file.unlink(missing_ok=True)
                    gc.collect()

                if not args.skip_generation:
                    print(
                        f"[PASS 2/2] Running llama_cpp greedy generation ({args.gen_tokens} tokens)..."
                    )
                    ref_gen_tokens = _run_greedy_llama_cpp(llm, short_prompt, args.gen_tokens)
            finally:
                del llm
                gc.collect()

    first_div_256: int | None = None
    first_div_1000: int | None = None
    if not args.skip_generation:
        first_div_256 = _first_divergence(target_gen_tokens, ref_gen_tokens, min(256, args.gen_tokens))
        if args.gen_tokens >= 1000:
            first_div_1000 = _first_divergence(target_gen_tokens, ref_gen_tokens, 1000)

    details = {
        "engine": args.engine,
        "ref_backend": args.ref_backend,
        "chunk_size": chunk_size,
        "num_chunks": len(acc.chunk_summaries),
        "gen_tokens_checked": 0 if args.skip_generation else min(len(target_gen_tokens), len(ref_gen_tokens)),
        "sampled_positions": acc.sampled_positions,
        "chunks": acc.chunk_summaries,
    }
    result = acc.finalize(
        first_div_256=first_div_256,
        first_div_1000=first_div_1000,
        details=details,
    )
    return result, ref_gen_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare LLM logits parity (streaming).")
    parser.add_argument("--model", type=str, required=True, help="Path to GGUF model")
    parser.add_argument(
        "--prompt-file",
        type=str,
        default=None,
        help="Optional path to custom prompt file",
    )
    parser.add_argument(
        "--tokens-count",
        type=int,
        default=2048,
        help="Number of tokens to evaluate in mixed prompt (default: 2048)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="Streaming chunk size in positions (recommended: 64-128, default: 64)",
    )
    parser.add_argument(
        "--engine",
        type=str,
        default="giggle-engine",
        choices=["giggle-engine", "llama_cpp"],
        help="Target inference engine to evaluate (default: giggle-engine)",
    )
    parser.add_argument(
        "--ref-backend",
        type=str,
        default="pytorch",
        choices=["pytorch", "llama_cpp"],
        help="Reference backend (pytorch for <=3B, llama_cpp for 8B same-quant cross-check)",
    )
    parser.add_argument(
        "--ref-device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device for PyTorch reference model (default: auto)",
    )
    parser.add_argument(
        "--limit-layers",
        type=int,
        default=None,
        help="Optional limit on number of hidden layers to load",
    )
    parser.add_argument(
        "--host-embd",
        action="store_true",
        help="Keep untied token_embd.weight in host mmap memory instead of GPU VRAM",
    )
    parser.add_argument(
        "--kv-k",
        type=str,
        default="f16",
        choices=["f16", "q8_0", "q4_0"],
        help="Key cache type for giggle-engine (default: f16)",
    )
    parser.add_argument(
        "--kv-v",
        type=str,
        default="f16",
        choices=["f16", "q8_0", "q4_0"],
        help="Value cache type for giggle-engine (default: f16)",
    )
    parser.add_argument(
        "--quant-type",
        type=str,
        default="Q4_K_M",
        choices=["F16", "Q8_0", "Q5_0", "Q4_K_M", "Q6_K"],
        help="Quantization type for tolerance checks",
    )
    parser.add_argument(
        "--tolerance-max-abs",
        type=float,
        default=None,
        help="Override max_abs tolerance threshold",
    )
    parser.add_argument(
        "--tolerance-cosine",
        type=float,
        default=None,
        help="Override cosine similarity tolerance threshold",
    )
    parser.add_argument(
        "--tolerance-top1",
        type=float,
        default=None,
        help="Override top1 agreement tolerance threshold",
    )
    parser.add_argument(
        "--tolerance-first-div",
        type=int,
        default=None,
        help="Override minimum greedy first-divergence token threshold",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Skip greedy generation parity tests",
    )
    parser.add_argument(
        "--gen-tokens",
        type=int,
        default=256,
        help="Tokens to generate for greedy parity check (default: 256)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="PyTorch reference parameter precision (default: auto -> float16 on CUDA, float32 on CPU)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Exit with non-zero exit code on tolerance failure",
    )
    parser.add_argument("--output-json", type=str, default=None, help="Save result as JSON")
    parser.add_argument(
        "--chunk-stats-json",
        type=str,
        default=None,
        help="Optional path to save per-chunk JSONL stats",
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["all", "engine", "reference"],
        help="Execution phase; 'all' isolates engine pass in a child subprocess",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default=None,
        help="Working directory for intermediate streaming chunks",
    )
    args = parser.parse_args()

    if args.chunk_size < 1 or args.chunk_size > 256:
        parser.error("--chunk-size must be between 1 and 256")

    work_dir = (
        Path(args.work_dir)
        if args.work_dir
        else PROJECT_ROOT / "data" / "logs" / f"tmp_parity_{os.getpid()}"
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    inputs_file = work_dir / "inputs.json"

    if args.phase in {"all", "all_inline"} or not inputs_file.is_file():
        # Tokenize prompt in a transient step and immediately release tokenizer before engine load
        tokenizer = _load_tokenizer(args.model)
        if args.prompt_file and Path(args.prompt_file).is_file():
            prompt_text = Path(args.prompt_file).read_text(encoding="utf-8")
            tokens = tokenizer.tokenize(prompt_text.encode("utf-8"))[: args.tokens_count]
            print(f"[INFO] Loaded custom prompt: {len(tokens)} tokens")
        else:
            print(
                f"[INFO] Generating mixed multi-domain prompt (target: {args.tokens_count} tokens)..."
            )
            _, tokens = build_mixed_prompt(tokenizer, min_tokens=args.tokens_count)
            print(f"[INFO] Mixed prompt generated: {len(tokens)} tokens")
        del tokenizer
        gc.collect()
        short_prompt = tokens[: min(64, len(tokens))]
        inputs_file.write_text(
            json.dumps({"tokens": tokens, "short_prompt": short_prompt}),
            encoding="utf-8",
        )
    else:
        payload = json.loads(inputs_file.read_text(encoding="utf-8"))
        tokens = [int(t) for t in payload["tokens"]]
        short_prompt = [int(t) for t in payload["short_prompt"]]

    if args.phase == "engine":
        _run_engine_pass(args, tokens, short_prompt, work_dir)
        return

    try:
        if args.phase == "all":
            sub_cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--model",
                args.model,
                "--tokens-count",
                str(args.tokens_count),
                "--chunk-size",
                str(args.chunk_size),
                "--engine",
                args.engine,
                "--ref-backend",
                args.ref_backend,
                "--ref-device",
                args.ref_device,
                "--quant-type",
                args.quant_type,
                "--gen-tokens",
                str(args.gen_tokens),
                "--dtype",
                args.dtype,
                "--phase",
                "engine",
                "--work-dir",
                str(work_dir),
            ]
            if args.prompt_file:
                sub_cmd.extend(["--prompt-file", args.prompt_file])
            if args.limit_layers is not None:
                sub_cmd.extend(["--limit-layers", str(args.limit_layers)])
            if args.host_embd:
                sub_cmd.append("--host-embd")
            sub_cmd.extend(["--kv-k", args.kv_k, "--kv-v", args.kv_v])
            if args.skip_generation:
                sub_cmd.append("--skip-generation")
            subprocess.run(sub_cmd, check=True)
            target_gen_tokens = json.loads(
                (work_dir / "target_gen.json").read_text(encoding="utf-8")
            )
        else:
            target_gen_tokens = json.loads(
                (work_dir / "target_gen.json").read_text(encoding="utf-8")
            )

        result, _ = _run_reference_pass(args, tokens, short_prompt, target_gen_tokens, work_dir)
    finally:
        if args.phase != "engine":
            shutil.rmtree(work_dir, ignore_errors=True)

    result.print_summary()

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2)
        print(f"[INFO] Wrote report to {out_path}")

    if args.strict and not result.passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
