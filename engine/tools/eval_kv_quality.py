"""Evaluate quantized KV cache quality gates (vs f16 KV) on 2048 tokens + 256 greedy tokens."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.tools.compare_logits import (  # noqa: E402
    StreamingLogitsAccumulator,
    _first_divergence,
    _load_tokenizer,
    build_mixed_prompt,
)

DEFAULT_MODELS = [
    "data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "data/models/qwen2.5-3b-instruct-q4_k_m.gguf",
    "data/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
]


def _run_worker(
    model_path: str,
    kv_k: str,
    kv_v: str,
    tokens: list[int],
    short_prompt: list[int],
    gen_tokens: int,
    chunk_size: int,
    out_dir: Path,
) -> None:
    from engine.python.giggle_engine import GiggleEngine

    out_dir.mkdir(parents=True, exist_ok=True)
    n_ctx = max(4096, len(tokens) + gen_tokens + 64)
    engine = GiggleEngine(
        model_path, precision="native", max_seq_len=n_ctx, kv_k=kv_k, kv_v=kv_v
    )
    try:
        vocab_size = int(engine.config["vocab_size"])
        for chunk_idx, start in enumerate(range(0, len(tokens), chunk_size)):
            end = min(start + chunk_size, len(tokens))
            rows = np.empty((end - start, vocab_size), dtype=np.float32)
            for li, pos in enumerate(range(start, end)):
                _, logits = engine.decode_step(tokens[pos], pos, return_logits=True)
                assert logits is not None
                rows[li] = logits
            np.save(out_dir / f"chunk_{chunk_idx:04d}.npy", rows)
            del rows
            gc.collect()

        gen = engine.generate(short_prompt, max_new_tokens=gen_tokens)
        (out_dir / "gen.json").write_text(json.dumps(gen), encoding="utf-8")
    finally:
        engine.close()
        del engine
        gc.collect()


def _invoke_worker(
    model_path: str,
    kv_k: str,
    kv_v: str,
    inputs_file: Path,
    gen_tokens: int,
    chunk_size: int,
    out_dir: Path,
) -> None:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--single-model",
        model_path,
        "--kv-k",
        kv_k,
        "--kv-v",
        kv_v,
        "--inputs-file",
        str(inputs_file),
        "--gen-tokens",
        str(gen_tokens),
        "--chunk-size",
        str(chunk_size),
        "--work-dir",
        str(out_dir),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate KV cache quantization quality gates.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--tokens-count", type=int, default=2048)
    parser.add_argument("--gen-tokens", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--output-csv", type=str, default="docs/benchmarks/m2a_c_kv_quality.csv")
    parser.add_argument("--output-json", type=str, default="docs/benchmarks/m2a_c_kv_quality.json")
    # Worker flags
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--single-model", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--kv-k", type=str, default="f16", help=argparse.SUPPRESS)
    parser.add_argument("--kv-v", type=str, default="f16", help=argparse.SUPPRESS)
    parser.add_argument("--inputs-file", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--work-dir", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        assert args.single_model and args.inputs_file and args.work_dir
        payload = json.loads(Path(args.inputs_file).read_text(encoding="utf-8"))
        _run_worker(
            args.single_model,
            args.kv_k,
            args.kv_v,
            [int(x) for x in payload["tokens"]],
            [int(x) for x in payload["short_prompt"]],
            args.gen_tokens,
            args.chunk_size,
            Path(args.work_dir),
        )
        return

    kv_configs = [
        ("q8_0", "q8_0", 0.5, True),
        ("q8_0", "q4_0", 2.0, False),
        ("q4_0", "q4_0", 2.0, False),
    ]
    rows_out: list[dict[str, Any]] = []

    for model_path in args.models:
        p = Path(model_path)
        if not p.is_file():
            continue

        work_root = PROJECT_ROOT / "data" / "logs" / f"tmp_kv_qual_{p.stem}"
        work_root.mkdir(parents=True, exist_ok=True)
        try:
            tok = _load_tokenizer(model_path)
            _, tokens = build_mixed_prompt(tok, min_tokens=args.tokens_count)
            short_prompt = tokens[: min(64, len(tokens))]
            del tok
            gc.collect()

            inputs_file = work_root / "inputs.json"
            inputs_file.write_text(
                json.dumps({"tokens": tokens, "short_prompt": short_prompt}),
                encoding="utf-8",
            )

            ref_dir = work_root / "f16_f16"
            print(f"\n=== KV Quality Gate: {p.name} ({len(tokens)} tok + {args.gen_tokens} gen) ===")
            _invoke_worker(
                model_path, "f16", "f16", inputs_file, args.gen_tokens, args.chunk_size, ref_dir
            )
            ref_gen = json.loads((ref_dir / "gen.json").read_text(encoding="utf-8"))

            num_chunks = (len(tokens) + args.chunk_size - 1) // args.chunk_size
            for kv_k, kv_v, max_ppl_delta_pct, require_greedy_256 in kv_configs:
                cand_dir = work_root / f"{kv_k}_{kv_v}"
                _invoke_worker(
                    model_path, kv_k, kv_v, inputs_file, args.gen_tokens, args.chunk_size, cand_dir
                )
                cand_gen = json.loads((cand_dir / "gen.json").read_text(encoding="utf-8"))

                acc = StreamingLogitsAccumulator(quant_type="Q4_K_M", tokens=tokens)
                for cidx in range(num_chunks):
                    ref_c = np.load(ref_dir / f"chunk_{cidx:04d}.npy")
                    cand_c = np.load(cand_dir / f"chunk_{cidx:04d}.npy")
                    acc.update_chunk(cidx, ref_c, cand_c, start_pos=cidx * args.chunk_size)
                    del ref_c, cand_c

                div_256 = _first_divergence(cand_gen, ref_gen, min(256, args.gen_tokens))
                res = acc.finalize(first_div_256=div_256, first_div_1000=div_256)
                ppl_ref = float(res.perplexity_ref or 0.0)
                ppl_tgt = float(res.perplexity_llama or 0.0)
                ppl_delta_pct = ((ppl_tgt - ppl_ref) / ppl_ref * 100.0) if ppl_ref > 0 else 0.0
                passed = ppl_delta_pct <= max_ppl_delta_pct and (
                    not require_greedy_256 or div_256 is None
                )

                row = {
                    "model_name": p.name,
                    "kv_k": kv_k,
                    "kv_v": kv_v,
                    "tokens_count": len(tokens),
                    "gen_tokens": args.gen_tokens,
                    "ppl_f16": round(ppl_ref, 4),
                    "ppl_quant": round(ppl_tgt, 4),
                    "ppl_delta_pct": round(ppl_delta_pct, 4),
                    "ppl_gate_max_pct": max_ppl_delta_pct,
                    "cosine_sim": round(float(res.cosine_similarity), 6),
                    "top1_pct": round(float(res.top1_agreement) * 100.0, 2),
                    "mean_kl": round(float(res.mean_kl_divergence), 6),
                    "greedy_256_first_div": div_256,
                    "require_greedy_256": require_greedy_256,
                    "passed": passed,
                }
                rows_out.append(row)
                shutil.rmtree(cand_dir, ignore_errors=True)
                print(
                    f"  kv=({kv_k},{kv_v}) | ppl={ppl_tgt:.4f} vs {ppl_ref:.4f} "
                    f"({ppl_delta_pct:+.3f}% <= +{max_ppl_delta_pct}%) | cos={row['cosine_sim']:.6f} "
                    f"| top1={row['top1_pct']:.2f}% | greedy_div={div_256} | {'PASS' if passed else 'FAIL'}"
                )
        finally:
            shutil.rmtree(work_root, ignore_errors=True)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows_out, indent=2) + "\n", encoding="utf-8")

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    print(f"\nSaved KV quality gate report -> {out_csv} and {out_json}")

    if any(not r["passed"] for r in rows_out):
        sys.exit(1)


if __name__ == "__main__":
    main()
