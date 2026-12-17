"""M2b decode bandwidth microbenchmark & per-kernel GB/s profiler."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from engine.python.giggle_engine import (
    GiggleEngine,
    get_runtime_arch_info,
    measure_d2d_bandwidth,
)

DEFAULT_MODELS = [
    "data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "data/models/qwen2.5-3b-instruct-q4_k_m.gguf",
    "data/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="M2b D2D bandwidth and per-kernel decode profiler")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--profile-tokens", type=int, default=64)
    parser.add_argument("--d2d-mb", type=int, default=128)
    parser.add_argument("--d2d-iters", type=int, default=50)
    parser.add_argument("--d2d-csv", default="docs/benchmarks/m2b_d2d_bandwidth.csv")
    parser.add_argument("--output-csv", default="docs/benchmarks/m2b_kernel_profile_baseline.csv")
    parser.add_argument("--output-json", default="docs/benchmarks/m2b_kernel_profile_baseline.json")
    args = parser.parse_args()

    arch = get_runtime_arch_info()
    d2d = measure_d2d_bandwidth(buffer_mb=args.d2d_mb, iters=args.d2d_iters)
    peak_gbps = d2d["peak_gbps"]
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(
        f"GPU: {arch['device_name']} ({arch['active_path_name']}) | "
        f"D2D kernel_uint4={d2d['kernel_uint4_gbps']:.2f} GB/s | "
        f"cudaMemcpyAsync={d2d['cuda_memcpy_d2d_gbps']:.2f} GB/s | "
        f"Peak={peak_gbps:.2f} GB/s"
    )

    Path(args.d2d_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.d2d_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "gpu_name", "buffer_mb", "iters", "kernel_uint4_gbps", "cuda_memcpy_d2d_gbps", "peak_gbps"])
        w.writerow([
            ts,
            arch["device_name"],
            int(d2d["buffer_mb"]),
            int(d2d["iters"]),
            round(d2d["kernel_uint4_gbps"], 2),
            round(d2d["cuda_memcpy_d2d_gbps"], 2),
            round(peak_gbps, 2),
        ])

    rows: list[dict[str, object]] = []
    json_models: list[dict[str, object]] = []

    for mpath_str in args.models:
        mpath = Path(mpath_str)
        eng = GiggleEngine(mpath, precision="quant", max_seq_len=4096, host_embd=True)
        try:
            prof = eng.profile_decode(prompt_len=args.prompt_len, profile_tokens=args.profile_tokens)
        finally:
            eng.close()

        gpu_ms = prof["total_gpu_ms_per_tok"]
        wall_ms = prof["wall_ms_per_tok"]
        print(
            f"\n=== {mpath.name} (gpu={gpu_ms:.3f} ms/tok -> {1000.0/gpu_ms:.1f} tok/s, "
            f"wall={wall_ms:.3f} ms/tok -> {1000.0/wall_ms:.1f} tok/s) ==="
        )
        print(f"{'Category':<16} {'Quant':<12} {'Calls':>5} {'ms/tok':>8} {'Step%':>7} {'MB/tok':>8} {'GB/s':>8} {'%Peak':>7}")
        for cat in prof["categories"]:
            pct_peak = (cat["achieved_gbps"] / peak_gbps * 100.0) if peak_gbps > 0 else 0.0
            cat["pct_of_peak"] = pct_peak
            mb_tok = cat["bytes_per_token"] / 1048576.0
            print(
                f"{cat['category']:<16} {cat['quant_types']:<12} {cat['calls_per_token']:>5d} "
                f"{cat['avg_ms']:>8.3f} {cat['pct_gpu_time']:>6.1f}% {mb_tok:>8.2f} "
                f"{cat['achieved_gbps']:>8.2f} {pct_peak:>6.1f}%"
            )
            rows.append({
                "timestamp": ts,
                "model_name": mpath.name,
                "category": cat["category"],
                "quant_types": cat["quant_types"],
                "calls_per_token": cat["calls_per_token"],
                "avg_ms_per_tok": round(cat["avg_ms"], 4),
                "pct_gpu_time": round(cat["pct_gpu_time"], 2),
                "bytes_per_token": cat["bytes_per_token"],
                "achieved_gbps": round(cat["achieved_gbps"], 2),
                "pct_of_peak": round(pct_peak, 2),
                "peak_d2d_gbps": round(peak_gbps, 2),
                "total_gpu_ms_per_tok": round(gpu_ms, 4),
                "wall_ms_per_tok": round(wall_ms, 4),
            })

        json_models.append({
            "model_name": mpath.name,
            "profile": prof,
        })

    if rows:
        with open(args.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    Path(args.output_json).write_text(
        json.dumps(
            {
                "timestamp": ts,
                "arch": arch,
                "d2d_bandwidth": d2d,
                "models": json_models,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {args.d2d_csv}, {args.output_csv}, {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
