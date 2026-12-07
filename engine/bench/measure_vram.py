"""Symmetric GPU VRAM measurement tool (cudaMemGetInfo + nvidia-smi) at n_ctx=4096.

Measures GiggleEngine and source-built llama.cpp (via llama_probe vram) in
fresh isolated subprocesses on the same GGUF files and context length, capturing:
- cudaMemGetInfo total / free / load delta / peak delta / unload residual
- nvidia-smi baseline / load / peak / after-unload MiB and compute-app MiB
- Engine internal pool size (for GiggleEngine)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MODELS = [
    "data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "data/models/qwen2.5-3b-instruct-q4_k_m.gguf",
    "data/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
]

LLAMA_PROBE_BIN = PROJECT_ROOT / "engine" / "build" / "llama_probe"
LLAMA_BACKEND_DIR = PROJECT_ROOT / "data" / "third_party" / "llama.cpp" / "build" / "bin"


@dataclass
class VRAMResult:
    timestamp: str
    model_name: str
    backend: str
    n_ctx: int
    total_vram_mb: float
    smi_baseline_mb: float
    smi_after_load_mb: float
    smi_peak_mb: float
    smi_after_unload_mb: float
    smi_peak_delta_mb: float
    cuda_baseline_used_mb: float
    cuda_load_delta_mb: float
    cuda_peak_delta_mb: float
    cuda_peak_total_used_mb: float
    cuda_unload_residual_mb: float
    engine_internal_pool_mb: float | None = None


def query_nvidia_smi_used_mb() -> float:
    """Return total GPU memory.used in MiB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 0.0


def _mib(num_bytes: int | float) -> float:
    return round(float(num_bytes) / (1024.0 * 1024.0), 2)


def _measure_giggle_worker(model_path: str, n_ctx: int, prompt_len: int, gen_len: int) -> None:
    """Child-process worker measuring GiggleEngine VRAM cleanly."""
    from engine.python.giggle_engine import GiggleEngine, cuda_mem_get_info

    # Measure OS-level nvidia-smi before CUDA primary context creation (matches llama_probe)
    smi_base = query_nvidia_smi_used_mb()
    # First call initializes CUDA primary context; second captures steady baseline
    cuda_mem_get_info()
    base_free, total_bytes = cuda_mem_get_info()

    engine = GiggleEngine(model_path, precision="native", max_seq_len=n_ctx)
    after_load_free, _ = cuda_mem_get_info()
    smi_load = query_nvidia_smi_used_mb()
    internal_pool_bytes = engine.vram_usage_bytes

    prompt = [100 + (i * 7) % 1000 for i in range(prompt_len)]
    engine.reset_kv_cache()
    curr, _ = engine.prefill_sample(prompt, return_logits=False)
    for step in range(gen_len):
        curr, _ = engine.decode_step(curr, prompt_len + step, return_logits=False)

    after_run_free, _ = cuda_mem_get_info()
    smi_peak = max(smi_load, query_nvidia_smi_used_mb())

    engine.close()
    del engine
    after_unload_free, _ = cuda_mem_get_info()
    smi_unload = query_nvidia_smi_used_mb()

    payload = {
        "total_bytes": total_bytes,
        "baseline_free_bytes": base_free,
        "after_load_free_bytes": after_load_free,
        "after_run_free_bytes": after_run_free,
        "after_unload_free_bytes": after_unload_free,
        "load_delta_bytes": base_free - after_load_free,
        "peak_delta_bytes": base_free - after_run_free,
        "unload_residual_bytes": base_free - after_unload_free,
        "internal_pool_bytes": internal_pool_bytes,
        "smi_baseline_mb": smi_base,
        "smi_after_load_mb": smi_load,
        "smi_peak_mb": smi_peak,
        "smi_after_unload_mb": smi_unload,
    }
    print(json.dumps(payload))


def measure_giggle_subprocess(model_path: str, n_ctx: int, prompt_len: int, gen_len: int) -> VRAMResult:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-giggle",
        "--single-model",
        model_path,
        "--n-ctx",
        str(n_ctx),
        "--prompt-len",
        str(prompt_len),
        "--gen-len",
        str(gen_len),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    data = json.loads(out.splitlines()[-1])
    total_bytes = int(data["total_bytes"])
    return VRAMResult(
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        model_name=Path(model_path).name,
        backend="giggle-engine",
        n_ctx=n_ctx,
        total_vram_mb=_mib(total_bytes),
        smi_baseline_mb=round(float(data["smi_baseline_mb"]), 2),
        smi_after_load_mb=round(float(data["smi_after_load_mb"]), 2),
        smi_peak_mb=round(float(data["smi_peak_mb"]), 2),
        smi_after_unload_mb=round(float(data["smi_after_unload_mb"]), 2),
        smi_peak_delta_mb=round(float(data["smi_peak_mb"]) - float(data["smi_baseline_mb"]), 2),
        cuda_baseline_used_mb=_mib(total_bytes - int(data["baseline_free_bytes"])),
        cuda_load_delta_mb=_mib(int(data["load_delta_bytes"])),
        cuda_peak_delta_mb=_mib(int(data["peak_delta_bytes"])),
        cuda_peak_total_used_mb=_mib(total_bytes - int(data["after_run_free_bytes"])),
        cuda_unload_residual_mb=_mib(int(data["unload_residual_bytes"])),
        engine_internal_pool_mb=_mib(int(data["internal_pool_bytes"])),
    )


def measure_llamacpp_subprocess(
    model_path: str, n_ctx: int, prompt_len: int, gen_len: int, flash_attn: str = "auto"
) -> VRAMResult:
    if not LLAMA_PROBE_BIN.is_file():
        raise FileNotFoundError(
            f"llama_probe binary not found at {LLAMA_PROBE_BIN}. Build engine/ first."
        )

    smi_base = query_nvidia_smi_used_mb()
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{LLAMA_BACKEND_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        str(LLAMA_PROBE_BIN),
        "vram",
        "--model",
        model_path,
        "--backend-dir",
        str(LLAMA_BACKEND_DIR),
        "--n-ctx",
        str(n_ctx),
        "--prompt-len",
        str(prompt_len),
        "--gen-len",
        str(gen_len),
        "--flash-attn",
        flash_attn,
    ]

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    smi_peak = smi_base
    while proc.poll() is None:
        smi_cur = query_nvidia_smi_used_mb()
        if smi_cur > smi_peak:
            smi_peak = smi_cur
        time.sleep(0.1)

    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"llama_probe vram failed (rc={proc.returncode}): {stderr}")

    smi_after_unload = query_nvidia_smi_used_mb()
    data = json.loads(stdout.strip().splitlines()[-1])
    total_bytes = int(data["total_bytes"])
    return VRAMResult(
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        model_name=Path(model_path).name,
        backend="llama.cpp",
        n_ctx=n_ctx,
        total_vram_mb=_mib(total_bytes),
        smi_baseline_mb=round(smi_base, 2),
        smi_after_load_mb=round(smi_base + _mib(int(data["load_delta_bytes"])), 2),
        smi_peak_mb=round(smi_peak, 2),
        smi_after_unload_mb=round(smi_after_unload, 2),
        smi_peak_delta_mb=round(smi_peak - smi_base, 2),
        cuda_baseline_used_mb=_mib(total_bytes - int(data["baseline_free_bytes"])),
        cuda_load_delta_mb=_mib(int(data["load_delta_bytes"])),
        cuda_peak_delta_mb=_mib(int(data["peak_delta_bytes"])),
        cuda_peak_total_used_mb=_mib(total_bytes - int(data["after_run_free_bytes"])),
        cuda_unload_residual_mb=_mib(int(data["unload_residual_bytes"])),
        engine_internal_pool_mb=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Symmetric VRAM comparison (GiggleEngine vs llama.cpp at n_ctx=4096)."
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="GGUF model paths")
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--gen-len", type=int, default=256)
    parser.add_argument("--flash-attn", type=str, default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--output-csv", type=str, default="docs/benchmarks/m1b_vram_comparison.csv")
    parser.add_argument("--output-json", type=str, default="docs/benchmarks/m1b_vram_comparison.json")
    # Internal single-process worker mode for GiggleEngine
    parser.add_argument("--worker-giggle", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--single-model", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_giggle:
        assert args.single_model is not None
        _measure_giggle_worker(args.single_model, args.n_ctx, args.prompt_len, args.gen_len)
        return

    results: list[VRAMResult] = []
    for model_path in args.models:
        p = Path(model_path)
        if not p.is_file():
            print(f"[WARN] Skipping missing model: {model_path}")
            continue

        print(f"\n=== VRAM Audit ({p.name}, n_ctx={args.n_ctx}) ===")
        g_res = measure_giggle_subprocess(model_path, args.n_ctx, args.prompt_len, args.gen_len)
        results.append(g_res)
        print(
            f"  giggle-engine : cuda_peak_delta={g_res.cuda_peak_delta_mb:7.1f} MiB "
            f"(pool={g_res.engine_internal_pool_mb} MiB), smi_peak={g_res.smi_peak_mb:.0f} MiB "
            f"(+{g_res.smi_peak_delta_mb:.0f} MiB)"
        )

        time.sleep(1.0)
        l_res = measure_llamacpp_subprocess(
            model_path, args.n_ctx, args.prompt_len, args.gen_len, flash_attn=args.flash_attn
        )
        results.append(l_res)
        print(
            f"  llama.cpp     : cuda_peak_delta={l_res.cuda_peak_delta_mb:7.1f} MiB, "
            f"smi_peak={l_res.smi_peak_mb:.0f} MiB (+{l_res.smi_peak_delta_mb:.0f} MiB)"
        )
        time.sleep(1.0)

    if not results:
        print("No models measured.")
        sys.exit(1)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(results[0]).keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))

    print(f"\nSaved VRAM report -> {out_csv} and {out_json}")


if __name__ == "__main__":
    main()
