"""Fair comparative benchmark harness: GiggleEngine vs source-built llama.cpp.

Protocol (M1b audit):
- Models: Qwen2.5-0.5B-Instruct, Qwen2.5-3B-Instruct, Llama-3.1-8B-Instruct (Q4_K_M)
- Same GGUF file, same n_ctx=4096, greedy sampling, isolated per-engine subprocesses
- Separate rows for:
  * tg256: pure decode (32 prompt tokens prefilled & synced BEFORE decode timer;
           times ONLY 256 single-token decode steps)
  * e2e_decode_256: end-to-end (32 prompt tokens prefill + 255 decode steps -> 256 tokens)
  * pp512: prompt processing (512 tokens, GPU-synced; giggle-engine is token-by-token until M4)
  * llama-bench (official CLI cross-check on pp512 & tg256)
- Reports median, stddev, CV%, min, max, TTFT, ratio vs llama.cpp, GPU temp & SM clocks.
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
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MODELS = [
    "data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "data/models/qwen2.5-3b-instruct-q4_k_m.gguf",
    "data/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
]

LLAMA_PROBE_BIN = PROJECT_ROOT / "engine" / "build" / "llama_probe"
LLAMA_BENCH_BIN = PROJECT_ROOT / "data" / "third_party" / "llama.cpp" / "build" / "bin" / "llama-bench"
LLAMA_BACKEND_DIR = PROJECT_ROOT / "data" / "third_party" / "llama.cpp" / "build" / "bin"


@dataclass
class ComparisonRow:
    timestamp: str
    model_name: str
    backend: str
    commit_hash: str
    test_type: str  # tg256, e2e_decode_256, pp512, llama_bench_tg256, llama_bench_pp512
    n_ctx: int
    prompt_tokens: int
    gen_tokens: int
    runs_count: int
    median_tps: float
    stddev_tps: float
    cv_percent: float
    min_tps: float
    max_tps: float
    ttft_ms: float
    vs_llamacpp_pct: float | None
    peak_vram_mb: float
    avg_temp_c: float
    avg_sm_clock_mhz: float
    notes: str = ""


def get_gpu_telemetry() -> dict[str, float]:
    """Query GPU utilization, VRAM used, temperature, and SM clock via NVML or nvidia-smi."""
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            sm_clk = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
            return {
                "gpu_util_pct": float(util.gpu),
                "vram_mb": float(mem.used) / (1024.0 * 1024.0),
                "temp_c": float(temp),
                "sm_clock_mhz": float(sm_clk),
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.current.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        parts = [float(p.strip()) for p in out.splitlines()[0].split(",")]
        return {
            "gpu_util_pct": parts[0],
            "vram_mb": parts[1],
            "temp_c": parts[2],
            "sm_clock_mhz": parts[3],
        }
    except Exception:
        return {"gpu_util_pct": 0.0, "vram_mb": 0.0, "temp_c": 0.0, "sm_clock_mhz": 0.0}


def get_git_commit(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir),
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _compute_stats(values: list[float]) -> tuple[float, float, float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    std = float(np.std(arr))
    cv = (std / med) * 100.0 if med > 0 else 0.0
    return (
        round(med, 2),
        round(std, 2),
        round(cv, 2),
        round(float(np.min(arr)), 2),
        round(float(np.max(arr)), 2),
    )


def _worker_giggle_bench(
    model_path: str,
    n_ctx: int,
    prompt_len: int,
    gen_len: int,
    pp_len: int,
    runs: int,
    warmup: int,
    host_embd: bool = False,
    kv_k: str = "f16",
    kv_v: str = "f16",
) -> None:
    """Isolated worker timing GiggleEngine using exact protocol parity with llama_probe."""
    from engine.python.giggle_engine import GiggleEngine

    engine = GiggleEngine(
        model_path, precision="native", max_seq_len=n_ctx, host_embd=host_embd, kv_k=kv_k, kv_v=kv_v
    )
    try:
        prompt = [100 + i * 7 for i in range(prompt_len)]

        # Warm-up
        for _ in range(warmup):
            engine.reset_kv_cache()
            tok, _ = engine.prefill_sample(prompt, return_logits=False)
            w_steps = min(gen_len, 128)
            for s in range(w_steps):
                tok, _ = engine.decode_step(tok, prompt_len + s, return_logits=False)

        tg_tps: list[float] = []
        e2e_tps: list[float] = []
        ttft_ms_list: list[float] = []
        temps: list[float] = []
        clocks: list[float] = []
        peak_vram = get_gpu_telemetry()["vram_mb"]

        for _ in range(runs):
            engine.reset_kv_cache()
            t_prefill_start = time.perf_counter()
            curr, _ = engine.prefill_sample(prompt, return_logits=False)
            t_prefill_done = time.perf_counter()

            t_tg_start = time.perf_counter()
            for s in range(gen_len):
                curr, _ = engine.decode_step(curr, prompt_len + s, return_logits=False)
            t_tg_done = time.perf_counter()

            ttft_s = t_prefill_done - t_prefill_start
            tg_s = t_tg_done - t_tg_start
            ttft_ms_list.append(ttft_s * 1000.0)
            tg_tps.append(float(gen_len) / tg_s)

            # Separate uninterrupted e2e pass: 32 prompt prefill + (gen_len - 1) decode steps
            engine.reset_kv_cache()
            t_e2e_start = time.perf_counter()
            curr, _ = engine.prefill_sample(prompt, return_logits=False)
            for s in range(gen_len - 1):
                curr, _ = engine.decode_step(curr, prompt_len + s, return_logits=False)
            t_e2e_done = time.perf_counter()
            e2e_tps.append(float(gen_len) / (t_e2e_done - t_e2e_start))

            telem = get_gpu_telemetry()
            temps.append(telem["temp_c"])
            clocks.append(telem["sm_clock_mhz"])
            peak_vram = max(peak_vram, telem["vram_mb"])

        pp_tps: list[float] = []
        if pp_len > 0:
            pp_prompt = [100 + (i % 1000) for i in range(pp_len)]
            for _ in range(2):
                engine.reset_kv_cache()
                engine.prefill_sample(pp_prompt, return_logits=False)

            for _ in range(runs):
                engine.reset_kv_cache()
                t0 = time.perf_counter()
                engine.prefill_sample(pp_prompt, return_logits=False)
                t1 = time.perf_counter()
                pp_tps.append(float(pp_len) / (t1 - t0))
                telem = get_gpu_telemetry()
                temps.append(telem["temp_c"])
                clocks.append(telem["sm_clock_mhz"])
                peak_vram = max(peak_vram, telem["vram_mb"])

        payload = {
            "tg_tps": tg_tps,
            "e2e_tps": e2e_tps,
            "ttft_ms": ttft_ms_list,
            "pp_tps": pp_tps,
            "temps": temps,
            "clocks": clocks,
            "peak_vram_mb": peak_vram,
        }
        print(json.dumps(payload))
    finally:
        engine.close()


def _run_giggle_bench_subprocess(
    model_path: str,
    n_ctx: int,
    prompt_len: int,
    gen_len: int,
    pp_len: int,
    runs: int,
    warmup: int,
    host_embd: bool = False,
    kv_k: str = "f16",
    kv_v: str = "f16",
) -> dict[str, Any]:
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
        "--pp-len",
        str(pp_len),
        "--runs",
        str(runs),
        "--warmup",
        str(warmup),
        "--kv-k",
        kv_k,
        "--kv-v",
        kv_v,
    ]
    if host_embd:
        cmd.append("--host-embd")
    out = subprocess.check_output(cmd, text=True).strip()
    return json.loads(out.splitlines()[-1])


def _run_llama_probe_subprocess(
    model_path: str,
    n_ctx: int,
    prompt_len: int,
    gen_len: int,
    pp_len: int,
    runs: int,
    warmup: int,
    flash_attn: str,
    type_k: str = "f16",
    type_v: str = "f16",
    n_batch: int = 2048,
    n_ubatch: int = 512,
) -> dict[str, Any]:
    if not LLAMA_PROBE_BIN.is_file():
        raise FileNotFoundError(f"Missing {LLAMA_PROBE_BIN}")
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{LLAMA_BACKEND_DIR}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        str(LLAMA_PROBE_BIN),
        "bench",
        "--model",
        model_path,
        "--backend-dir",
        str(LLAMA_BACKEND_DIR),
        "--n-ctx",
        str(n_ctx),
        "--n-batch",
        str(n_batch),
        "--n-ubatch",
        str(n_ubatch),
        "--prompt-len",
        str(prompt_len),
        "--gen-len",
        str(gen_len),
        "--pp-len",
        str(pp_len),
        "--runs",
        str(runs),
        "--warmup",
        str(warmup),
        "--flash-attn",
        flash_attn,
        "--type-k",
        type_k,
        "--type-v",
        type_v,
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    temps: list[float] = []
    clocks: list[float] = []
    peak_vram = 0.0
    while proc.poll() is None:
        telem = get_gpu_telemetry()
        temps.append(telem["temp_c"])
        clocks.append(telem["sm_clock_mhz"])
        peak_vram = max(peak_vram, telem["vram_mb"])
        time.sleep(1.0)

    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"llama_probe bench failed (rc={proc.returncode}): {stderr}")

    data = json.loads(stdout.strip().splitlines()[-1])
    if not temps:
        telem = get_gpu_telemetry()
        temps.append(telem["temp_c"])
        clocks.append(telem["sm_clock_mhz"])
        peak_vram = telem["vram_mb"]
    data["temps"] = temps
    data["clocks"] = clocks
    data["peak_vram_mb"] = peak_vram
    return data


def _run_llama_bench_cli(model_path: str, runs: int, flash_attn: str) -> list[dict[str, Any]]:
    if not LLAMA_BENCH_BIN.is_file():
        return []
    fa_arg = "1" if flash_attn == "on" else ("0" if flash_attn == "off" else "auto")
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{LLAMA_BACKEND_DIR}:{env.get('LD_LIBRARY_PATH', '')}"

    # Use a multi-prompt invocation inside the same llama-bench process so the 1st pp512 warms
    # SM clocks/cuBLAS and the 2nd pp512 + pp4096 + tg256 report stabilized numbers.
    out = subprocess.check_output(
        [
            str(LLAMA_BENCH_BIN),
            "-m",
            model_path,
            "-ngl",
            "99",
            "-fa",
            fa_arg,
            "-r",
            str(runs),
            "-p",
            "512,512,4096",
            "-n",
            "256",
            "-o",
            "json",
        ],
        env=env,
        text=True,
    )
    lines = out.strip().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip().startswith("["))
    parsed = json.loads("\n".join(lines[start:]))
    seen_pp = False
    filtered: list[dict[str, Any]] = []
    for item in parsed:
        if int(item.get("n_prompt", 0)) == 512 and not seen_pp:
            seen_pp = True
            continue
        filtered.append(item)
    return filtered


def _append_pair_rows(
    rows: list[ComparisonRow],
    ts: str,
    model_name: str,
    n_ctx: int,
    llamacpp_commit: str,
    giggle_commit: str,
    l_data: dict[str, Any],
    g_data: dict[str, Any],
    test_type: str,
    l_vals: list[float],
    g_vals: list[float],
    p_tok: int,
    g_tok: int,
    l_ttft: float,
    g_ttft: float,
    g_note: str,
    l_note: str,
) -> None:
    l_med, l_std, l_cv, l_min, l_max = _compute_stats(l_vals)
    g_med, g_std, g_cv, g_min, g_max = _compute_stats(g_vals)
    ratio = round((g_med / l_med) * 100.0, 2) if l_med > 0 else None

    rows.append(
        ComparisonRow(
            timestamp=ts,
            model_name=model_name,
            backend="llama.cpp (llama_probe)",
            commit_hash=llamacpp_commit,
            test_type=test_type,
            n_ctx=n_ctx,
            prompt_tokens=p_tok,
            gen_tokens=g_tok,
            runs_count=len(l_vals),
            median_tps=l_med,
            stddev_tps=l_std,
            cv_percent=l_cv,
            min_tps=l_min,
            max_tps=l_max,
            ttft_ms=round(l_ttft, 2),
            vs_llamacpp_pct=100.0,
            peak_vram_mb=round(float(l_data["peak_vram_mb"]), 1),
            avg_temp_c=round(float(np.mean(l_data["temps"])), 1),
            avg_sm_clock_mhz=round(float(np.mean(l_data["clocks"])), 1),
            notes=l_note,
        )
    )
    rows.append(
        ComparisonRow(
            timestamp=ts,
            model_name=model_name,
            backend="giggle-engine",
            commit_hash=giggle_commit,
            test_type=test_type,
            n_ctx=n_ctx,
            prompt_tokens=p_tok,
            gen_tokens=g_tok,
            runs_count=len(g_vals),
            median_tps=g_med,
            stddev_tps=g_std,
            cv_percent=g_cv,
            min_tps=g_min,
            max_tps=g_max,
            ttft_ms=round(g_ttft, 2),
            vs_llamacpp_pct=ratio,
            peak_vram_mb=round(float(g_data["peak_vram_mb"]), 1),
            avg_temp_c=round(float(np.mean(g_data["temps"])), 1),
            avg_sm_clock_mhz=round(float(np.mean(g_data["clocks"])), 1),
            notes=g_note,
        )
    )
    cv_flag = " [WARN: llama.cpp CV>=3%]" if l_cv >= 3.0 else ""
    print(
        f"  {test_type:15s} | llama.cpp={l_med:7.2f} tok/s (CV={l_cv:4.2f}%){cv_flag} "
        f"| giggle={g_med:7.2f} tok/s (CV={g_cv:4.2f}%) | ratio={ratio:.2f}%",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fair benchmark comparison: GiggleEngine vs llama.cpp."
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--gen-len", type=int, default=256)
    parser.add_argument("--pp-len", type=int, default=512)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--flash-attn", type=str, default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--skip-llama-bench", action="store_true")
    parser.add_argument("--host-embd", action="store_true")
    parser.add_argument("--kv-k", type=str, default="f16", choices=["f16", "q8_0", "q4_0"])
    parser.add_argument("--kv-v", type=str, default="f16", choices=["f16", "q8_0", "q4_0"])
    parser.add_argument("--n-batch", type=int, default=2048)
    parser.add_argument("--n-ubatch", type=int, default=512)
    parser.add_argument("--output-csv", type=str, default="docs/benchmarks/m1b_comparison.csv")
    parser.add_argument("--output-json", type=str, default="docs/benchmarks/m1b_comparison.json")
    parser.add_argument("--worker-giggle", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--single-model", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_giggle:
        assert args.single_model is not None
        _worker_giggle_bench(
            args.single_model,
            args.n_ctx,
            args.prompt_len,
            args.gen_len,
            args.pp_len,
            args.runs,
            args.warmup,
            host_embd=args.host_embd,
            kv_k=args.kv_k,
            kv_v=args.kv_v,
        )
        return

    giggle_commit = get_git_commit(PROJECT_ROOT)
    llamacpp_commit = get_git_commit(PROJECT_ROOT / "data" / "third_party" / "llama.cpp")
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    rows: list[ComparisonRow] = []

    for model_path in args.models:
        p = Path(model_path)
        if not p.is_file():
            print(f"[WARN] Skipping missing model: {model_path}")
            continue

        telem0 = get_gpu_telemetry()
        if telem0["gpu_util_pct"] > 15.0:
            print(
                f"[ERROR] GPU utilization is {telem0['gpu_util_pct']}% before benchmark; cannot guarantee idle conditions.",
                file=sys.stderr,
            )
            sys.exit(2)

        print(
            f"\n=== Benchmark Comparison: {p.name} (n_ctx={args.n_ctx}, runs={args.runs}, "
            f"temp={telem0['temp_c']}C, SM={telem0['sm_clock_mhz']}MHz) ==="
        )

        # 1. Source-built llama.cpp (same C API flow via llama_probe)
        l_data = _run_llama_probe_subprocess(
            model_path,
            args.n_ctx,
            args.prompt_len,
            args.gen_len,
            args.pp_len,
            args.runs,
            args.warmup,
            args.flash_attn,
            type_k=args.kv_k,
            type_v=args.kv_v,
            n_batch=args.n_batch,
            n_ubatch=args.n_ubatch,
        )
        time.sleep(1.0)

        # 2. GiggleEngine
        g_data = _run_giggle_bench_subprocess(
            model_path,
            args.n_ctx,
            args.prompt_len,
            args.gen_len,
            args.pp_len,
            args.runs,
            args.warmup,
            host_embd=args.host_embd,
            kv_k=args.kv_k,
            kv_v=args.kv_v,
        )
        time.sleep(1.0)

        l_ttft_med = float(np.median(l_data["ttft_ms"]))
        g_ttft_med = float(np.median(g_data["ttft_ms"]))
        _append_pair_rows(
            rows,
            ts,
            p.name,
            args.n_ctx,
            llamacpp_commit,
            giggle_commit,
            l_data,
            g_data,
            "tg256",
            l_data["tg_tps"],
            g_data["tg_tps"],
            args.prompt_len,
            args.gen_len,
            l_ttft_med,
            g_ttft_med,
            "pure 256 single-token decode steps (prompt prefilled first)",
            f"fa={args.flash_attn}, GPU backend greedy sampler, pure 256 decode steps",
        )
        _append_pair_rows(
            rows,
            ts,
            p.name,
            args.n_ctx,
            llamacpp_commit,
            giggle_commit,
            l_data,
            g_data,
            "e2e_decode_256",
            l_data["e2e_tps"],
            g_data["e2e_tps"],
            args.prompt_len,
            args.gen_len,
            l_ttft_med,
            g_ttft_med,
            "32 prompt tokens (token-by-token prefill) + 255 decode steps",
            f"fa={args.flash_attn}, GPU backend greedy sampler, 32 prompt prefill + 255 decode steps",
        )
        if args.pp_len > 0:
            _append_pair_rows(
                rows,
                ts,
                p.name,
                args.n_ctx,
                llamacpp_commit,
                giggle_commit,
                l_data,
                g_data,
                f"pp{args.pp_len}",
                l_data["pp_tps"],
                g_data["pp_tps"],
                args.pp_len,
                0,
                0.0,
                0.0,
                "token-by-token GEMV prefill loop (GEMM batched prefill is M4)",
                f"fa={args.flash_attn}, n_batch=2048, n_ubatch=512",
            )

        # 3. Official llama-bench reference cross-check
        if not args.skip_llama_bench:
            lb_entries = _run_llama_bench_cli(model_path, args.runs, args.flash_attn)
            for item in lb_entries:
                n_p = int(item.get("n_prompt", 0))
                n_g = int(item.get("n_gen", 0))
                samples = [float(ns) for ns in item.get("samples_ns", [])]
                if not samples:
                    tps_vals = [float(item.get("avg_ts", 0.0))]
                else:
                    toks = n_p if n_p > 0 else n_g
                    tps_vals = [toks / (ns / 1e9) for ns in samples if ns > 0]
                med, std, cv, mn, mx = _compute_stats(tps_vals)
                t_name = f"llama_bench_pp{n_p}" if n_p > 0 else f"llama_bench_tg{n_g}"
                rows.append(
                    ComparisonRow(
                        timestamp=ts,
                        model_name=p.name,
                        backend="llama-bench (CLI)",
                        commit_hash=llamacpp_commit,
                        test_type=t_name,
                        n_ctx=n_p + n_g,
                        prompt_tokens=n_p,
                        gen_tokens=n_g,
                        runs_count=len(tps_vals),
                        median_tps=med,
                        stddev_tps=std,
                        cv_percent=cv,
                        min_tps=mn,
                        max_tps=mx,
                        ttft_ms=0.0,
                        vs_llamacpp_pct=None,
                        peak_vram_mb=0.0,
                        avg_temp_c=0.0,
                        avg_sm_clock_mhz=0.0,
                        notes="official llama-bench CLI (-ngl 99, n_ctx=n_p+n_g)",
                    )
                )
                print(
                    f"  {t_name:15s} | llama-bench={med:7.2f} tok/s (CV={cv:4.2f}%)"
                )
            time.sleep(1.0)

    if not rows:
        print("No benchmark rows recorded.")
        sys.exit(1)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))

    print(f"\nSaved benchmark comparison -> {out_csv} and {out_json}")


if __name__ == "__main__":
    main()
