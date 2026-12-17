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
    smi_proc_load_mb: float
    smi_proc_peak_mb: float
    cuda_baseline_used_mb: float
    cuda_load_delta_mb: float
    cuda_peak_delta_mb: float
    cuda_peak_total_used_mb: float
    cuda_unload_residual_mb: float
    engine_internal_pool_mb: float | None = None
    weights_embd_mb: float | None = None
    weights_layer_mb: float | None = None
    weights_output_mb: float | None = None
    kv_mb: float | None = None
    scratch_mb: float | None = None
    other_mb: float | None = None
    floor_pool_mb: float | None = None
    pool_vs_floor_pct: float | None = None
    floor_process_mb: float | None = None
    proc_vs_floor_pct: float | None = None
    vs_floor_pct: float | None = None
    vs_llamacpp_proc_pct: float | None = None
    vs_llamacpp_cuda_pct: float | None = None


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


def query_process_vram_mb(pid: int) -> float:
    """Return per-process GPU used_memory in MiB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and int(parts[0]) == pid:
                return float(parts[1])
    except Exception:
        pass
    return 0.0


def _mib(num_bytes: int | float) -> float:
    return round(float(num_bytes) / (1024.0 * 1024.0), 2)


def _measure_giggle_worker(
    model_path: str,
    n_ctx: int,
    prompt_len: int,
    gen_len: int,
    host_embd: bool = False,
    kv_k: str = "f16",
    kv_v: str = "f16",
) -> None:
    """Child-process worker measuring GiggleEngine VRAM cleanly."""
    from engine.python.giggle_engine import GiggleEngine, cuda_mem_get_info
    from engine.python.vram_estimator import estimate_vram

    pid = os.getpid()
    # Measure OS-level nvidia-smi before CUDA primary context creation (matches llama_probe)
    smi_base = query_nvidia_smi_used_mb()
    # First call initializes CUDA primary context; second captures steady baseline
    cuda_mem_get_info()
    base_free, total_bytes = cuda_mem_get_info()
    smi_ctx_mb = query_process_vram_mb(pid)

    engine = GiggleEngine(
        model_path, precision="native", max_seq_len=n_ctx, host_embd=host_embd, kv_k=kv_k, kv_v=kv_v
    )
    after_load_free, _ = cuda_mem_get_info()
    smi_load = query_nvidia_smi_used_mb()
    smi_proc_load = query_process_vram_mb(pid)

    prompt = [100 + (i * 7) % 1000 for i in range(prompt_len)]
    engine.reset_kv_cache()
    curr, _ = engine.prefill_sample(prompt, return_logits=False)
    for step in range(gen_len):
        curr, _ = engine.decode_step(curr, prompt_len + step, return_logits=False)

    after_run_free, _ = cuda_mem_get_info()
    smi_peak = max(smi_load, query_nvidia_smi_used_mb())
    smi_proc_peak = max(smi_proc_load, query_process_vram_mb(pid))
    bd = engine.get_vram_breakdown()
    est = estimate_vram(
        model_path,
        n_ctx=n_ctx,
        kv_k=kv_k,
        kv_v=kv_v,
        kv_tokens=prompt_len + gen_len,
        embd_mode="host_pinned" if host_embd else "quantized",
        cuda_context_bytes=int(smi_ctx_mb * 1024 * 1024) if smi_ctx_mb > 0 else 162 * 1024 * 1024,
    )

    engine.close()
    del engine
    after_unload_free, _ = cuda_mem_get_info()
    smi_unload = query_nvidia_smi_used_mb()

    floor_pool_bytes = est["floor"]["pool_total_bytes"]
    pool_vs_floor_pct = (
        round((float(bd["total_pool_bytes"]) / floor_pool_bytes - 1.0) * 100.0, 2)
        if floor_pool_bytes > 0
        else 0.0
    )
    floor_proc_bytes = est["floor"]["process_total_bytes"]
    actual_proc_bytes = (
        int(smi_proc_peak * 1024 * 1024)
        if smi_proc_peak > 0
        else int(bd["total_pool_bytes"] + int(smi_ctx_mb * 1024 * 1024))
    )
    proc_vs_floor_pct = (
        round((actual_proc_bytes / floor_proc_bytes - 1.0) * 100.0, 2)
        if floor_proc_bytes > 0
        else 0.0
    )

    payload = {
        "total_bytes": total_bytes,
        "baseline_free_bytes": base_free,
        "after_load_free_bytes": after_load_free,
        "after_run_free_bytes": after_run_free,
        "after_unload_free_bytes": after_unload_free,
        "load_delta_bytes": base_free - after_load_free,
        "peak_delta_bytes": base_free - after_run_free,
        "unload_residual_bytes": base_free - after_unload_free,
        "internal_pool_bytes": bd["total_pool_bytes"],
        "weights_embd_bytes": bd["weights_embd_bytes"],
        "weights_layer_bytes": bd["weights_layer_bytes"],
        "weights_output_bytes": bd["weights_output_bytes"],
        "kv_bytes": bd["kv_bytes"],
        "scratch_bytes": bd["scratch_bytes"],
        "other_bytes": bd["other_bytes"],
        "floor_pool_bytes": floor_pool_bytes,
        "pool_vs_floor_pct": pool_vs_floor_pct,
        "floor_process_bytes": floor_proc_bytes,
        "proc_vs_floor_pct": proc_vs_floor_pct,
        "vs_floor_pct": proc_vs_floor_pct,
        "smi_baseline_mb": smi_base,
        "smi_after_load_mb": smi_load,
        "smi_peak_mb": smi_peak,
        "smi_after_unload_mb": smi_unload,
        "smi_proc_load_mb": smi_proc_load,
        "smi_proc_peak_mb": smi_proc_peak,
    }
    print(json.dumps(payload))


def measure_giggle_subprocess(
    model_path: str,
    n_ctx: int,
    prompt_len: int,
    gen_len: int,
    host_embd: bool = False,
    kv_k: str = "f16",
    kv_v: str = "f16",
) -> VRAMResult:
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
        "--type-k",
        kv_k,
        "--type-v",
        kv_v,
    ]
    if host_embd:
        cmd.append("--host-embd")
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
        smi_proc_load_mb=round(float(data["smi_proc_load_mb"]), 2),
        smi_proc_peak_mb=round(float(data["smi_proc_peak_mb"]), 2),
        cuda_baseline_used_mb=_mib(total_bytes - int(data["baseline_free_bytes"])),
        cuda_load_delta_mb=_mib(int(data["load_delta_bytes"])),
        cuda_peak_delta_mb=_mib(int(data["peak_delta_bytes"])),
        cuda_peak_total_used_mb=_mib(total_bytes - int(data["after_run_free_bytes"])),
        cuda_unload_residual_mb=_mib(int(data["unload_residual_bytes"])),
        engine_internal_pool_mb=_mib(int(data["internal_pool_bytes"])),
        weights_embd_mb=_mib(int(data["weights_embd_bytes"])),
        weights_layer_mb=_mib(int(data["weights_layer_bytes"])),
        weights_output_mb=_mib(int(data["weights_output_bytes"])),
        kv_mb=_mib(int(data["kv_bytes"])),
        scratch_mb=_mib(int(data["scratch_bytes"])),
        other_mb=_mib(int(data["other_bytes"])),
        floor_pool_mb=_mib(int(data["floor_pool_bytes"])),
        pool_vs_floor_pct=float(data["pool_vs_floor_pct"]),
        floor_process_mb=_mib(int(data["floor_process_bytes"])),
        proc_vs_floor_pct=float(data["proc_vs_floor_pct"]),
        vs_floor_pct=float(data["vs_floor_pct"]),
    )


def measure_llamacpp_subprocess(
    model_path: str,
    n_ctx: int,
    prompt_len: int,
    gen_len: int,
    flash_attn: str = "auto",
    type_k: str = "f16",
    type_v: str = "f16",
    n_batch: int = 2048,
    n_ubatch: int = 512,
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
        "--n-batch",
        str(n_batch),
        "--n-ubatch",
        str(n_ubatch),
        "--prompt-len",
        str(prompt_len),
        "--gen-len",
        str(gen_len),
        "--flash-attn",
        flash_attn,
        "--type-k",
        type_k,
        "--type-v",
        type_v,
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    smi_peak = smi_base
    smi_proc_peak = 0.0
    while proc.poll() is None:
        smi_cur = query_nvidia_smi_used_mb()
        if smi_cur > smi_peak:
            smi_peak = smi_cur
        proc_cur = query_process_vram_mb(proc.pid)
        if proc_cur > smi_proc_peak:
            smi_proc_peak = proc_cur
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
        smi_proc_load_mb=round(smi_proc_peak, 2),
        smi_proc_peak_mb=round(smi_proc_peak, 2),
        cuda_baseline_used_mb=_mib(total_bytes - int(data["baseline_free_bytes"])),
        cuda_load_delta_mb=_mib(int(data["load_delta_bytes"])),
        cuda_peak_delta_mb=_mib(int(data["peak_delta_bytes"])),
        cuda_peak_total_used_mb=_mib(total_bytes - int(data["after_run_free_bytes"])),
        cuda_unload_residual_mb=_mib(int(data["unload_residual_bytes"])),
        engine_internal_pool_mb=None,
    )


def _measure_giggle_curve_worker(
    model_path: str,
    n_ctx: int,
    host_embd: bool = False,
    kv_k: str = "f16",
    kv_v: str = "f16",
) -> None:
    """Measure GiggleEngine VRAM at checkpoints 0 (load), 256, 1024, n_ctx."""
    from engine.python.giggle_engine import GiggleEngine, cuda_mem_get_info

    pid = os.getpid()
    cuda_mem_get_info()
    base_free, total_bytes = cuda_mem_get_info()

    engine = GiggleEngine(
        model_path, precision="native", max_seq_len=n_ctx, host_embd=host_embd, kv_k=kv_k, kv_v=kv_v
    )
    checkpoints: list[dict[str, float | int]] = []

    def _snap(tokens: int) -> None:
        cur_free, _ = cuda_mem_get_info()
        bd = engine.get_vram_breakdown()
        smi_proc = query_process_vram_mb(pid)
        checkpoints.append(
            {
                "tokens": tokens,
                "smi_proc_mb": round(smi_proc, 2),
                "cuda_delta_mb": _mib(base_free - cur_free),
                "total_vram_mb": _mib(total_bytes),
                "pool_mb": _mib(bd["total_pool_bytes"]),
                "kv_mb": _mib(bd["kv_bytes"]),
                "scratch_mb": _mib(bd["scratch_bytes"]),
            }
        )

    engine.reset_kv_cache()
    _snap(0)

    curr, _ = engine.prefill_sample([100], return_logits=False)
    targets = {256, 1024, n_ctx}
    for pos in range(1, n_ctx):
        curr, _ = engine.decode_step(curr, pos, return_logits=False)
        total_tok = pos + 1
        if total_tok in targets:
            _snap(total_tok)

    engine.close()
    del engine
    print(json.dumps({"checkpoints": checkpoints}))


def _measure_llamacpp_curve_subprocess(
    model_path: str,
    n_ctx: int,
    flash_attn: str = "auto",
    type_k: str = "f16",
    type_v: str = "f16",
    n_batch: int = 2048,
    n_ubatch: int = 512,
) -> list[dict[str, float | int]]:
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
        "--n-batch",
        str(n_batch),
        "--n-ubatch",
        str(n_ubatch),
        "--flash-attn",
        flash_attn,
        "--type-k",
        type_k,
        "--type-v",
        type_v,
        "--curve",
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout is not None and proc.stdin is not None
    checkpoints: list[dict[str, float | int]] = []
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg.get("event") == "ckpt":
            smi_proc = query_process_vram_mb(proc.pid)
            checkpoints.append(
                {
                    "tokens": int(msg["tokens"]),
                    "smi_proc_mb": round(smi_proc, 2),
                    "cuda_delta_mb": _mib(int(msg["cuda_delta_bytes"])),
                    "total_vram_mb": _mib(int(msg["total_bytes"])),
                }
            )
            proc.stdin.write("\n")
            proc.stdin.flush()
    proc.stdin.close()
    stderr = proc.stderr.read() if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"llama_probe vram --curve failed (rc={rc}): {stderr}")
    return checkpoints


def _run_vram_curve(args: argparse.Namespace) -> None:
    curve_rows: list[dict[str, Any]] = []
    ts = time.strftime("%Y-%m-%d %H:%M:%S")

    for model_path in args.models:
        p = Path(model_path)
        if not p.is_file():
            print(f"[WARN] Skipping missing model: {model_path}")
            continue
        print(f"\n=== VRAM-vs-Tokens Curve ({p.name}, n_ctx={args.n_ctx}, host_embd={args.host_embd}) ===")

        g_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-giggle-curve",
            "--single-model",
            model_path,
            "--n-ctx",
            str(args.n_ctx),
            "--type-k",
            args.type_k,
            "--type-v",
            args.type_v,
        ]
        if args.host_embd:
            g_cmd.append("--host-embd")
        g_out = subprocess.check_output(g_cmd, text=True).strip()
        g_ckpts = json.loads(g_out.splitlines()[-1])["checkpoints"]

        l_by_tok: dict[int, dict[str, float | int]] = {}
        if not args.skip_llamacpp:
            time.sleep(1.0)
            l_ckpts = _measure_llamacpp_curve_subprocess(
                model_path,
                args.n_ctx,
                flash_attn=args.flash_attn,
                type_k=args.type_k,
                type_v=args.type_v,
                n_batch=args.n_batch,
                n_ubatch=args.n_ubatch,
            )
            l_by_tok = {int(c["tokens"]): c for c in l_ckpts}
            for c in l_ckpts:
                curve_rows.append(
                    {
                        "timestamp": ts,
                        "model_name": p.name,
                        "backend": "llama.cpp",
                        "n_ctx": args.n_ctx,
                        "host_embd": False,
                        "tokens": c["tokens"],
                        "smi_proc_mb": c["smi_proc_mb"],
                        "cuda_delta_mb": c["cuda_delta_mb"],
                        "pool_mb": None,
                        "kv_mb": None,
                        "scratch_mb": None,
                        "vs_llamacpp_proc_pct": 100.0,
                        "vs_llamacpp_cuda_pct": 100.0,
                    }
                )
            time.sleep(1.0)

        for c in g_ckpts:
            tok = int(c["tokens"])
            lc = l_by_tok.get(tok)
            ratio_proc = (
                round(float(c["smi_proc_mb"]) / float(lc["smi_proc_mb"]) * 100.0, 2)
                if lc and float(lc["smi_proc_mb"]) > 0
                else None
            )
            ratio_cuda = (
                round(float(c["cuda_delta_mb"]) / float(lc["cuda_delta_mb"]) * 100.0, 2)
                if lc and float(lc["cuda_delta_mb"]) > 0
                else None
            )
            curve_rows.append(
                {
                    "timestamp": ts,
                    "model_name": p.name,
                    "backend": "giggle-engine",
                    "n_ctx": args.n_ctx,
                    "host_embd": args.host_embd,
                    "tokens": tok,
                    "smi_proc_mb": c["smi_proc_mb"],
                    "cuda_delta_mb": c["cuda_delta_mb"],
                    "pool_mb": c["pool_mb"],
                    "kv_mb": c["kv_mb"],
                    "scratch_mb": c["scratch_mb"],
                    "vs_llamacpp_proc_pct": ratio_proc,
                    "vs_llamacpp_cuda_pct": ratio_cuda,
                }
            )
            l_str = f"{lc['smi_proc_mb']:.0f}" if lc else "-"
            r_str = f"{ratio_proc:.2f}%" if ratio_proc is not None else "-"
            print(
                f"  tok={tok:4d} | giggle smi_proc={c['smi_proc_mb']:6.0f} MiB "
                f"(cuda={c['cuda_delta_mb']:6.1f}, pool={c['pool_mb']:6.2f}, kv={c['kv_mb']:5.2f}) "
                f"| llama smi_proc={l_str:>6s} MiB | ratio={r_str}"
            )

    if not curve_rows:
        print("No curve rows recorded.")
        sys.exit(1)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(curve_rows, indent=2) + "\n", encoding="utf-8")

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        writer.writeheader()
        for r in curve_rows:
            writer.writerow(r)
    print(f"\nSaved VRAM curve -> {out_csv} and {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Symmetric VRAM comparison (GiggleEngine vs llama.cpp at n_ctx=4096)."
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="GGUF model paths")
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--gen-len", type=int, default=256)
    parser.add_argument("--flash-attn", type=str, default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--type-k", type=str, default="f16", choices=["f16", "q8_0", "q4_0"])
    parser.add_argument("--type-v", type=str, default="f16", choices=["f16", "q8_0", "q4_0"])
    parser.add_argument("--n-batch", type=int, default=2048)
    parser.add_argument("--n-ubatch", type=int, default=512)
    parser.add_argument(
        "--curve",
        action="store_true",
        help="Measure VRAM-vs-tokens curve at checkpoints 0 (load), 256, 1024, 4096",
    )
    parser.add_argument(
        "--host-embd", action="store_true", help="Keep untied input embeddings on host"
    )
    parser.add_argument("--skip-llamacpp", action="store_true", help="Measure giggle-engine only")
    parser.add_argument("--output-csv", type=str, default="docs/benchmarks/m1b_vram_comparison.csv")
    parser.add_argument(
        "--output-json", type=str, default="docs/benchmarks/m1b_vram_comparison.json"
    )
    # Internal single-process worker mode for GiggleEngine
    parser.add_argument("--worker-giggle", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-giggle-curve", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--single-model", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_giggle:
        assert args.single_model is not None
        _measure_giggle_worker(
            args.single_model,
            args.n_ctx,
            args.prompt_len,
            args.gen_len,
            host_embd=args.host_embd,
            kv_k=args.type_k,
            kv_v=args.type_v,
        )
        return
    if args.worker_giggle_curve:
        assert args.single_model is not None
        _measure_giggle_curve_worker(
            args.single_model,
            args.n_ctx,
            host_embd=args.host_embd,
            kv_k=args.type_k,
            kv_v=args.type_v,
        )
        return

    if args.curve:
        _run_vram_curve(args)
        return

    results: list[VRAMResult] = []
    for model_path in args.models:
        p = Path(model_path)
        if not p.is_file():
            print(f"[WARN] Skipping missing model: {model_path}")
            continue

        print(f"\n=== VRAM Audit ({p.name}, n_ctx={args.n_ctx}) ===")
        g_res = measure_giggle_subprocess(
            model_path,
            args.n_ctx,
            args.prompt_len,
            args.gen_len,
            host_embd=args.host_embd,
            kv_k=args.type_k,
            kv_v=args.type_v,
        )
        results.append(g_res)
        print(
            f"  giggle-engine : cuda_peak_delta={g_res.cuda_peak_delta_mb:7.1f} MiB "
            f"(pool={g_res.engine_internal_pool_mb} MiB), smi_peak={g_res.smi_peak_mb:.0f} MiB "
            f"(+{g_res.smi_peak_delta_mb:.0f} MiB)"
        )

        if not args.skip_llamacpp:
            time.sleep(1.0)
            l_res = measure_llamacpp_subprocess(
                model_path,
                args.n_ctx,
                args.prompt_len,
                args.gen_len,
                flash_attn=args.flash_attn,
                type_k=args.type_k,
                type_v=args.type_v,
                n_batch=args.n_batch,
                n_ubatch=args.n_ubatch,
            )
            l_res.vs_llamacpp_proc_pct = 100.0
            l_res.vs_llamacpp_cuda_pct = 100.0
            if l_res.smi_proc_peak_mb > 0:
                g_res.vs_llamacpp_proc_pct = round(
                    g_res.smi_proc_peak_mb / l_res.smi_proc_peak_mb * 100.0, 2
                )
            if l_res.cuda_peak_delta_mb > 0:
                g_res.vs_llamacpp_cuda_pct = round(
                    g_res.cuda_peak_delta_mb / l_res.cuda_peak_delta_mb * 100.0, 2
                )
            results.append(l_res)
            print(
                f"  llama.cpp     : cuda_peak_delta={l_res.cuda_peak_delta_mb:7.1f} MiB, "
                f"smi_proc_peak={l_res.smi_proc_peak_mb:.0f} MiB | "
                f"ratio(smi_proc={g_res.vs_llamacpp_proc_pct}%, cuda={g_res.vs_llamacpp_cuda_pct}%)"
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
