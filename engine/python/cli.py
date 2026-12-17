"""CLI entry point for giggle-engine (`giggle-engine info --vram ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from engine.python.selftest import run_selftest
from engine.python.vram_estimator import estimate_vram


def _mib(num_bytes: int | float) -> float:
    return float(num_bytes) / (1024.0 * 1024.0)


def _format_vram_report(est: dict[str, Any]) -> str:
    cfg = est["config"]
    pred = est["predicted"]
    flr = est["floor"]
    dlt = est["delta_vs_floor"]
    formula = est["formula"]
    by_type = est["weights_by_type_floor"]

    lines = [
        f"Model: {est['model_name']} ({cfg['architecture']}, "
        f"{cfg['num_hidden_layers']}L, H={cfg['hidden_size']}, "
        f"KV_H={cfg['num_key_value_heads']}, d_head={cfg['head_dim']}, V={cfg['vocab_size']})",
        f"Weights: token_embd={cfg['embd_gguf_type']}, output={cfg['output_gguf_type']} "
        f"(tied={cfg['tied_embeddings']}) | Context: n_ctx={cfg['n_ctx']}, "
        f"kv_tokens={cfg['kv_tokens']}, kv_k={cfg['kv_k']}, kv_v={cfg['kv_v']}, "
        f"embd_mode={cfg['embd_mode']}",
        "-" * 78,
        f"{'Component':<24} {'Predicted (MiB)':>16} {'Floor (MiB)':>16} {'Delta (MiB)':>14}",
        "-" * 78,
    ]

    rows = [
        ("weights.embd", pred["weights_embd_bytes"], flr["weights_embd_bytes"]),
        ("weights.layer", pred["weights_layer_bytes"], flr["weights_layer_bytes"]),
        ("weights.output", pred["weights_output_bytes"], flr["weights_output_bytes"]),
        ("weights.total", pred["weights_total_bytes"], flr["weights_total_bytes"]),
        ("kv_cache (K+V)", pred["kv_bytes"], flr["kv_bytes"]),
        ("scratch", pred["scratch_bytes"], flr["scratch_bytes"]),
        ("cuda_context", pred["cuda_context_bytes"], flr["cuda_context_bytes"]),
        ("other", pred["other_bytes"], flr["other_bytes"]),
    ]
    for label, p_b, f_b in rows:
        lines.append(f"{label:<24} {_mib(p_b):>16.2f} {_mib(f_b):>16.2f} {_mib(p_b - f_b):>+14.2f}")

    lines.extend(
        [
            "-" * 78,
            f"{'POOL TOTAL (no ctx)':<24} {_mib(pred['pool_total_bytes']):>16.2f} "
            f"{_mib(flr['pool_total_bytes']):>16.2f} "
            f"{_mib(dlt['pool_bytes']):>+13.2f} ({dlt['pool_pct']:+.2f}%)",
            f"{'PROCESS TOTAL (+ctx)':<24} {_mib(pred['process_total_bytes']):>16.2f} "
            f"{_mib(flr['process_total_bytes']):>16.2f} "
            f"{_mib(dlt['bytes']):>+13.2f} ({dlt['pct']:+.2f}%)",
            "-" * 78,
            "Floor Formula:",
            f"  Pool_Floor    = {formula['pool_floor']}",
            f"  Process_Floor = {formula['process_floor']}",
            f"  KV / token    = {formula['kv_per_token_formula']} "
            f"x {cfg['kv_tokens']} tok = {_mib(flr['kv_bytes']):.2f} MiB",
            f"  Scratch floor = {formula['scratch_floor_formula']}",
            f"  CUDA context  = {formula['cuda_context_formula']}",
            "Floor Weights by Tensor Type:",
        ]
    )
    for t_name, info in sorted(by_type.items()):
        lines.append(
            f"  {t_name:<18} {info['tensors']:>4d} tensors   {_mib(info['bytes']):>9.2f} MiB"
        )
    return "\n".join(lines)


def _cmd_info(args: argparse.Namespace) -> int:
    if not args.vram:
        print("Specify --vram <model.gguf>", file=sys.stderr)
        return 2
    est = estimate_vram(
        Path(args.vram),
        n_ctx=args.ctx,
        kv_k=args.kv_k,
        kv_v=args.kv_v,
        embd_mode=args.embd_mode,
    )
    if args.json:
        print(json.dumps(est, indent=2))
    else:
        print(_format_vram_report(est))
    return 0


def _cmd_selftest(args: argparse.Namespace) -> int:
    report = run_selftest(
        model_path=args.model,
        gen_tokens=args.gen_tokens,
        runs=args.runs,
    )
    payload = json.dumps(report, indent=2)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(payload + "\n", encoding="utf-8")

    if args.json:
        print(payload)
    else:
        gpu = report["gpu"]
        disp = report["dispatch"]
        print(
            f"GPU: {gpu['name']} ({gpu['compute_capability']}) | Driver: {gpu['cuda_driver_version']} | "
            f"Toolkit: {report['nvcc_toolkit']} | Free VRAM: {gpu['free_vram_mb']:.1f}/{gpu['total_vram_mb']:.1f} MiB"
        )
        print(
            f"Path: {disp['active_path']} (tier={disp['verification_tier']}, force={disp['force_path_env']}, "
            f"cp_async={disp['features']['cp_async']}, bf16={disp['features']['native_bf16']}, dp4a={disp['features']['dp4a']})"
        )
        for kr in report["kernel_parity"]:
            flag = "PASS" if kr["passed"] else "FAIL"
            metric = (
                f"cos={kr['cosine_sim']} embd_diff={kr['embd_max_abs_diff']}"
                if "cosine_sim" in kr
                else f"max_diff={kr['max_abs_diff']}"
                if "max_abs_diff" in kr
                else f"tok={kr['got_token']}/{kr['expected_token']}"
            )
            print(f"  [{flag}] {kr['name']:<22} {metric}")
        sb = report["short_benchmark"]
        if sb.get("status") == "passed":
            print(
                f"Short Benchmark ({sb['model']}): {sb['median_tps']:.2f} tok/s (CV={sb['cv_percent']:.2f}%, pool={sb['pool_mb']:.2f} MiB)"
            )
        else:
            print(f"Short Benchmark: {sb.get('status')} ({sb.get('reason', '')})")
    return 0 if report["status"] == "passed" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="giggle-engine", description="Giggle Engine CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    info_p = subparsers.add_parser("info", help="Inspect model metadata and VRAM breakdown")
    info_p.add_argument("--vram", type=str, required=True, help="Path to GGUF model")
    info_p.add_argument("--ctx", type=int, default=4096, help="Context length (default: 4096)")
    info_p.add_argument("--kv-k", type=str, default="f16", help="K cache type: f16, q8_0, q4_0")
    info_p.add_argument("--kv-v", type=str, default="f16", help="V cache type: f16, q8_0, q4_0")
    info_p.add_argument(
        "--embd-mode",
        type=str,
        default="quantized",
        choices=["quantized", "host_pinned", "f16_dequant"],
        help="Embedding placement mode for prediction",
    )
    info_p.add_argument("--json", action="store_true", help="Output JSON")
    info_p.set_defaults(func=_cmd_info)

    self_p = subparsers.add_parser(
        "selftest",
        help="Run GPU arch dispatch, per-kernel/quant parity checks and short benchmark",
    )
    self_p.add_argument("--model", type=str, default=None, help="Optional GGUF model for decode bench")
    self_p.add_argument("--gen-tokens", type=int, default=64, help="Decode tokens per bench run")
    self_p.add_argument("--runs", type=int, default=3, help="Benchmark runs")
    self_p.add_argument("--json", action="store_true", help="Output JSON report to stdout")
    self_p.add_argument("--output-json", type=str, default=None, help="Write JSON report to file")
    self_p.set_defaults(func=_cmd_selftest)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
