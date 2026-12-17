# Giggle Engine GPU Compatibility & Verification Matrix

## Verification Tiers (Strict Policy)
No architecture is advertised beyond its verified status:
1. **Built:** CUDA ELF (`cubin` / `ptx`) compiled cleanly and inspected via `cuobjdump --dump-sass` for unsupported instructions.
2. **Emulated path verified:** Runtime dispatch forced to the target generation (`GIGGLE_FORCE_PATH=sm75|sm80|sm89|sm120`) on RTX 5070 (`sm_120`) with feature flags (`cp_async`, `native_bf16`, shared memory limit, block config) capped to the target arch; passes `giggle-engine selftest` kernel/quant parity and 64-token decode check. **Never labelled hardware verified.**
3. **Hardware verified:** Executed directly on physical silicon of that architecture.

---

## Architecture Matrix (`sm_75` .. `sm_120`)

| Architecture | Examples | Target Build | Built (`cuobjdump`) | Emulated Path Verified | Hardware Verified | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`sm_75`** (Turing) | RTX 2060–2080 Ti, T4 | `75-real` + `75-virtual` PTX | **Yes** (34,023 SASS lines, 0 async/Hopper) | **Yes** (`346.13` tok/s, `CV=0.82%`) | No | `cp_async=False`, `native_bf16=False`, `smem=48 KB` (`64 KB` opt-in), 4 warps/blk GEMV |
| **`sm_80`** (Ampere) | A100 | `80-real` | **Yes** (34,103 SASS lines, 0 Hopper) | **Yes** (`345.42` tok/s, `CV=2.61%`) | No | `cp_async=True`, `native_bf16=True`, `dp4a=True` |
| **`sm_86`** (Ampere Consumer) | RTX 3060–3090 Ti | `86-real` | **Yes** (34,311 SASS lines, 0 Hopper) | Covered by `sm80` path (`CV` parity) | No | Uses `sm80` runtime dispatch bucket + `101 KB` opt-in smem |
| **`sm_89`** (Ada Lovelace) | RTX 4060–4090, L4 | `89-real` | **Yes** (34,311 SASS lines, 0 Hopper) | **Yes** (`346.19` tok/s, `CV=0.12%`) | No | `fp8_tc=True`, `dp4a=True`, `101 KB` opt-in smem |
| **`sm_90`** (Hopper) | H100 / H200 | `90-real` | **Yes** (27,048 SASS lines) | Covered by `sm89` baseline bucket | No | Requires Hopper hardware for H100 tensor-core verification |
| **`sm_100`** (Blackwell DC) | B100 / B200 | `100-real` | **Yes** (28,168 SASS lines) | Covered by `sm89` baseline bucket | No | Datacenter Blackwell untested on silicon |
| **`sm_120`** (Blackwell GeForce) | **RTX 5070 12GB** | `120-real` | **Yes** (27,688 SASS lines) | N/A (Native) | **Yes** (`343.55` tok/s, `CV=0.26%`) | Primary dev & full-matrix verified GPU (`Driver 620.85.02`, `CUDA 13.5.79`) |

*Pre-Turing (`cc < 75`, Volta/Pascal/Maxwell) is explicitly rejected at load by `giggle_get_runtime_arch_info` (`engine/src/giggle_engine.cu`).*

---

## CMake Options & Multi-Arch Fatbin Overhead
- `GIGGLE_CUDA_ARCHS` (default: `"120"` native dev build on 16 GB RAM hosts; release check: `"75;80;86;89;90;100;120"`).
- `GIGGLE_CUDA_PTX_LOWEST` (`ON` by default): embeds PTX only for the lowest target (`sm_75`), verified across all 13 translation units via `cuobjdump -all --list-ptx`.
- **VRAM Impact (`Qwen2.5-0.5B-Instruct Q4_K_M`, `host_embd=True`, RTX 5070):**

| Build | Binary Size | `CUDA_MODULE_LOADING` | Empty Ctx VRAM | Loaded + Gen VRAM | Pool Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Single-Arch (`120-real;120-virtual`) | `1.7 MB` | `LAZY` / `EAGER` | `162 MiB` | `538 MiB` | `374.35 MiB` |
| Multi-Arch (`75;80;86;89;90;100;120` + `75` PTX) | `4.4 MB` | `LAZY` / `EAGER` | `162 MiB` | **`538 MiB`** (`+0 MiB`) | `374.35 MiB` |

---

## Minimum Driver vs CUDA Toolkit Matrix

| CUDA Toolkit | Minimum Linux Driver | Host Status |
| :--- | :---: | :--- |
| **CUDA 13.x** (`13.5` tested) | **>= 580** | **Verified** (`CUDA 13.5.79` + Driver `620.85.02`) |
| **CUDA 12.8 – 12.9** | **>= 570** (`12.0+`: `>= 525`) | **NOT verified** on host (`nvcc 12.8` not installed; zero CUDA-13-only APIs used) |

---

## Self-Test & Reporting Issues
Run the portability selftest and attach the JSON output using the **GPU Compatibility Report** issue template (`.github/ISSUE_TEMPLATE/gpu_compatibility_report.yml`):
```bash
.venv/bin/python -m engine.python.cli selftest --json
.venv/bin/python scripts/doctor.py
```

### NOT Verified
- Physical execution on `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, and `sm_100` GPUs.
- Compilation under `nvcc 12.8` (only `CUDA 13.5.79` is installed on the dev workstation).
- Per-device autotuner JSON cache (`~/.cache/giggle-engine/<gpu-uuid>-<version>.json` — deferred past M2h skeleton).
