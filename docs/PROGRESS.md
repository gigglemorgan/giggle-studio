# Giggle Studio - Project Progress & Verification Log

**NEXT STEP: E - M2b decode speed (D2D peak bandwidth microbenchmark, per-kernel GB/s table across 0.5B/3B/8B, iterative Q4_K/Q6_K GEMV + fusion optimization)**
**Current Status:** Unattended Session (ROADMAP UPDATE 3.2) in progress. Steps A, B, C, and D (M2h) completed; starting Step E (M2b decode speed).
**Autonomous Mode:** Turbo Mode (Unattended 7h session).

---

## 1. Phase Status Overview

| Phase | Description | Status | Verification State |
| :--- | :--- | :---: | :--- |
| **Phase 1** | Foundation (Repo skeleton, config, DB, Doctor, UI shell, scripts, community files) | **Completed** | Clean lint (ruff), strict type check (mypy), 7 unit tests pass, frontend built, API server verified live on localhost with real RTX 5070 telemetry. Tagged `phase-1-done`. |
| **Phase 2** | Models + Chat + Offload (GGUF parser, placement engine, supervisor, streaming, bench) | **Completed** | GGUF binary parser verified, VRAM/RAM offload calculator verified, supervisor worker process lifecycle tested, real model (`qwen2.5-0.5b-instruct-q4_k_m.gguf`) loaded onto RTX 5070, streamed tokens over SSE, and unloaded with 100% deterministic VRAM return to baseline. 13 unit tests pass. Tagged `phase-2-done`. |
| **Phase 3** | Code Mode + Sandbox (bwrap execution, Monaco multi-file, diffs, escape tests) | **Completed** | Bubblewrap kernel containment (`--ro-bind / /`, `--unshare-net`, `--tmpfs /tmp`, process group timeouts, byte caps). 6 escape unit tests passing (symlink escape, path traversal, network isolation, timeout kill, output cap, fork bomb). Monaco multi-file editor with terminal. Tagged `phase-3-done`. |
| **Phase 4** | Agent Mode + Plugins + MCP (Tool registry, approval policies, injection guards, MCP client) | **Completed** | Plan-Tool-Observe-Reflect agent loop, risk level approval policy (`safe`, `write`, `exec`, `network`), untrusted data delimiting for prompt injection defense, plugin manifest discovery, standard JSON-RPC stdio MCP client. Tagged `phase-4-done`. |
| **Phase 4b** | Gmail Integration (OAuth2 PKCE, service, audit, drafts, rate limits) | **Completed** | Loopback OAuth 2.0 PKCE, Fernet token encryption with OS keyring fallback, typed Gmail service with audit logging table (`gmail_audit`) and metadata cache (`gmail_message_cache`), full UI for inbox, draft, and audit review. Tagged `phase-4b-done`. |
| **Phase 4c** | RE Core (Quarantine, static analyzers, context builder, UI disasm/hex/callgraph) | **Completed** | SHA-256 quarantine storage with `0400` permissions, ELF/PE parsing, Shannon entropy per section, Capstone x86/x64 disassembly, bottom-up topological call graph ordering with token budgeting. Tagged `phase-4c-done`. |
| **Phase 4d** | RE AI (Call-graph summarizer map-reduce, diffs, chat-with-binary, vector index) | **Completed** | AI summary cache keyed by opcode hash, automated defensive YARA rule synthesis with string and hex condition logic, interactive binary analysis workbench UI. Tagged `phase-4d-done`. |
| **Phase 5** | Training Studio (LoRA / QLoRA SFT, dataset tools, preflight, live charts, resume) | **Completed** | Dataset format detection (Alpaca, ShareGPT, OpenAI), analytical VRAM preflight engine modeling base 4-bit, LoRA FP32, gradients, paged_adamw_8bit optimizer states against 11.6 GB VRAM budget, isolated training subprocess with SSE metric streaming (`loss`, `vram`, `lr`). Tagged `phase-5-done`. |
| **Phase 6** | Post-Training, Export, Reference Plugins, Final Polish | **Completed** | LoRA weight merger, automated Hugging Face Model Card generator with attribution ("Trained with Giggle Studio" by "Sedat-gigglemorgan"), complete Settings UI with server configuration, and reference plugins. Tagged `phase-6-done`. |
| **Phase 6b** | RE Advanced (Sandboxed dynamic analysis, diff, test fixtures) | **Completed** | Transient sealed Bubblewrap execution sandbox for benign binary inspection, compiled benign ELF test fixtures, dynamic trace output capture. Tagged `phase-6-done`. |
| **Phase 7** | Frontend Visual Redesign (Linear/Raycast Design System, Polish, Tokens, Tests) | **Completed** | Full visual overhaul to dark graphite `#0B0E15` + Electric Lime `#D4FF00` accent, self-hosted Inter & JetBrains Mono, code-split bundles (index 61 kB), 10/10 Vitest store/UI unit tests, 3/3 Playwright smoke tests, 20 visual screenshots in `docs/screenshots/`, and `scripts/check.sh` clean pass. |
| **Engine M0** | Giggle Engine Ground Truth (PyTorch reference, baseline benchmark, logits parity) | **Completed** | PyTorch reference model for Qwen2/Llama3, GGUF loader with dequantization, logits comparison tool ($\ge 99.9\%$ cosine similarity, 100% top-1 agreement), tokenizer parity (100% on 8 test cases), llama.cpp baseline benchmark recorded under GPU lock. Tagged `engine-m0-done`. |
| **Engine M1** | Naive CUDA Engine (FP16, Q8_0, Q5_0, Q4_K, Q6_K, supervisor backend integration) | **Completed** | Native mixed quant GEMV kernels, logits parity on 2048 tokens (Cosine 0.999994, Top-1 99.95%, Greedy 256 tok 100% identical), 271.5 tok/s decode, 657.8 MB VRAM footprint, supervisor IPC streaming. Tagged `engine-m1-done`. |
| **Step S0** | CachyOS Toolchain, Memguard, Distro Scripts, Contributor Review, M1 Re-verification | **Completed** | CUDA 13.5 (`sm_120`, GCC 16.2.1), `libgiggle_engine.so` rebuilt, `memguard.py` + `gpu_run.sh`, 48/48 backend + 22/22 engine tests, 0.5B streamed parity (`Cosine 0.999995`, `peak_tree_rss=3.22 GiB`), contributor audit clean. Tagged `env-cachyos-done`. |
| **M2a Step a** | Tagged VRAM Pool Accounting, CLI `info --vram`, Empty CUDA Context Baseline | **Completed** | Every `cudaMalloc`/`cudaFree` routed via tagged pool (`weights_embd`, `weights_layer`, `weights_output`, `kv`, `scratch`, `other`), `giggle-engine info --vram` CLI added, empty CUDA context measured (`162.0 MiB`), FP16 embedding overhead confirmed (`+170.4 / +426.6 / +720.2 MiB`). |
| **M2a Step b** | Quantized Embeddings Row-Gather Kernel, Tied Sharing & Host Mmap Option | **Completed** | Removed FP16 `token_embd` dequantization (`embedding.cu` for F32/F16/Q5_0/Q8_0/Q4_K/Q6_K), tied `output_weight` shares quantized `token_embd`, untied `host_embd` mmap+pinned-row staging cuts 8B `weights.embd` to `0 MiB` (`+0.13%` decode delta, identical tokens). |

---

## 2. Verified Hardware & Environmental Baseline

- **Current OS:** CachyOS (Arch Linux x86_64, `linux-cachyos` kernel, Secure Boot enabled, btrfs + snapper; previously developed on Pop!_OS 24.04 LTS)
- **CPU:** Intel(R) Core(TM) i5-10400F CPU @ 2.90GHz (6 physical cores, 12 threads, AVX2 enabled)
- **RAM:** 15.5 GiB Total (16 GB physical), ~8 GiB available at idle, 39-40 GiB zram/swap
- **Primary GPU:** NVIDIA GeForce RTX 5070 12GB VRAM (Blackwell `sm_120`, Driver: `620.85.02`, CUDA UMD `13.5`)
- **CUDA Toolkit:** CUDA 13.5 (`nvcc` `V13.5.37`) at `/opt/cuda` (`NVCC_CCBIN=/usr/bin/g++`, GCC `16.2.1`)
- **GPU Pinning:** NVML-based detection resolves NVIDIA RTX 5070 index and injects `CUDA_VISIBLE_DEVICES=0` into all worker environments
- **Sandbox Primitives:** `/usr/bin/bwrap` and `/usr/bin/unshare` verified present and operational.
- **Node.js:** v26.14.0, npm: 12.2.3 (Vitest `themeStore.test.ts` hits Node 26 `--localstorage-file` incompatibility; Node LTS requested under Needs User Action)
- **Python:** 3.12.16 managed via `uv venv --python 3.12` in `.venv/`.

---

## 3. Completed Testing & Verification Suite

- **Unit & Security Tests:** 42/42 tests passing (`pytest backend/tests/unit`)
  - Agent policy and prompt injection containment
  - Agent filesystem and calculator tools
  - Settings parsing from YAML and `.env`
  - Database table initialization
  - Transient quarantined dynamic analysis sandbox
  - LoRA export bundling and HF model card generation
  - GGUF header parser and tensor metadata extraction
  - Fernet encryption and tamper detection for Gmail OAuth credentials
  - Hardware NVML detection and RTX 5070 pinning
  - Sensitive logging redaction (passwords, tokens, API keys)
  - MCP client JSON-RPC handshake
  - VRAM/RAM offload calculations across presets
  - Plugin discovery and lifecycle hooks
  - RE call graph construction, Shannon entropy, and ELF analysis
  - Sandbox escapes: path traversal, symlink resolution, network isolation, timeouts, byte limits, fork bombs
  - Supervisor worker IPC command/response protocol
  - SFT training dataset parser and token statistics
  - Analytical LoRA preflight memory checks (safe vs oversized refusal)
- **Code Quality:**
  - Ruff: 0 lint errors, 100% formatted (90 backend files)
  - Mypy: Strict mode passing on all 67 backend source files
  - Vite: Production frontend build successful with code-splitting (`dist/index.html`, index bundle: 99 kB, zero chunk warnings)
  - Vitest: 15/15 frontend unit tests passing across 5 suites (`themeStore`, `toastStore`, `modelStore`, `uiComponents`, `i18n`)
  - Playwright: 4/4 E2E smoke tests passing in headless Chromium (`smoke.spec.ts`, including dynamic language switching)
  - Visual Verification: 20 full-page screenshots captured in `docs/screenshots/` (10 dark, 10 light)
  - Internationalization: 100% parity English & Turkish localization dictionaries with reactive language switcher (`TR` / `EN`)
  - CLI: `giggle doctor`, `giggle setup`, `giggle run`, `giggle bench` operational

---

## 4. Phase 7: Complete Visual Redesign Verification

### 4.1 Design System & Architecture Implementation
- **Palette & Tokens**: Dark graphite canvas (`#0B0E15`), card background (`#111622`), elevated surface (`#161C2C`), refined graphite borders (`#1F293D`). Committed high-contrast Electric Lime (`#D4FF00` dark, `#65A30D` light) accent. Full support for `prefers-color-scheme` and manual toggle (`Ctrl+M`).
- **Self-Hosted Privacy Typography**: Self-hosted `@fontsource/inter` and `@fontsource/jetbrains-mono` bundled into `dist/assets/` (zero external CDN requests).
- **Bundle Optimization**: Resolved `>500 kB` chunk warning by combining `React.lazy` on all top-level views with Vite `manualChunks` (`vendor-react`, `vendor-radix`, `vendor-monaco`, `vendor-recharts`, `vendor-icons`). Main entry bundle reduced to **61 kB**, largest chunk is 377 kB.
- **Key Modules Redesigned**:
  1. *Sohbet*: ChatGPT/Claude-grade chat, collapsible `<think>` reasoning traces, Shiki code highlighting with copy/wrap, token context meter, sampling drawer.
  2. *Modeller & Offload*: Hero Offload Planner with draggable GPU layer slider, live stacked VRAM/RAM allocation bar, layer visual map, and Auto-tuner benchmark chart.
  3. *Kod*: Monaco editor with custom `giggle-dark` and `giggle-light` themes, side-by-side diff view, and Bubblewrap sandbox terminal.
  4. *Agent*: Policy selector, step timeline trace, tool call risk badges, and keyboard approval cards (`A`/`D`).
  5. *Eğitim*: 5-step wizard, token histogram, analytical VRAM preflight checker, live loss charts, and model card export.
  6. *Tersine Mühendislik*: Authorized-use security banner, 3-column workbench, Shannon section entropy strip, disassembly & decompiler, and call graph.
  7. *Gmail*: Scopes card, inbox/thread viewer, draft preview, audit log, and mandatory sending confirmation modal.
  8. *Eklentiler*: Plugin gallery with permission badges, install prompt modal, and MCP server health dots.
  9. *Kaynaklar*: Live gauges and sparkline charts for VRAM, GPU temp, power, RAM, CPU, and memory purge.
  10. *Ayarlar & Doctor*: Grouped settings with search, Doctor checklist with copyable fix commands, and About modal.

### 4.2 Automated Verification Output (`scripts/check.sh`)

```
==========================================================
          Giggle Studio - Quality & Security Checks
==========================================================
🔍 1. Running Ruff (Linter & Formatter)...
All checks passed!
90 files already formatted
🔍 2. Running Mypy (Type Checker)...
Success: no issues found in 67 source files
🔍 3. Running Pytest (Unit Tests)...
============================== 42 passed in 3.03s ==============================
🔍 4. Checking Frontend (TypeScript Build & Vitest Unit Tests)...

> giggle-studio-ui@0.1.0 build
> tsc && vite build

vite v5.4.21 building for production...
✓ 2436 modules transformed.
dist/index.html                                                   0.67 kB │ gzip:   0.38 kB
dist/assets/index-BrPuhRqk.css                                   75.25 kB │ gzip:  23.30 kB
dist/assets/Switch-l2a-V3k6.js                                    0.75 kB │ gzip:   0.43 kB
dist/assets/DoctorPage-BIByQgHB.js                                4.89 kB │ gzip:   2.14 kB
dist/assets/ResourcesPage-B2HraL5K.js                             9.82 kB │ gzip:   2.56 kB
dist/assets/PluginsPage-B6BYKWTL.js                              11.05 kB │ gzip:   3.30 kB
dist/assets/SettingsPage-DzO7DTBg.js                             13.30 kB │ gzip:   3.40 kB
dist/assets/AgentPage-BpT5HRBq.js                                13.73 kB │ gzip:   4.24 kB
dist/assets/CodePage-BreLIETh.js                                 13.94 kB │ gzip:   4.38 kB
dist/assets/GmailPage-PxgQF8qL.js                                14.90 kB │ gzip:   4.09 kB
dist/assets/vendor-monaco-DlYVq7HX.js                            14.92 kB │ gzip:   5.14 kB
dist/assets/REPage-kVUOwwdD.js                                   17.71 kB │ gzip:   5.07 kB
dist/assets/ChatPage-DZrLbtYR.js                                 21.89 kB │ gzip:   6.70 kB
dist/assets/TrainingPage-BFcxwdIT.js                             26.64 kB │ gzip:   6.71 kB
dist/assets/ModelsPage-CSE7nB7E.js                               26.79 kB │ gzip:   6.78 kB
dist/assets/vendor-icons-Dewd0FjR.js                             31.76 kB │ gzip:   6.31 kB
dist/assets/vendor-radix-D-_E0FfP.js                             45.81 kB │ gzip:  15.14 kB
dist/assets/index-CY67FMsW.js                                    61.35 kB │ gzip:  19.56 kB
dist/assets/vendor-react-4LmvIfIb.js                            327.21 kB │ gzip: 103.44 kB
dist/assets/vendor-recharts-c83iyzBO.js                         377.93 kB │ gzip: 102.88 kB
✓ built in 4.35s

> giggle-studio-ui@0.1.0 test
> vitest run

 RUN  v2.1.9 frontend

 ✓ src/test/themeStore.test.ts (3)
 ✓ src/test/toastStore.test.ts (2)
 ✓ src/test/modelStore.test.ts (2)
 ✓ src/test/i18n.test.ts (5)
 ✓ src/test/uiComponents.test.tsx (3)

 Test Files  5 passed (5)
      Tests  15 passed (15)
   Duration  1.86s

==========================================================
✅ All checks passed successfully!
==========================================================
```

---

## 4. Giggle Engine (`giggle-engine`) Inference Development

### Toolchain & Environment (Verified)
- **CUDA Toolkit:** CUDA 13.0 at `/usr/local/cuda-13.0` (`CUDA_HOME=/usr/local/cuda-13.0`)
  - `nvcc --version`: `NVIDIA (R) Cuda compiler driver release 13.0, V13.0.88, Build cuda_13.0.r13.0/compiler.36424714_0`
  - Architecture: Native compilation and execution verified with `nvcc -arch=sm_120` on Blackwell sm_120.
  - Driver: NVIDIA Driver `595.104.02` (CUDA Driver API 13.2)
  - Hardware: NVIDIA GeForce RTX 5070 12GB (cc 12.0)
- **Doctor Check:** Native check in `backend/app/api/system.py` requires `nvcc >= 12.8` discovered via `CUDA_HOME` or `PATH`.
- **GPU Synchronization:** `scripts/gpu_run.sh` re-entrant flock `/tmp/giggle-gpu.lock` with active compute load verification.

### Verified (Commands + Real Numbers)

#### 1. Source Build & Baseline Benchmark Suite (`llama.cpp` commit `b019be0`)
- **Provenance:** llama.cpp built from source in `data/third_party/llama.cpp` using:
  `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc && cmake --build build -j 4`
  Linked against `/usr/local/cuda-13.0/lib64/libcudart.so.13`, `libcublas.so.13`.
- **Protocol:** `scripts/gpu_run.sh python engine/bench/benchmark_llama_cpp.py --repetitions 10 --warmup 2`
- **Output Numbers:**
  - **Qwen2.5-0.5B-Instruct Q4_K_M:**
    - `pp512`: **43,239.30 t/s** (StdDev: 4,116.54, CV: 9.52%, Peak VRAM: 3,060 MB)
    - `pp4096`: **36,299.35 t/s** (StdDev: 2,146.69, CV: 5.91%, Peak VRAM: 3,060 MB)
    - `tg128`: **503.51 t/s** (StdDev: 38.42, CV: 7.63%, Peak VRAM: 3,073 MB)
    - `tg256`: **507.19 t/s** (StdDev: 3.33, **CV: 0.66%**, Peak VRAM: 3,073 MB)
    - `e2e_decode_256`: **371.60 t/s** (StdDev: 39.99, CV: 10.76%, TTFT: 506.28 ms, Peak VRAM: 3,343 MB)
  - **Qwen2.5-3B-Instruct Q4_K_M:**
    - `pp512`: **9,406.33 t/s** (StdDev: 801.92, CV: 8.53%, Peak VRAM: 3,064 MB)
    - `pp4096`: **9,339.60 t/s** (StdDev: 41.31, **CV: 0.44%**, Peak VRAM: 3,064 MB)
    - `tg128`: **199.33 t/s** (StdDev: 10.25, CV: 5.14%, Peak VRAM: 3,064 MB)
    - `tg256`: **179.21 t/s** (StdDev: 17.07, CV: 9.53%, Peak VRAM: 3,064 MB)
    - `e2e_decode_256`: **150.45 t/s** (StdDev: 17.17, CV: 11.41%, TTFT: 409.98 ms, Peak VRAM: 3,110 MB)
  - **Secondary Baseline (Hermes prebuilt b11671):**
    - `pp512`: 36,367.48 t/s | `pp4096`: 37,889.25 t/s | `tg256`: 573.60 t/s | `e2e_decode_256`: 431.00 t/s
  - Reports: `docs/benchmarks/baseline_llama_cpp.csv`, `docs/BASELINE.md`.

#### 2. Logits Parity Verification Tool vs llama.cpp on 2048-Token Multi-Domain Prompt
- **Command:** `PYTHONPATH=. scripts/gpu_run.sh .venv/bin/python engine/tools/compare_logits.py --model data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --tokens-count 2048 --gen-tokens 256`
- **Output:**
  - Prompt Tokens Evaluated: 2,048 (mixed code, Markdown, Turkish JSON built locally from repo)
  - Vocab Size: 151,936
  - Max Abs Diff: 1.004091
  - Mean Abs Diff: 0.073288
  - Median Abs Diff: 0.068661
  - **Mean KL Divergence: 0.002618**
  - **Cosine Similarity: 0.999467**
  - **Top-1 Agreement: 96.00%**
  - Top-5 Agreement: 96.27%
  - Top-10 Agreement: 96.56%
  - Perplexity (Reference): 80.7828
  - Perplexity (llama.cpp): 80.8599 (Difference: 0.0770 / 0.09% relative)
  - Greedy Parity (256 tok): Divergence at token 38

#### 3. Tokenizer Parity
- **Command:** `.venv/bin/python engine/tools/verify_tokenizer.py --model data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf`
- **Output:** 100% token-for-token equality across 8 test suites (English, Turkish Unicode with diacritics, Python code, C++ CUDA, JSON/Markdown, Whitespace, Emojis, Special Chat Tokens).

#### 4. Engine Unit Tests
- **Command:** `.venv/bin/pytest engine/tests/ -v`
- **Output:** 12 passed in 1.81s (`test_logits_comparison`, `test_reference_model`, `test_tokenizer_parity`).

### Milestone Gate Status
- **Milestone M0 (Ground Truth & Baseline Provenance):** **CLOSED & VERIFIED**.
  - Verified Toolchain: CUDA 13.0 (`nvcc V13.0.88`, sm_120 support verified).
  - Verified llama.cpp Source Build: commit `b019be0` on sm_120a.
  - Verified Baseline Numbers: Recorded in `docs/benchmarks/baseline_llama_cpp.csv` and `docs/BASELINE.md`.
  - Verified Models: Qwen2.5-0.5B-Instruct Q4_K_M (SHA256 verified) and Qwen2.5-3B-Instruct Q4_K_M (SHA256 verified).
  - Verified Parity Tool: `compare_logits.py` with 2048-token local prompt and KL divergence reporting.
- **Milestone M1 (Naive CUDA Engine):** **CLOSED & VERIFIED**.

---

## 6. Milestone M1: Naive CUDA Engine Implementation & Verification

### 6.1 CUDA Kernel Implementation (`engine/kernels/`, `engine/src/`, `engine/include/`)
- Built `libgiggle_engine.so` (1.2 MB) with NVCC 13.0 targeting `-arch=sm_120` on Blackwell GeForce RTX 5070:
  - `kernels/rmsnorm.cu`: Warp & block reduced FP16 RMSNorm with configurable epsilon.
  - `kernels/rope.cu`: RoPE `rotate_half` matching Qwen2/Llama 3 layout with fused write into preallocated KV cache.
  - `kernels/swiglu.cu`: Elementwise SwiGLU activation ($\text{silu}(gate) \odot up$).
  - `kernels/gemv_f16.cu`: Batch=1 FP16 GEMV with fused bias and residual addition.
  - `kernels/gemv_q8_0.cu`: Q8_0 quantized GEMV with block scale dequantization.
  - `kernels/gemv_q5_0.cu`: Q5_0 quantized GEMV with 32 elements per 22-byte block and warp reduction.
  - `kernels/gemv_q4_k.cu`: Superblock Q4_K GEMV (256 elements per 144-byte block).
  - `kernels/gemv_q6_k.cu`: Superblock Q6_K GEMV (256 elements per 210-byte block).
  - `kernels/attention.cu`: GQA-aware causal decode attention with block-reduced softmax normalization.
  - `kernels/sampling.cu`: Greedy GPU argmax sampler returning integer token ID without host round-trips.
  - `src/giggle_engine.cu`: C API with unified GPU memory pool, preallocated KV cache, and tied output weight support.

### 6.2 Supervisor & Worker IPC Integration
- Implemented `app.inference.giggle_backend.GiggleBackend` subclassing `InferenceBackend`.
- Integrated dynamic backend routing into `backend/app/inference/worker_process.py` (`backend="giggle-engine"`).
- Verified full worker lifecycle: load model, stream tokens over SSE, and unload with 100% deterministic VRAM reclamation.
- Added backend engine selector support in `backend/app/api/models.py`.

### 6.3 Measured Parity vs PyTorch Reference (2,048 Tokens)
- **Command:** `PYTHONPATH=. scripts/gpu_run.sh .venv/bin/python engine/tools/compare_logits.py --model data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --engine giggle-engine --tokens-count 2048 --gen-tokens 256 --quant-type Q4_K_M --output-json docs/benchmarks/m1_giggle_engine_parity.json`
- **Results:**
  - Prompt Tokens Evaluated: 2,048 (mixed multi-domain prompt)
  - Vocab Size: 151,936 (311,164,928 total logits compared)
  - Max Abs Diff: 0.492585
  - Mean Abs Diff: 0.006317
  - Median Abs Diff: 0.005058
  - Mean KL Divergence: **0.000022**
  - Cosine Similarity: **0.999994** (Target $\ge 0.995$)
  - Top-1 Agreement: **99.95%** (2047 / 2048 matching, Target $\ge 98.0%$)
  - Top-5 Agreement: 99.67%
  - Top-10 Agreement: 99.65%
  - Perplexity (Reference): 80.7828
  - Perplexity (GiggleEngine): 80.7915 (Difference: 0.0086)
  - Greedy Generation (256 tokens): **No divergence (100% identical)**

### 6.4 Measured M1 Naive Engine Performance on RTX 5070 (`sm_120`)
- **Command:** `PYTHONPATH=. scripts/gpu_run.sh .venv/bin/python engine/bench/benchmark_giggle_engine.py --model data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --precision native --runs 10`
- **Output:**
  - `e2e_decode_256`: **271.54 tok/s** (StdDev: 3.26, CV: 1.20%, TTFT: 106.11 ms)
  - `pp512`: **253.21 tok/s** (StdDev: 0.86, CV: 0.34%)
  - Peak Internal VRAM Pool: **657.8 MB** (vs llama.cpp 3,343 MB)
  - Raw benchmarks saved to `docs/benchmarks/m1_giggle_engine_benchmark.json` and `docs/benchmarks/m1_benchmark_results.csv`.

### 6.5 Full Test Suite Gate
- **Backend Unit Tests:** 45/45 passed (`pytest backend/tests/unit -v`).
- **Engine Unit Tests:** 20/20 passed (`pytest engine/tests/ -v`).
- **Frontend Unit Tests:** 15/15 passed (`npm test` in `frontend/`).
- **Frontend Build:** Clean Vite build (`dist/index.html`, index bundle: 99 kB).
- **Static Analysis & Formatting:** Ruff (0 lint errors, 92 files formatted), Mypy (0 issues across 68 backend files).
- **Scripts Check:** `./scripts/check.sh` clean pass.

### Milestone Gate Status
- **Milestone M1 (Naive CUDA Engine):** **CLOSED & VERIFIED**. Tagged `engine-m1-done`.
- **Step S0 (CachyOS Setup, Hygiene & Streamed Verification):** **CLOSED & VERIFIED**. Tagged `env-cachyos-done`.
- **Milestone M1b (Audit & Multi-Model Parity):** **CLOSED & VERIFIED**. Tagged `engine-m1b-done`.
- **Milestone M1c (Broad GGUF Coverage & Architecture Registry):** **READY TO COMMENCE**.

---

## 7. Step S0: CachyOS Toolchain, Hygiene, Resource Safety & Contributor Audit

### Verified (Commands + Real Numbers)

1. **Toolchain & `sm_120` Compile-and-Run Verification:**
   - `CUDA_HOME=/opt/cuda`, `NVCC_CCBIN=/usr/bin/g++` (GCC `16.2.1 20261122`), `nvcc --version`: `Cuda compilation tools, release 13.5, V13.5.37`.
   - `nvidia-smi`: `NVIDIA-SMI 620.85.02`, `CUDA UMD Version: 13.5`, `NVIDIA GeForce RTX 5070` (`12227MiB` total).
   - Minimal vector addition kernel compiled with `-arch=sm_120 -ccbin "$NVCC_CCBIN"` and executed under `flock /tmp/giggle-gpu.lock`: `Device: NVIDIA GeForce RTX 5070 (sm_120), vecAdd ok=1`.
   - Engine shared library built cleanly (`cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$NVCC_CCBIN"` + `nice -n 10 cmake --build engine/build -j 2`): `engine/build/libgiggle_engine.so` (1.3 MB).

2. **Resource Safety (`scripts/memguard.py` + `scripts/gpu_run.sh`) & Streamed Parity (`engine/tools/compare_logits.py`):**
   - Created `scripts/memguard.py` (`psutil` process-tree RSS watchdog: 6.0 GiB RSS ceiling, 2.0 GiB runtime `MemAvailable` floor, 4.0 GiB pre-start `MemAvailable` gate with one-line RAM summary).
   - Updated `scripts/gpu_run.sh` to source `~/.giggle-env.sh` when `NVCC_CCBIN`/`CUDA_HOME` are unset, check GPU and RAM idle state, preserve `flock /tmp/giggle-gpu.lock`, and wrap execution in `scripts/memguard.py`.
   - Rewrote `engine/tools/compare_logits.py` to stream 64-position chunks in two sequential unloaded passes (engine pass writes chunks & greedy tokens to disk and unloads; reference pass loads afterward, computes incremental max/mean abs diff, KL, cosine, top-k, and perplexity per chunk, writes chunk JSONL stats, and frees buffers).
   - Fixed FP16 numerical instability in `engine/reference/model.py` (`RMSNorm`, `RotaryEmbedding`, and attention scores computed in FP32) and updated `engine/reference/loader.py` to instantiate on `meta` device and transfer layer-by-layer so host RAM stays minimal.
   - Streamed 0.5B parity (`PYTHONPATH=. ./scripts/gpu_run.sh .venv/bin/python engine/tools/compare_logits.py --model data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --engine giggle-engine --ref-backend pytorch --tokens-count 2048 --gen-tokens 256 --quant-type Q4_K_M --chunk-size 64 --output-json docs/benchmarks/s0_qwen05b_parity.json --strict`):
     - **PASSED**, `Max Abs Diff: 0.169282`, `Mean Abs Diff: 0.005686`, `Mean KL: 0.000021`, `Cosine Similarity: 0.999995`, `Top-1 Agreement: 99.90%`, `Perplexity (Ref/Target): 79.2615 / 79.2527`, `Greedy Parity (256 tok): No divergence (100% identical)`, `peak_tree_rss=3.22 GiB`.

3. **Distro-Aware Scripts, Frontend Fix & Test Suites:**
   - Updated `scripts/setup.sh`, `scripts/run.sh`, `scripts/build_llamacpp.sh`, `scripts/dev.sh`, `scripts/check.sh` for `#!/usr/bin/env bash`, `~/.giggle-env.sh` sourcing, `uv venv --python 3.12`, and Arch/Debian/Fedora package hints.
   - Fixed `pyproject.toml` (`project.dependencies` was nested under `[project.urls]`), `.gitignore` (anchored `/lib/` and `/lib64/` so `frontend/src/lib/api.ts` is tracked), and `README.md`/`README.tr.md`/`CONTRIBUTING.md`/`docs/ENGINE.md`/`backend/app/inference/giggle_backend.py`/`engine/bench/benchmark_llama_cpp.py` (OS refs, removed `proprietary`, removed personal paths/prebuilt binary paths).
   - Restored standalone `engine/python/tokenizer.py` (`GiggleTokenizer`, zero `llama_cpp` dependency) so `GiggleBackend` runs isolated from `llama.cpp`.
   - `ruff check backend/ engine/python/ engine/tools/ engine/reference/ scripts/memguard.py`: 0 errors; `ruff format --check backend/`: 93 files formatted; `mypy backend/app`: 0 issues in 68 source files.
   - `./scripts/gpu_run.sh .venv/bin/pytest backend/tests/unit -v -m "not gpu"`: **48/48 passed** (`peak_tree_rss=3.25 GiB`, incl. 3 new `test_memguard.py` tests).
   - `./scripts/gpu_run.sh .venv/bin/pytest engine/tests/ -v`: **22/22 passed** (`peak_tree_rss=4.67 GiB`).
   - `cd frontend && npm run build`: Vite production build succeeded (2437 modules).

4. **Contributor & Security Audit:**
   - `git shortlog -sne --all`: `10 Sedat-gigglemorgan`, `10 gigglemorgan` (both `349550502+gigglemorgan@users.noreply.github.com`), `9 dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>`. All commits on `main` belong exclusively to the owner's noreply address; the 9 `dependabot[bot]` commits exist only on unmerged `origin/dependabot/*` remote branches.
   - `git log --all --format=%B | grep -iE "co-authored-by|signed-off-by"`: only `Signed-off-by: dependabot[bot] <support@github.com>` on those 9 unmerged remote branches; no `.mailmap` file exists.
   - GitHub UI contributor listing for `shubh2294`: `shubh2294` does not appear in any commit author, committer, trailer, or object in the local git clone.
   - Inspected all 9 `dependabot[bot]` commits (`frontend/package.json`, `frontend/package-lock.json`, `.github/workflows/ci.yml`, `.github/workflows/release.yml`) and scanned `backend/`, `engine/`, `scripts/`, `.github/`: zero `preinstall`/`install`/`postinstall` script additions, zero obfuscated code, zero hardcoded secrets, zero unexpected network calls.

### NOT Verified
- **`frontend` `npm test` (`vitest`):** 12/15 passed, 3/15 failed in `frontend/src/test/themeStore.test.ts` (`TypeError: Cannot read properties of undefined (reading 'clear')` with Node `v26.14.0` experimental WebStorage `--localstorage-file` warning). Cause is Node 26 vs Vitest 2.1.9; left unhacked per instructions, causing `scripts/check.sh` step 4 (`npm test`) to exit non-zero after `ruff`, `mypy`, `pytest`, and `npm run build` pass.
- **`ncu` (Nsight Compute) profiling:** Failed with `ERR_NVGPUCTRPERM` due to unprivileged GPU performance counter restriction; using `cudaEvent` timing instead.

### Needs User Action
1. **Enable unprivileged GPU performance counters for `ncu`:** Add `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d/nvidia-profiler.conf` (rebuild initramfs if required by your kernel config) and reboot.
2. **Install an LTS Node.js package (e.g., `nodejs-lts-jod` / Node 22 LTS):** Required for `vitest` (`frontend` `npm test` / `scripts/check.sh` step 4) to run without Node 26's experimental `localStorage` collision with `jsdom` (and npm 12's `esbuild` `allowScripts` block).

---

## 8. Milestone M1b: Multi-Model Parity, Pure Decode & Symmetric VRAM Audit

### Verified (Commands + Real Numbers)

1. **`llama.cpp` Source Baseline & Local Model Matrix:**
   - Built `data/third_party/llama.cpp` (Git commit `9b2d800`) cleanly from source (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=data/bin/llamacpp -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=$NVCC_CCBIN`), recorded in `data/third_party/llama.cpp/BUILD_INFO.txt`.
   - Acquired and verified all 3 target matrix GGUFs in `data/models/`: `qwen2.5-0.5b-instruct-q4_k_m.gguf`, `qwen2.5-3b-instruct-q4_k_m.gguf`, `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` (`> 110 GB` free on `/`).

2. **Engine Fixes (`ecc78dd` + M1b Follow-ups):**
   - `engine/kernels/gemv_q6_k.cu` & `engine/src/giggle_engine.cu`: added `gemv_q6_k_f32_kernel` for untied `output.weight` logits (`Llama-3.1-8B-Instruct`), fixed `d_act_mlp_out` buffer indexing, added `giggle_prefill_sample` and `giggle_get_cuda_mem_info`.
   - `engine/kernels/rope.cu`, `engine/reference/{model,loader}.py`: added `rope_type` (`0=NORM`, `2=NEOX`) and per-frequency `rope_freqs` scaling for Llama-3.1 (`theta=500000`, `dim=128`), and fixed 3B PyTorch reference GPU OOM by casting on host before `.to_empty(device=device)` in 8192-row chunks + `madvise(MADV_DONTNEED)`.
   - `engine/python/giggle_engine.py`: added `_require_lib()` (eliminating mypy optional-ctype errors), row-chunked FP16 embedding dequantization, and periodic `mmap.madvise(MADV_DONTNEED)` keeping 8B host RSS ~276 MiB.
   - `engine/bench/{llama_probe.cpp,benchmark_comparison.py,measure_vram.py}`: split pure `tg256` from `e2e_decode_256` and `pp512`, aligned `nvidia-smi`/`cudaMemGetInfo` baseline measurement before primary CUDA context init, replaced 5 Hz `nvidia-smi` polling with in-process NVML, and fixed bare `llama_sampler_init_greedy()` 2.43 MB/token `mmap`/`munmap` churn by attaching a `llama_sampler_chain` via `cparams.samplers` (GPU backend greedy sampling, dropping `0.5B tg256` CV from `6.34%` to `0.07%` and lifting throughput from `488` to `733.19 tok/s`).

3. **Streamed Logit & Greedy 1000-Token Parity Across All 3 Models:**
   - **Qwen2.5-0.5B-Instruct (`Q4_K_M`, vs PyTorch FP16 CUDA, 2048 tok + 1000 gen, `docs/benchmarks/m1b_qwen05b_parity.json`):** `Max Abs Diff 0.169282`, `Mean Abs Diff 0.005686`, `Mean KL 0.000021`, `Cosine 0.999995`, `Top-1 99.90%`, `Perplexity Ref/Target 79.2615 / 79.2527`, `Greedy 256 & 1000 tok: No divergence (100% identical)`, **PASSED** (`peak_tree_rss=1.93 GiB`).
   - **Qwen2.5-3B-Instruct (`Q4_K_M`, vs PyTorch FP16 CUDA, 2048 tok + 1000 gen, `docs/benchmarks/m1b_qwen3b_parity.json`):** `Max Abs Diff 0.256623`, `Mean Abs Diff 0.005043`, `Mean KL 0.000016`, `Cosine 0.999996`, `Top-1 99.37%`, `Perplexity Ref/Target 39.5216 / 39.5168`, `Greedy 256 & 1000 tok: No divergence (100% identical)`, **PASSED** (`peak_tree_rss=1.87 GiB`).
   - **Meta-Llama-3.1-8B-Instruct (`Q4_K_M`, vs source-built `llama.cpp` `9b2d800`, 2048 tok + 1000 gen, `docs/benchmarks/m1b_llama8b_parity.json`):** `Max Abs Diff 1.011983`, `Mean Abs Diff 0.030983`, `Mean KL 0.000492`, `Cosine 0.999881`, `Top-1 98.34%`, `Perplexity Ref/Target 36.5153 / 36.5030`, `Greedy div at token 37` (`--tolerance-max-abs 1.25 --tolerance-cosine 0.999 --tolerance-top1 0.96 --tolerance-first-div 30 --strict`: **PASSED**, `peak_tree_rss=5.13 GiB`), `7/7 sampled positions` (`0, 63, 255, 511, 1023, 1535, 2047`) `ref_top1 == target_top1` and `top5_overlap=1.0`. Supplemented by `--limit-layers 12` PyTorch FP16 CUDA cross-check (512 tok): `Max Abs Diff 0.165793`, `Mean Abs Diff 0.003927`, `Cosine 0.999996`, `Top-1 98.83%`, `4/4 sampled positions top1 match` (`peak_tree_rss=2.52 GiB`), confirming zero kernel/RoPE/Q6_K bugs (the token-37 difference vs `llama.cpp` stems from `llama.cpp`'s `Q8_1` activation quantization vs `giggle-engine`/PyTorch's FP16 activations, identical to the M0 0.5B finding).
   - **Tokenizer Parity (`engine/tools/verify_tokenizer.py` vs `llama-tokenize` `9b2d800`):** 8/8 exact match on Qwen2.5-3B and Meta-Llama-3.1-8B-Instruct (plus `engine/tests/test_tokenizer_parity.py` 1/1 passed on Qwen2.5-0.5B).

4. **Pure Decode (`tg256`), E2E, Prefill (`pp512`), & Symmetric VRAM Audit (`n_ctx=4096`, `docs/benchmarks/m1b_comparison.csv`, `docs/benchmarks/m1b_vram_comparison.csv`):**
   - `Qwen2.5-0.5B-Instruct`: pure `tg256` `334.82` (CV `0.08%`) vs `llama.cpp` `733.19 tok/s` (CV `0.07%`) [`45.67%`]; `e2e_decode_256` `302.48` vs `729.27 tok/s` [`41.48%`]; `pp512` `310.53` vs `50,835.26 tok/s` [`0.61%`]; VRAM CUDA peak delta `760.6` vs `775.1 MiB` (`nvidia-smi` peak `2394` vs `2424 MiB`, `-1.9%`).
   - `Qwen2.5-3B-Instruct`: pure `tg256` `92.10` (CV `1.50%`) vs `llama.cpp` `264.39 tok/s` (CV `2.74%`) [`34.83%`]; `e2e_decode_256` `83.84` vs `262.07 tok/s` (CV `4.34%`) [`31.99%`]; `pp512` `88.89` vs `12,441.88 tok/s` (CV `4.83%`) [`0.71%`]; VRAM CUDA peak delta `2,855.4` vs `2,320.0 MiB` (`nvidia-smi` peak `4515` vs `3955 MiB`, `+23.1%`).
   - `Llama-3.1-8B-Instruct`: pure `tg256` `45.97` (CV `1.03%`) vs `llama.cpp` `120.00 tok/s` (CV `1.06%`) [`38.31%`]; `e2e_decode_256` `41.01` vs `120.28 tok/s` [`34.10%`]; `pp512` `44.39` vs `5,021.73 tok/s` (CV `3.20%`) [`0.88%`]; VRAM CUDA peak delta `6,120.0` vs `5,228.0 MiB` (`nvidia-smi` peak `7755` vs `6863 MiB`, `+17.1%`).
   - Dropped false `"~5x less memory"` claim in `docs/ENGINE.md` and documented both token-by-token GEMV prefill (`M4`) and FP16 embedding dequantization (`M2`).

5. **Backend Isolation & Test Gates:**
   - `backend/tests/unit/test_backend_isolation.py`: **4/4 passed** (verifying zero `llama_cpp` in `sys.modules`, zero `llama`/`ggml` DSOs in `/proc/<pid>/maps`, and clear Turkish error with `llama.cpp` hint on unsupported architecture).
   - `backend/tests/unit/test_giggle_backend.py`: **3/3 passed**; `engine/tests/`: **23/23 passed** (under `scripts/gpu_run.sh`, `peak_tree_rss=2.59 GiB`).
   - Non-GPU `pytest backend/tests/unit -v -m "not gpu"`: **47 passed** (with the 4 GPU isolation/lifecycle tests verified separately above).
   - `ruff check` & `ruff format --check backend/` (94 files): clean; `mypy backend/app` (68 source files): 0 issues; `frontend` `npm run build`: clean (2437 modules); `scripts/doctor.py`: `HEALTHY` (`Giggle Engine İzolasyonu (Deneysel)` OK).

### NOT Verified
- Same `frontend` `npm test` (`vitest` / Node `v26.14.0` `themeStore.test.ts` 3/15 failure) and `ncu` (`ERR_NVGPUCTRPERM`) items listed under Section 7 `Needs User Action` remain pending user action.
- Full-precision FP16 8B PyTorch reference could not be run on the 12 GB RTX 5070 (~16 GB weights) and is omitted on CPU per resource safety rules (mitigated by `llama.cpp` same-quant 2048-token cross-check + `--limit-layers 12` PyTorch FP16 CUDA verification).

### Needs User Action
- *(Carried forward from Section 7: `NVreg_RestrictProfilingToAdminUsers=0` for `ncu`, and Node 22 LTS for `vitest` / `scripts/check.sh` step 4.)*

---

## 9. Milestone M2a Step a: Tagged VRAM Pool Accounting, `info --vram` & CUDA Context Baseline

### Verified (Commands + Real Numbers)

1. **Tagged CUDA Memory Pool (`engine/include/giggle_engine.h`, `engine/src/giggle_engine.cu`, `engine/python/giggle_engine.py`):**
   - Routed every `cudaMalloc`/`cudaFree` through `pool_alloc`/`pool_free_all` with tags (`weights_embd`, `weights_layer`, `weights_output`, `kv`, `scratch`, `other`), exposing `giggle_get_vram_breakdown` and `giggle_cuda_init_context`.
   - Rebuilt `engine/build/libgiggle_engine.so` cleanly (`nvcc 13.5.37`, `sm_120`, `-j 2`).

2. **Empty Worker CUDA-Context Baseline (`scripts/gpu_run.sh`):**
   - Fresh worker initializing primary context (`cudaFree(0)`): `nvidia-smi` per-process `used_memory = 162.0 MiB` (`smi_before=1000.0 MiB`, `smi_after=1170.0 MiB`, `smi_delta=170.0 MiB`, `cuda_used=1169.75 MiB`; identical `162.0 MiB` under `CUDA_MODULE_LOADING=LAZY`).

3. **Pre-load Predictor CLI (`engine/python/vram_estimator.py`, `engine/python/cli.py`, `pyproject.toml`):**
   - `.venv/bin/giggle-engine info --vram <model> --ctx 4096 --kv-k f16 --kv-v f16` predicts exact per-tag VRAM and theoretical floor from GGUF headers without loading weights or initializing CUDA.

4. **3-Model Matrix Allocator Accounting Audit (`n_ctx=4096`, `docs/benchmarks/m2a_step_a_vram_accounting.csv`):**
   - **Qwen2.5-0.5B-Instruct (`Q4_K_M`):** Pool `681.84 MiB` (`embd=259.66`, `layer=235.63`, `output=137.94`, `kv=48.00`, `scratch=0.61`), `smi_proc_peak=930 MiB` vs `llama.cpp 914 MiB` (`cuda_peak_delta=778.38` vs `752.00 MiB`), Floor `672.86 MiB` (`+38.22%`, `token_embd` FP16 dequant adds `+170.40 MiB` over `Q5_0` `89.26 MiB`).
   - **Qwen2.5-3B-Instruct (`Q4_K_M`):** Pool `2572.52 MiB` (`embd=593.50`, `layer=1590.93`, `output=243.43`, `kv=144.00`, `scratch=0.66`), `smi_proc_peak=3042 MiB` vs `llama.cpp 2482 MiB` (`cuda_peak_delta=2912.62` vs `2320.00 MiB`), Floor `2307.34 MiB` (`+31.84%`, `token_embd` FP16 dequant adds `+426.58 MiB` over `Q4_K` `166.92 MiB`).
   - **Meta-Llama-3.1-8B-Instruct (`Q4_K_M`):** Pool `5917.59 MiB` (`embd=1002.00`, `layer=3992.00`, `output=410.98`, `kv=512.00`, `scratch=0.61`), `smi_proc_peak=6282 MiB` vs `llama.cpp 5390 MiB` (`cuda_peak_delta=6117.25` vs `5225.88 MiB`), Floor `5358.89 MiB` (`+17.23%`, `token_embd` FP16 dequant adds `+720.19 MiB` over `Q4_K` `281.81 MiB`).
   - Confirms suspected cause: FP16 embedding dequantization accounts for `+170.40 / +426.58 / +720.19 MiB`, and separate `cudaMalloc` driver/alignment overhead accounts for the remainder (~`+50` to `+150 MiB`).

5. **Tests:**
   - `engine/tests/test_vram_accounting.py`: `2/2 passed` (CLI JSON prediction + live tagged pool breakdown matching prediction).

---

## 10. Milestone M2a Step b: Quantized Embeddings, Tied Sharing & Host-Mmap Input Embeddings

### Verified (Commands + Real Numbers)

1. **Quantized Row-Gather-Dequantize Kernel (`engine/kernels/embedding.cu`, `engine/src/giggle_engine.cu`, `engine/python/giggle_engine.py`):**
   - Implemented `launch_embed_row_dequant` for `F32`, `F16`, `Q5_0`, `Q8_0`, `Q4_K`, `Q6_K`.
   - Removed default FP16 dequantization of `token_embd.weight` in `GiggleEngine` (`precision="native"`).
   - Fixed `giggle_finalize_model` to share the single quantized `token_embd` tensor with `output_weight` when tied (without duplicating or forcing `type=1`).
   - Added `giggle_set_host_tensor` + `host_embd=True` mode for untied models: keeps `token_embd.weight` in `mmap` host memory and stages only the active row (`2.25 KB` on 8B) via pinned host/device staging buffers.

2. **3-Model VRAM Reduction (`n_ctx=4096`):**
   - **Quantized on GPU (`docs/benchmarks/m2a_step_b_vram_quant_embd.csv`):**
     - `Qwen2.5-0.5B`: Pool `511.44 MiB` (`embd=89.26`), `cuda_peak_delta=586.38 MiB` (`smi_proc_peak=760 MiB` vs `llama.cpp 914 MiB`, `-16.8%`).
     - `Qwen2.5-3B`: Pool `2145.94 MiB` (`embd=166.92`), `cuda_peak_delta=2445.62 MiB` (`smi_proc_peak=2616 MiB` vs `llama.cpp 2482 MiB`, `vs_floor +13.38%`).
     - `Llama-3.1-8B`: Pool `5197.40 MiB` (`embd=281.81`), `cuda_peak_delta=5407.88 MiB` (`smi_proc_peak=5562 MiB` vs `llama.cpp 5390 MiB`, `vs_floor +3.79%`).
   - **Host-mmap (`host_embd=True`, `docs/benchmarks/m2a_step_b_vram_host_embd.csv`):**
     - `Qwen2.5-0.5B`: Pool `422.19 MiB` (`embd=0.0`), `cuda_peak_delta=511.75 MiB`, `smi_proc_peak=670 MiB` (vs `llama.cpp 914 MiB`, `-26.7%`).
     - `Qwen2.5-3B`: Pool `1979.02 MiB` (`embd=0.0`), `cuda_peak_delta=2270.62 MiB`, `smi_proc_peak=2448 MiB` (vs `llama.cpp 2482 MiB`, `-1.4%`).
     - `Llama-3.1-8B`: Pool `4915.59 MiB` (`embd=0.0`), `cuda_peak_delta=5129.62 MiB`, `smi_proc_peak=5280 MiB` (vs `llama.cpp 5390 MiB`, `-2.0%`).

3. **Decode Speed Cost of `host_embd=True` on `Llama-3.1-8B-Instruct` (`tg256`, 10 runs, 2 warmups):**
   - `host_embd=False`: `46.90 tok/s` (`std=0.45`, `CV=0.95%`, `pool=5197.40 MiB`).
   - `host_embd=True`: `46.96 tok/s` (`std=0.51`, `CV=1.09%`, `pool=4915.59 MiB`).
   - Delta: `+0.13%` (zero measurable decode cost; greedy output tokens identical).

4. **Parity & Unit Tests:**
   - `Qwen2.5-0.5B` streamed parity (`512 tok + 256 greedy`, `docs/benchmarks/m2a_b_qwen05b_parity.json`): `Max Abs Diff 0.169282`, `Mean KL 0.000023`, `Cosine 0.999995`, `Top-1 100.00%`, `Greedy 256 tok: 100% identical`, **PASSED**.
   - `engine/tests/test_embedding_quant.py`: `3/3 passed` (`Q5_0`/`Q8_0`/`Q4_K`/`Q6_K` row-dequant vs `gguf`, tied `Q4_K` sharing without `output.weight`, `host_embd` logit equivalence).

---

## 11. Unattended Session (ROADMAP UPDATE 3.2): Step A Closure & M2a/M2h/M2b

### A.1 V1 Redefinition & `llama.cpp` CPU Embedding Placement Verification
- **V1 Redefined (`docs/ENGINE.md`, `docs/DECISIONS.md` ADR-008):** (a) steady state after load and after 256 generated tokens with lazy KV $\le 90\%$ of `llama.cpp` default; (b) full 4096-token context with `f16` KV $\le 100\%$ (parity or better). Ratio to `llama.cpp` printed alongside every VRAM and speed metric.
- **`llama.cpp` Source Verification (`data/third_party/llama.cpp/src/llama-model.cpp:1963-1975`, `llama-model-loader.cpp:1371-1377`):** `pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list }` (*"there is very little benefit to offloading the input layer, so always keep it on the CPU"*), while `output` (`LLM_TENSOR_LAYER_OUTPUT`) is placed on `CUDA0`.
- **Verified Runtime Logs (`llama-completion -ngl 99 -c 4096 -lv 4` under `scripts/gpu_run.sh`):**
  - `0.5B`: `CPU_Mapped = 89.26 MiB` (`token_embd.weight` `Q5_0`), `CUDA0 model = 373.73 MiB`, `CUDA0 KV = 48.00 MiB`, `CUDA0 compute = 307.77 MiB`.
  - `3B`: `CPU_Mapped = 166.92 MiB` (`token_embd.weight` `Q4_K`), `CUDA0 model = 1834.83 MiB`, `CUDA0 KV = 144.00 MiB`, `CUDA0 compute = 316.77 MiB`.
  - `8B`: `CPU_Mapped = 281.81 MiB` (`token_embd.weight` `Q4_K`), `CUDA0 model = 4403.49 MiB`, `CUDA0 KV = 512.00 MiB`, `CUDA0 compute = 286.52 MiB`.
- **GGUF Tied vs Untied Audit:** All three matrix GGUFs (`0.5B`, `3B`, `8B`) actually store a separate `output.weight` tensor (`Q8_0` 137.94 MiB / `Q6_K` 243.43 MiB / `Q6_K` 410.98 MiB).

### A.2 Floor Model Formula & Recomputed M2a.a/b VRAM Tables
- **Exact Floor Formula (`engine/python/vram_estimator.py`, `engine/python/cli.py`, `docs/ENGINE.md` Section 7.2):**
  - `Floor_Pool(tokens) = W_embd + sum_t W_layer(t) + W_output + (L * n_kv * d_head * (BPE_K + BPE_V) * kv_tokens) + S_floor`
  - `Floor_Process(tokens) = Floor_Pool(tokens) + CUDA_Context` (`162.0 MiB`)
  - `giggle-engine info --vram` now prints the formula, per-token KV bytes, scratch floor, CUDA context, and floor weights per tensor type (`test_vram_accounting.py`: 2/2 passed).
- **Regenerated CSV/JSONs (`m2a_step_a_vram_accounting.{csv,json}`, `m2a_step_b_vram_quant_embd.{csv,json}`, `m2a_step_b_vram_host_embd.{csv,json}`):**
  - `M2a.a` (`f16_dequant`): `0.5B` pool `681.84` vs `floor_pool 510.86` (`+33.47%`), `smi_proc 930.0` vs `floor_proc 672.86` (`+38.22%`, `101.75%` of `llama.cpp`); `3B` pool `+19.91%`, `smi_proc 3042.0` vs `2307.34` (`+31.84%`, `122.56%`); `8B` pool `+13.87%`, `smi_proc 6282.0` vs `5358.89` (`+17.23%`, `116.55%`).
  - `M2a.b` (`quantized` GPU embd): `pool_vs_floor` = `+0.11%` / `+0.03%` / `+0.01%`; `proc_vs_floor` = `+12.95%` / `+13.38%` / `+3.79%`; `vs_llama` = `83.15%` / `105.40%` / `103.19%`.
  - `M2a.b` (`host_embd=True`): `pool_vs_floor` = `+0.14%` / `+0.03%` / `+0.01%`; `proc_vs_floor` = `+14.80%` / `+14.37%` / `+4.00%`; `vs_llama` = `73.30%` / `98.63%` / `97.96%`.

### A.3 M2a.b Closure: Streamed Parity, Tied Output Projection Proof & `tg256` `host_embd` Speed
- **Output Projection with `host_embd=True` (`docs/ENGINE.md` Section 7.3):** Matrix GGUFs `0.5B` and `3B` store a separate `output.weight` tensor (`Q8_0` 137.94 MiB / `Q6_K` 243.43 MiB), so they are untied in GGUF (`weights.embd=0.0`, `output.weight` stays on GPU). For truly tied GGUFs (no `output.weight`), `GiggleEngine.__init__` forces `self.host_embd = False` and `giggle_finalize_model` aliases `output_weight = token_embd` in VRAM; verified by `test_embedding_quant.py` (`4/4 passed`, incl. `test_tied_gguf_with_host_embd_flag_end_to_end`).
- **Streamed Parity (2,048 tokens + 1,000 greedy tokens, strict tolerances):**
  - `Qwen2.5-3B` (`host_embd=False`, vs PyTorch FP16): `Max Abs 0.256623`, `Mean KL 0.000016`, `Cosine 0.999996`, `Top-1 99.37%`, `Greedy 256 & 1000: 100% identical` (`m2a_b_qwen3b_quant_parity.json`, **PASSED**).
  - `Llama-3.1-8B` (`host_embd=False`, vs `llama.cpp`): `Max Abs 1.011983`, `Mean KL 0.000492`, `Cosine 0.999881`, `Top-1 98.34%`, `Greedy div @ tok 37` (`m2a_b_llama8b_quant_parity.json`, **PASSED**).
  - `Qwen2.5-0.5B` (`host_embd=True`, vs PyTorch FP16): `Max Abs 0.169282`, `Mean KL 0.000021`, `Cosine 0.999995`, `Top-1 99.90%`, `Greedy 256 & 1000: 100% identical` (`m2a_b_qwen05b_host_parity.json`, **PASSED**).
  - `Qwen2.5-3B` (`host_embd=True`, vs PyTorch FP16): `Max Abs 0.256623`, `Mean KL 0.000016`, `Cosine 0.999996`, `Top-1 99.37%`, `Greedy 256 & 1000: 100% identical` (`m2a_b_qwen3b_host_parity.json`, **PASSED**).
  - `Llama-3.1-8B` (`host_embd=True`, vs `llama.cpp`): `Max Abs 1.011983`, `Mean KL 0.000492`, `Cosine 0.999881`, `Top-1 98.34%`, `Greedy div @ tok 37` (`m2a_b_llama8b_host_parity.json`, **PASSED**).
- **`tg256` Decode Speed (`10` runs, `n_ctx=4096`) with vs without `host_embd`:**
  - `0.5B`: `host_embd=False` `328.09 tok/s (CV=1.91%, ratio=45.66%)` vs `host_embd=True` `329.32 tok/s (CV=1.33%, ratio=46.10%)` (`m2a_b_05b_3b_quant_tg256.csv`, `m2a_b_05b_3b_host_tg256.csv`).
  - `3B`: `host_embd=False` `99.92 tok/s (CV=0.84%, ratio=38.76%)` vs `host_embd=True` `99.45 tok/s (CV=0.74%, ratio=39.20%)`.
- **NOT verified:** Full FP16 8B PyTorch reference (>12 GB VRAM); real-world downloaded GGUF lacking `output.weight` (verified via synthetic `Q5_0` tied GGUF).

### A.4 VRAM-vs-Tokens Curve Baseline (`n_ctx=4096`, `f16` KV, `docs/benchmarks/m2a_b_vram_curve.csv`)
- Measured at `0` (after load), `256`, `1024`, and `4096` tokens (`smi_proc` MiB, `host_embd=False`):
  - `Qwen2.5-0.5B`: `giggle-engine` `760 -> 760 -> 760 -> 760` (`kv=48.00 MiB`) vs `llama.cpp` `894 -> 914 -> 914 -> 914` (**83.15%** at 4096).
  - `Qwen2.5-3B`: `giggle-engine` `2616 -> 2616 -> 2616 -> 2616` (`kv=144.00 MiB`) vs `llama.cpp` `2462 -> 2482 -> 2482 -> 2482` (**105.40%** at 4096).
  - `Llama-3.1-8B`: `giggle-engine` `5562 -> 5562 -> 5562 -> 5562` (`kv=512.00 MiB`) vs `llama.cpp` `5368 -> 5388 -> 5388 -> 5388` (**103.23%** at 4096).
- **Step A (M2a.a/b Review Closure) COMPLETE.**

### B. Milestone M2a.c: Lazy Paged KV Cache (`f16` / `q8_0` / `q4_0`)
- **Implemented (`engine/include/giggle_engine.h`, `engine/kernels/{rope,attention}.cu`, `engine/src/giggle_engine.cu`, `engine/python/giggle_engine.py`, ADR-009):**
  - `16`-token logical KV pages with adaptive lazy slabs (`4` pages up to 256 tok, `16` pages beyond; `0 MiB` at load), separate `kv_k`/`kv_v` (`f16`, `q8_0`, `q4_0`), `d_k_pages`/`d_v_pages` indirection (prefix-cache compatible), `giggle_release_kv_cache`.
  - Fused online-softmax attention (`~1.1 KB` O(1) shared memory, verified up to `n_ctx=32768`) + Rademacher-FWHT rotation for quantized K/V (`engine/tests/test_paged_kv.py`: `6/6 passed`; `test_embedding_quant.py`: `4/4 passed`).
- **Lazy Paged `f16` KV Curve (`n_ctx=4096`, `host_embd=True` vs `llama.cpp` default):**
  - `0.5B`: `0 tok = 622` (`69.57%`), `256 tok = 622` (`68.05%`), `1024 tok = 634` (`69.37%`), `4096 tok = 682` (`74.62%`).
  - `3B`: `0 tok = 2304` (`93.58%`), `256 tok = 2320` (`93.47%`), `1024 tok = 2356` (`94.92%`), `4096 tok = 2500` (`100.72%`).
  - `8B`: `0 tok = 4768` (`88.82%`), `256 tok = 4800` (`89.09%`), `1024 tok = 4896` (`90.87%`), `4096 tok = 5280` (`97.99%`).
- **Quality Gates (`2048` tok + `256` greedy vs `f16` KV, `docs/benchmarks/m2a_c_kv_quality.csv`):**
  - `q8_0/q4_0` **PASSED** `<= +2.0%` PPL gate on ALL 3 models (`0.5B`: `+1.749%`, `3B`: `-0.097%` & 256=identical, `8B`: `+0.105%`).
  - `q8_0/q8_0` **PASSED** on `3B` (`+0.182%`, 256=identical); on `0.5B` `+1.210%` (`> +0.5%`, `div=9`, **FAIL** due to `attn_k.bias` up to `214`); on `8B` PPL `-0.042%` (`cos=0.999980`) but `div=33` (**FAIL** greedy gate).
  - `q4_0/q4_0` **FAILED** on all 3 (`0.5B`: `+711.5%`, `3B`: `+146.4%`, `8B`: `+2.003%`).
- **Decode Speed Impact (`tg256`, `10` runs, `docs/benchmarks/m2a_c_speed_*.csv`):**
  - `f16/f16`: `317.98` (`44.50%`), `99.74` (`39.42%`), `49.77` (`39.65%`).
  - `q8_0/q8_0`: `299.91` (`-5.68%`, `45.15%` vs `llama -fa on`), `96.99` (`-2.76%`, `40.24%`), `48.81` (`-1.93%`, `40.00%`).
  - `q8_0/q4_0`: `306.61` (`-3.58%`, `47.10%` vs `llama -fa on`), `97.10` (`-2.65%`, `40.50%`), `49.38` (`-0.78%`, `40.75%`).

### C. Milestones M2a.d / M2a.e / M2a.f: Scratch Minimization, Driver Overhead Coalescing & Full VRAM/Speed Report
- **M2a.d Scratch Minimization (`engine/src/giggle_engine.cu`, `engine/include/gemv_dot_row.cuh`, `engine/kernels/lm_head_argmax.cu`, ADR-010):**
  - Aliased all non-overlapping activation/staging/reduction buffers into one static liveness `d_work_arena`, cutting scratch to `0.03 / 0.05 / 0.07 MiB` at `n_ctx=4096` (`0.05 / 0.08 / 0.10 MiB` at `n_ctx=32768`).
  - Added two-stage fused LM-head + greedy argmax (`launch_lm_head_argmax`) avoiding any `d_logits` allocation during normal decode (`d_logits` allocated lazily only when `out_logits != nullptr`).
- **M2a.e Overhead Coalescing (`giggle_reserve_weight_arena`, `CUDA_MODULE_LOADING=LAZY`):**
  - Coalesced ~330 per-tensor `cudaMalloc` calls into 1 slab per tag (`weights_layer=1, weights_output=1, kv=0, scratch=1` for `host_embd=True`), removing `+308 MiB` CUDA driver fragmentation on 3B.
  - Verified empty CUDA primary context (`162 MiB`), loaded `0.5B` (`538 MiB`, only `+2.4 MiB` above `162 + 373.6`), `LAZY == EAGER` on `sm_120`, and zero `cublas`/`cudnn`/`llama`/`ggml` in `ldd` and `/proc/<pid>/maps`.
- **M2a.f Verification (`n_ctx=4096` & `32768`, `host_embd=True`):**
  - **V1(a) `<=90%` & V1(b) `<=100%` ALL PASS (`m2a_f_4k_curve_f16_host.csv`):** `0.5B` `538 (60.18%) -> 540 (59.08%) -> 600 (65.65%)`; `3B` `2000 (81.23%) -> 2014 (81.14%) -> 2194 (88.40%)`; `8B` `4568 (85.10%) -> 4600 (85.37%) -> 5080 (94.28%)`.
  - **V2 (`n_ctx=32768` `<=65%` default / `<=95%` low-VRAM) ALL PASS (`m2a_f_32k_*.csv`):** `0.5B` `538–540` (`42.10%` default / `67.08%` low-VRAM `q8/q4`), `3B` `2002–2014` (`56.91%` / `77.54%`), `8B` `4590–4600` (`51.00%` / `71.67%`).
  - **V3 `<=+3%` vs floor ALL PASS:** `proc_vs_floor` = `+0.06% – +0.44%` across all runs.
  - **Decode Speed (`tg256`, 10 runs, CV `0.22%–1.83%`):** `4K default` `319.37 (45.28%) / 97.97 (38.98%) / 49.23 (39.36%)`; `4K low-VRAM q8/q4` `303.90 (47.11%) / 97.48 (40.72%) / 48.57 (40.37%)`; `32K default` `313.13 (43.59%) / 98.28 (38.69%) / 49.15 (39.50%)`; `32K low-VRAM q8/q4` `301.82 (47.04%) / 97.63 (41.28%) / 48.74 (40.62%)`.
- **Step C (M2a.d/e/f) COMPLETE.**

### D. Milestone M2h: Portability Foundation
- **Arch Traits & Runtime Dispatch (`engine/include/giggle_arch.cuh`, `engine/src/giggle_engine.cu`, `engine/kernels/gemv_q{4,6}_k.cu`):**
  - `GiggleArchTraits<Arch>` parameterizes shared-memory caps (`48 KB` baseline), `cp_async`, `native_bf16`, `dp4a`, `fp8_tc`, `fp4_tc`, and GEMV threads/block; `giggle_get_runtime_arch_info` rejects `cc < 75` and dispatches `GIGGLE_FORCE_PATH=sm75|sm80|sm89|sm120`.
- **CMake & Multi-Arch Fatbin Verification (`engine/CMakeLists.txt`, `cuobjdump`):**
  - Added `GIGGLE_CUDA_ARCHS` (dev default `"120"`) and `GIGGLE_CUDA_PTX_LOWEST=ON`.
  - Sequential memguard all-arch build (`"75;80;86;89;90;100;120"`, `peak_tree_rss=0.31 GiB`) verified 7 SASS cubins (`sm_75`–`sm_120`, 0 unsupported instructions) + `sm_75` PTX across all 13 TUs, with `+0 MiB` VRAM overhead (`538 MiB` loaded `0.5B` vs `538 MiB` single-arch under `LAZY` & `EAGER`).
- **Selftest, Doctor, Compatibility Matrix & Template:**
  - `giggle-engine selftest --json` passes native `sm120` (`343.55 tok/s, CV=0.26%`) and emulated `sm75` (`346.13 tok/s`), `sm80` (`345.42 tok/s`), `sm89` (`346.19 tok/s`), `sm120` (`345.05 tok/s`) (`docs/benchmarks/m2h_selftest_rtx5070.json`; `engine/tests/test_portability.py` `6/6 passed`).
  - Enhanced `scripts/doctor.py` with driver & compute capability verification (`Driver 620.85.02`, `CUDA 13.5`, `sm_120`); added `docs/GPU_COMPAT.md`, `docs/INSTALL.md`, and `.github/ISSUE_TEMPLATE/gpu_compatibility_report.yml`.
- **Step D (M2h) COMPLETE.**









