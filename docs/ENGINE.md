# Giggle Engine (`giggle-engine`)

Giggle Engine is Giggle Studio's open-source (Apache-2.0) **experimental** CUDA LLM inference engine, purpose-built and optimized for **NVIDIA GeForce RTX 5070 (Blackwell `sm_120`, 12 GB VRAM)**.

---

## 1. Toolchain & Prerequisites

- **CUDA Toolkit Requirement:** **CUDA Toolkit >= 12.8 required** (Blackwell architecture `sm_120` / `sm_120a` compute capability 12.0 requires NVCC >= 12.8).
- **Verified Environment (CachyOS / Arch Linux):**
  - Compiler: NVIDIA (R) CUDA compiler driver release `13.5`, `V13.5.37` (`CUDA_HOME=/opt/cuda`), host compiler `/usr/bin/g++` (`GCC 16.2.1 20261122` via `NVCC_CCBIN` / `CMAKE_CUDA_HOST_COMPILER`).
  - Driver: NVIDIA Driver `620.85.02` (`CUDA UMD 13.5`).
  - Python & Node: Python `3.12.16` (`.venv` via `uv venv --python 3.12`).
  - Target Architecture: `-arch=sm_120` (`CMAKE_CUDA_ARCHITECTURES=120`).
- **System Doctor Integration:** Giggle Studio's Doctor check (`backend/app/api/system.py` / `scripts/doctor.py`) dynamically discovers the CUDA Toolkit via `CUDA_HOME` or `PATH` (fallback `/opt/cuda` and `/usr/local/cuda`), queries `nvcc --version`, and verifies isolated `giggle-engine` readiness (`libgiggle_engine.so` present and zero `llama.cpp` symbols/modules loaded).
- **Backend Isolation & Selection:** `giggle-engine` and `llama.cpp` are strictly separate, user-selectable backends (chosen in the UI model-load dialog or API). Selecting `giggle-engine` never starts, imports, or falls back to `llama.cpp`; unsupported models fail explicitly with a Turkish message suggesting manual `llama.cpp` selection.
- **Concurrency & Resource Discipline:** GPU runs are synchronized via `scripts/gpu_run.sh` under `flock /tmp/giggle-gpu.lock` + `scripts/memguard.py` (6.0 GiB process-tree RSS limit, >= 4.0 GiB pre-start `MemAvailable` check, GPU idle verification).

---

## 2. Objectives & Success Criteria

- **Target Hardware:** NVIDIA GeForce RTX 5070 12GB VRAM (Blackwell `sm_120`, Compute Capability 12.0)
- **Target Model Matrix:** `Qwen2.5-0.5B-Instruct`, `Qwen2.5-3B-Instruct`, `Meta-Llama-3.1-8B-Instruct` (all `Q4_K_M`, `n_ctx=4096`)
- **Primary Performance & Memory Targets (M2–M4, ROADMAP UPDATE 3.2):**
  - **S (Speed):** Pure single-stream decode $\ge 100\%$ of `llama.cpp` median on $\ge 2$ of the 3 target models and $\ge 95\%$ on the third; prompt processing (`pp512`, `pp4096`) $\ge 90\%$ (scheduled in M4). Ratio to `llama.cpp` is reported next to every speed and VRAM metric.
  - **V1 (n_ctx 4096 VRAM, fixed in Update 3.1/3.2):**
    - **(a) Steady state after load and after 256 generated tokens with lazy KV:** $\le 90\%$ of `llama.cpp` default configuration across all 3 models.
    - **(b) Full 4096-token context with f16 KV:** $\le 100\%$ of `llama.cpp` default (parity or better).
  - **V2 (n_ctx 32768 VRAM):** With low-VRAM KV settings (quantized KV + lazy allocation): $\le 65\%$ of `llama.cpp` default and $\le 95\%$ of `llama.cpp` best low-VRAM configuration (flash attention on, `-ctk/-ctv q8_0` and `q4_0`, small `-b/-ub`).
  - **V3 (Allocator Accounting):** Every device allocation accounted vs theoretical floor; total within $+3\%$ of floor.
- **Fallback Backend:** `llama.cpp` built from source remains an independent selectable backend and reference benchmark baseline.

---

## 3. llama.cpp Baseline Measurements (RTX 5070 `sm_120`, `n_ctx=4096`)

### 3.1 Source Build & Harness Methodology (`commit 9b2d800`)
- **Source Repository:** `data/third_party/llama.cpp` (Git Commit: `9b2d800`)
- **CMake Build Flags:** `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=data/bin/llamacpp -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=$NVCC_CCBIN`
- **Unified Probe (`engine/bench/llama_probe.cpp`) & Official `llama-bench`:** Executed under `scripts/gpu_run.sh` (`n_ctx=4096`, `runs=10`, `warmup=8`, `fa=auto`, `-ngl 99`). `tg256` prefills 32 prompt tokens and synchronizes first, then times only 256 uninterrupted single-token decode steps using CUDA backend greedy sampling (`cparams.samplers` + `llama_sampler_chain` with `llama_sampler_init_greedy()`, matching `GiggleEngine`'s GPU argmax without per-token host logits copies or 2.4 MB `std::vector<llama_token_data>` `mmap`/`munmap` churn). `e2e_decode_256` (32 prefill + 255 decode) and `pp512` (`n_batch=2048`, `n_ubatch=512`) are measured as separate passes.

| Model (`Q4_K_M`, `n_ctx=4096`) | Test (`llama_probe`) | Prompt / Gen | Median t/s | StdDev | CV (%) | Min | Max | TTFT (ms) | Temp | SM Clock |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5-0.5b-instruct** | `tg256` (pure) | 32 / 256 | **733.19** | 0.50 | **0.07%** | 732.20 | 733.70 | 3.29 | 46.9°C | 2,915 MHz |
| **qwen2.5-0.5b-instruct** | `e2e_decode_256` | 32 / 256 | **729.27** | 2.66 | **0.37%** | 721.14 | 730.15 | 3.29 | 46.9°C | 2,915 MHz |
| **qwen2.5-0.5b-instruct** | `pp512` | 512 / 0 | **50,835.26** | 364.28 | **0.72%** | 49,716.45 | 51,018.39 | - | 46.9°C | 2,915 MHz |
| **qwen2.5-3b-instruct** | `tg256` (pure) | 32 / 256 | **264.39** | 7.24 | **2.74%** | 243.80 | 265.82 | 8.23 | 65.8°C | 2,934 MHz |
| **qwen2.5-3b-instruct** | `e2e_decode_256` | 32 / 256 | **262.07** | 11.37 | 4.34% | 235.40 | 264.83 | 8.23 | 65.8°C | 2,934 MHz |
| **qwen2.5-3b-instruct** | `pp512` | 512 / 0 | **12,441.88** | 600.89 | 4.83% | 11,078.50 | 12,498.98 | - | 65.8°C | 2,934 MHz |
| **Meta-Llama-3.1-8B-Instruct** | `tg256` (pure) | 32 / 256 | **120.00** | 1.27 | **1.06%** | 117.49 | 121.71 | 15.10 | 72.5°C | 2,911 MHz |
| **Meta-Llama-3.1-8B-Instruct** | `e2e_decode_256` | 32 / 256 | **120.28** | 2.42 | **2.01%** | 115.25 | 122.43 | 15.10 | 72.5°C | 2,911 MHz |
| **Meta-Llama-3.1-8B-Instruct** | `pp512` | 512 / 0 | **5,021.73** | 160.87 | 3.20% | 4,732.78 | 5,356.65 | - | 72.5°C | 2,911 MHz |

Official `llama-bench` CLI reference (`-ngl 99 -fa auto -p 512,512,4096 -n 256 -r 10`, discarding initial cold `pp512`):
- **0.5B:** `tg256 = 753.76 tok/s (CV=0.36%)`, `pp4096 = 46,757.28 tok/s (CV=0.18%)`, `pp512 = 50,602.56 tok/s (CV=5.48%)`.
- **3B:** `tg256 = 242.19 tok/s (CV=1.87%)`, `pp4096 = 10,740.77 tok/s (CV=1.98%)`, `pp512 = 11,243.51 tok/s (CV=2.26%)`.
- **8B:** `tg256 = 123.28 tok/s (CV=1.10%)`, `pp4096 = 4,921.67 tok/s (CV=1.56%)`, `pp512 = 5,155.05 tok/s (CV=3.40%)`.
*(All pure `tg256` baselines achieve CV < 3%. Minor CV elevation 3.2%–5.5% on short `pp512`/`3B e2e` bursts is caused by single-run outliers under unpinned desktop GPU boost/thermal scaling on ~10–41 ms execution windows.)*

Full comparison tables and CSV/JSON logs are in `docs/BASELINE.md`, `docs/benchmarks/m1b_comparison.csv`, and `docs/benchmarks/m1b_vram_comparison.csv`.

---

## 4. Milestone M0 Ground Truth & Parity Verification

Milestone M0 delivers mathematical ground truth verification tools:

1. **PyTorch Reference Implementation (`engine/reference/model.py`):**
   - Pure PyTorch implementation of Qwen2 / Llama 3 decoder-only architecture:
     - `RMSNorm` layer normalization.
     - `RotaryEmbedding` (HuggingFace `rotate_half` RoPE with arbitrary frequency base).
     - `CausalSelfAttention` with Grouped Query Attention (GQA), RoPE, and causal masking.
     - KV Cache support for fast $O(1)$ token decode steps and chunked prefill.
     - `SwiGLUMLP` feed-forward network ($w_2(\text{silu}(w_1(x)) \odot w_3(x))$).
     - Full residual connections and unembedding LM head.
2. **GGUF Direct Weight Loader (`engine/reference/loader.py`):**
   - Parses GGUF metadata, detects architecture configurations, and dequantizes weights (Q4_K, Q6_K, Q8_0, F16) into PyTorch model tensors.
3. **Logits Parity Verification Tool (`engine/tools/compare_logits.py`):**
   - Evaluates multi-domain prompts ($\ge 2048$ tokens) composed of repository code, markdown, and Turkish JSON.
   - Computes: `max_abs_diff`, `mean_abs_diff`, `median_abs_diff`, `mean_kl_divergence`, `cosine_similarity`, `top1_agreement`, `top5_agreement`, `top10_agreement`, and `perplexity`.
   - Executes greedy autoregressive generation parity (256 and 1000 tokens) reporting the exact index of first divergence.

### Measured Parity Verification (Qwen2.5-0.5B-Instruct Q4_K_M on 2048 Tokens)

```text
======================================================================
GIGGLE STUDIO - LOGITS PARITY & VERIFICATION REPORT
======================================================================
Prompt Tokens Evaluated : 2048
Vocab Size              : 151936
Max Abs Diff            : 1.004091
Mean Abs Diff           : 0.073288
Median Abs Diff         : 0.068661
Mean KL Divergence      : 0.002618
Cosine Similarity       : 0.999467
Top-1 Agreement         : 96.00%
Top-5 Agreement         : 96.27%
Top-10 Agreement        : 96.56%
Perplexity (Reference)  : 80.7828
Perplexity (llama.cpp)  : 80.8599
Perplexity Difference   : 0.0770 (0.09% relative difference)
Greedy Parity (256 tok) : Divergence at token 38
Greedy Parity (1000 tok): Divergence at token 38
======================================================================
```

4. **Tokenizer Parity (`engine/tools/verify_tokenizer.py`):**
   - 100% exact match across all 8 test cases (English, Turkish Unicode with diacritics, Python code, C++ CUDA code, JSON/Markdown, Whitespace, Emojis, and Special Chat Tokens).

---

## 5. Milestone Roadmap

| Milestone | Description | Status | Verification Gate |
| :--- | :--- | :---: | :--- |
| **M0** | Ground truth PyTorch reference, benchmark harness, baseline metrics, logits tool | **Completed** | Tagged `engine-m0b-done`. |
| **M1** | Naive CUDA engine (F16, Q8_0, Q5_0, Q4_K, Q6_K), parity pass, backend integration | **Completed** | Tagged `engine-m1-done`. |
| **M1b** | Multi-model audit (`0.5B`/`3B`/`8B`), pure `tg256`, symmetric VRAM, isolation tests | **Completed** | Streamed 2048-tok parity + 1000-tok greedy parity, pure `tg256` vs `llama.cpp`, `cudaMemGetInfo` + `nvidia-smi` VRAM audit, isolation tests. Tagged `engine-m1b-done`. |
| **M1c** | Broad GGUF coverage inventory, declarative architecture registry, GGUF tokenizer & chat template | *Next* | Coverage matrix `docs/COVERAGE.md`, registry dispatch, zero regression on `0.5B`/`3B`/`8B`. |
| **M2** | Decode optimization (weight repacking, vectorized loads, `Q8_1`/shared activations, GEMV fusion, Flash-Decoding, quantized embeddings) | *Pending* | Pure decode speedup measured vs achievable memory bandwidth & VRAM target $\le$ `llama.cpp` $+ 5\%$. |
| **M3** | Launch overhead removal (CUDA Graphs, small-model megakernel experiment) | *Pending* | Measured against graph version ($\ge 100\%$ on 2/3 models, $\ge 95\%$ on 3rd). |
| **M4** | Prefill optimization (chunked prefill, tensor-core GEMM, FlashAttention) | *Pending* | Prompt-processing (`pp512`) $\ge 90\%$ of `llama.cpp`. |
| **M5** | Product integration (Giggle Engine vs llama.cpp UI comparison, Doctor checks, docs) | *Pending* | Live side-by-side benchmark button in Giggle Studio UI. |

---

## 6. Milestone M1 & M1b Audit: Naive CUDA Engine Verification & Benchmarks

Milestone M1 delivers an **experimental** naive CUDA inference engine compiled for Blackwell `sm_120`, and Milestone M1b audits its accuracy, decode/prefill throughput, VRAM footprint, and isolation across all three matrix models:

### 6.1 Kernel Architecture & Native Mixed Quantization
- **Layer Normalization:** `kernels/rmsnorm.cu` (FP16 RMSNorm with warp/block reductions and epsilon parameter).
- **Position Embedding & KV Staging:** `kernels/rope.cu` (both `NORM` and `NEOX` layouts + per-frequency scaling factors for Llama-3.1 RoPE, fused KV-cache writing).
- **Activation:** `kernels/swiglu.cu` (Elementwise $\text{silu}(\text{gate}) \odot \text{up}$).
- **Decode Attention:** `kernels/attention.cu` (GQA-aware decode attention kernel supporting variable `head_dim` and GQA ratios).
- **Sampling:** `kernels/sampling.cu` (Greedy GPU argmax sampler returning integer token ID directly without host allocs).
- **Quantized Matrix-Vector Multiplication (GEMV):**
  - FP16: `kernels/gemv_f16.cu` with fused bias and residual addition.
  - Q8_0: `kernels/gemv_q8_0.cu` (32 elements per block, FP16 scale).
  - Q5_0: `kernels/gemv_q5_0.cu` (32 elements per 22-byte block, 5-bit unpacked via warp reduction).
  - Q4_K: `kernels/gemv_q4_k.cu` (256-element superblocks, 144 bytes, 6-bit scales/mins).
  - Q6_K: `kernels/gemv_q6_k.cu` (256-element superblocks, 210 bytes, both residual-add and untied `output.weight` FP32 logits output).
  - Native router loads standard GGUF `Q4_K_M` weights directly (`Q4_K`/`Q5_0`/`Q6_K`/`Q8_0`/`F16`) and passes host memory limits cleanly via row-chunked loading and `madvise(MADV_DONTNEED)`.

### 6.2 Streamed Parity Verification (2,048 Prompt Tokens + 1,000 Greedy Tokens, `Q4_K_M`)

| Model | Reference Backend | Prompt Tokens | Max Abs Diff | Mean Abs Diff | Mean KL | Cosine Sim | Top-1 Agreement | Perplexity (Ref / Engine) | Greedy (256 / 1000 tok) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B-Instruct** | PyTorch FP16 (CUDA) | 2,048 | 0.169282 | 0.005686 | 0.000021 | **0.999995** | **99.90%** | 79.2615 / 79.2527 | 100% identical / 100% identical | **PASSED** |
| **Qwen2.5-3B-Instruct** | PyTorch FP16 (CUDA) | 2,048 | 0.256623 | 0.005043 | 0.000016 | **0.999996** | **99.37%** | 39.5216 / 39.5168 | 100% identical / 100% identical | **PASSED** |
| **Llama-3.1-8B-Instruct** | `llama.cpp` (`9b2d800`, same-quant) | 2,048 | 1.011983 | 0.030983 | 0.000492 | **0.999881** | **98.34%** | 36.5153 / 36.5030 | Div at tok 37 / Div at tok 37 | **PASSED** *(cross-engine)* |
| **Llama-3.1-8B (`--limit-layers 12`)** | PyTorch FP16 (CUDA) | 512 | 0.165793 | 0.003927 | 0.000016 | **0.999996** | **98.83%** | - | Div at tok 162 *(truncated 12L net)* | Cross-check verified |

*Notes on Llama-3.1-8B Reference Limitation:* Full-precision FP16 weights for an 8B model (~16 GB) exceed the RTX 5070's 12 GB VRAM, and CPU FP32/FP16 inference of 8B is omitted to stay within the 16 GB system's 6.0 GiB process-tree RSS limit. Full-2048-token 8B parity is therefore audited against source-built `llama.cpp` (`9b2d800`, 7/7 sampled positions at `[0, 63, 255, 511, 1023, 1535, 2047]` match `top1` 100% and `top5_overlap=1.0`). The `max_abs=1.012` / token-37 greedy divergence against `llama.cpp` matches the M0 finding (`max_abs=1.004` / token-38 on 0.5B): `llama.cpp` quantizes intermediate activations to `Q8_1` inside `Q4_K`/`Q6_K` GEMV/MMVQ kernels whereas `giggle-engine` and PyTorch retain `FP16` activations. The `--limit-layers 12` PyTorch FP16 CUDA check confirms `Cosine=0.999996` and `Max Abs Diff=0.165793`, verifying Llama-3 RoPE scaling, GQA `32:8`, `Q6_K attn_v`, and untied `Q6_K output.weight`.

### 6.3 Measured M1b Performance vs `llama.cpp` (`commit 9b2d800`, `n_ctx=4096`, `runs=10`, `warmup=8`)

| Model (`Q4_K_M`) | Metric | `giggle-engine` (Median / CV) | `llama.cpp` `llama_probe` (Median / CV) | Ratio (`giggle / llama`) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Qwen2.5-0.5B** | `tg256` (pure) | **334.82 tok/s** (0.08%) | 733.19 tok/s (0.07%) | **45.67%** | TTFT: 84.93 ms vs 3.29 ms |
| **Qwen2.5-0.5B** | `e2e_decode_256` | **302.48 tok/s** (0.02%) | 729.27 tok/s (0.37%) | **41.48%** | Token-by-token prefill in M1 |
| **Qwen2.5-0.5B** | `pp512` | **310.53 tok/s** (0.01%) | 50,835.26 tok/s (0.72%) | **0.61%** | GEMM batched prefill is M4 |
| **Qwen2.5-3B** | `tg256` (pure) | **92.10 tok/s** (1.50%) | 264.39 tok/s (2.74%) | **34.83%** | TTFT: 325.64 ms vs 8.23 ms |
| **Qwen2.5-3B** | `e2e_decode_256` | **83.84 tok/s** (1.29%) | 262.07 tok/s (4.34%) | **31.99%** | Token-by-token prefill in M1 |
| **Qwen2.5-3B** | `pp512` | **88.89 tok/s** (1.25%) | 12,441.88 tok/s (4.83%) | **0.71%** | GEMM batched prefill is M4 |
| **Llama-3.1-8B** | `tg256` (pure) | **45.97 tok/s** (1.03%) | 120.00 tok/s (1.06%) | **38.31%** | TTFT: 682.71 ms vs 15.10 ms |
| **Llama-3.1-8B** | `e2e_decode_256` | **41.01 tok/s** (0.87%) | 120.28 tok/s (2.01%) | **34.10%** | Token-by-token prefill in M1 |
| **Llama-3.1-8B** | `pp512` | **44.39 tok/s** (1.43%) | 5,021.73 tok/s (3.20%) | **0.88%** | GEMM batched prefill is M4 |

### 6.4 Symmetric VRAM Audit (`n_ctx=4096`, `cudaMemGetInfo` & `nvidia-smi`)

| Model (`Q4_K_M`, `n_ctx=4096`) | Engine | `cudaMemGetInfo` Peak Delta | `nvidia-smi` Peak (`+Delta`) | Internal Pool | Delta vs `llama.cpp` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B-Instruct** | `giggle-engine` | **760.6 MiB** | 2,394 MiB (+931 MiB) | 681.84 MiB | **-1.9%** |
| **Qwen2.5-0.5B-Instruct** | `llama.cpp` | **775.1 MiB** | 2,424 MiB (+957 MiB) | - | baseline |
| **Qwen2.5-3B-Instruct** | `giggle-engine` | **2,855.4 MiB** | 4,515 MiB (+3,026 MiB) | 2,572.52 MiB | **+23.1%** |
| **Qwen2.5-3B-Instruct** | `llama.cpp` | **2,320.0 MiB** | 3,955 MiB (+2,490 MiB) | - | baseline |
| **Llama-3.1-8B-Instruct** | `giggle-engine` | **6,120.0 MiB** | 7,755 MiB (+6,290 MiB) | 5,917.59 MiB | **+17.1%** |
| **Llama-3.1-8B-Instruct** | `llama.cpp` | **5,228.0 MiB** | 6,863 MiB (+5,398 MiB) | - | baseline |

*Audit Findings & Bottleneck Summary:*
- **Decode Speed Gap (`35%–46%`):** Naive M1 decode kernels use scalar/warp-per-row FP16 activations without `Q8_1`/`dp4a` activation quantization, 128-bit weight repacking, fused QKV/SwiGLU projections, or CUDA Graphs. Closing this gap to $\ge 100\%$ of `llama.cpp` is the goal of **M2** and **M3**.
- **Prefill Speed:** Current M1 prefill processes prompts via a sequential **token-by-token GEMV loop**, yielding $0.6\%–0.9\%$ of `llama.cpp` batched prefill; cuBLAS/CUTLASS batched GEMM + FlashAttention prefill is scheduled for **M4**.
- **VRAM Footprint:** Removing M1's asymmetric measurement baseline refutes the earlier `"~5x less memory"` claim: `giggle-engine` currently uses **+17%–23% more VRAM** on 3B/8B because `token_embd.weight` is dequantized to FP16 on load (e.g., ~1,002 MiB vs ~280 MiB quantized on 8B) plus fixed context scratch. Keeping `token_embd` quantized and tightening workspace buffers is scheduled for **M2**.

---

## 7. Milestone M2a: Embedding Placement & `llama.cpp` Buffer Architecture

### 7.1 Why `llama.cpp` Keeps Input Embeddings on CPU by Default
Inspection of `data/third_party/llama.cpp/src/llama-model.cpp` (`commit 9b2d800`, lines 1963–1975) and `src/llama-model-loader.cpp` (lines 1371–1377) confirms how `llama.cpp` assigns buffers even with `-ngl 99`:
- **Input layer (`LLM_TENSOR_LAYER_INPUT`, i.e., `token_embd.weight` for `GGML_OP_GET_ROWS`):** `pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };` with explicit comment: *"there is very little benefit to offloading the input layer, so always keep it on the CPU"*.
- **Output layer (`LLM_TENSOR_LAYER_OUTPUT`, i.e., `output.weight` and `output_norm.weight`):** assigned via `get_layer_buft_list(n_layer_all)` to `CUDA0` (`dev_output`). For models with tied embeddings in GGUF (no separate `output.weight`), `models/qwen2.cpp` and `models/llama.cpp` create a `TENSOR_DUPLICATED` output tensor on `CUDA0`, keeping `token_embd.weight` on `CPU_Mapped` and `output` on `CUDA0`.
- **Verified Runtime Logs (`llama-completion -ngl 99 -c 4096 -lv 4`):**
  - `qwen2.5-0.5b-instruct-q4_k_m.gguf`: `CPU_Mapped = 89.26 MiB` (`token_embd.weight`, `Q5_0`), `CUDA0 model = 373.73 MiB` (`weights.layer` 235.63 + `output.weight` `Q8_0` 137.94), `CUDA0 KV = 48.00 MiB`, `CUDA0 compute = 307.77 MiB`.
  - `qwen2.5-3b-instruct-q4_k_m.gguf`: `CPU_Mapped = 166.92 MiB` (`token_embd.weight`, `Q4_K`), `CUDA0 model = 1834.83 MiB` (`weights.layer` 1590.93 + `output.weight` `Q6_K` 243.43), `CUDA0 KV = 144.00 MiB`, `CUDA0 compute = 316.77 MiB`.
  - `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf`: `CPU_Mapped = 281.81 MiB` (`token_embd.weight`, `Q4_K`), `CUDA0 model = 4403.49 MiB` (`weights.layer` 3992.00 + `output.weight` `Q6_K` 410.98), `CUDA0 KV = 512.00 MiB`, `CUDA0 compute = 286.52 MiB`.

This explains why `giggle-engine` with `host_embd=True` achieves near-parity (`73%` / `99%` / `98%` of `llama.cpp` `smi_proc_peak` at `n_ctx=4096` with preallocated f16 KV), whereas keeping `token_embd.weight` on GPU (`83%` / `105%` / `103%`) uses `89–282 MiB` more weight VRAM than `llama.cpp` default. Note also that all three matrix GGUFs (`0.5B`, `3B`, `8B`) actually store a separate `output.weight` tensor in the GGUF file (they are **untied** in the GGUF files despite HF `0.5B`/`3B` using tied weights during training).

### 7.2 Theoretical VRAM Floor Model & Definitions (`info --vram`)
The floor model (`engine/python/vram_estimator.py`, exposed via `giggle-engine info --vram`) defines two explicit, non-overlapping baselines:

$$\text{Floor}_{\text{pool}}(T_{\text{kv}}) = W_{\text{embd}} + \sum_{t} W_{\text{layer}}(t) + W_{\text{output}} + \underbrace{L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot (\text{BPE}_K + \text{BPE}_V)}_{\text{KV bytes/token}} \cdot T_{\text{kv}} + S_{\text{floor}}$$

$$\text{Floor}_{\text{process}}(T_{\text{kv}}) = \text{Floor}_{\text{pool}}(T_{\text{kv}}) + C_{\text{cuda\_ctx}}$$

where:
- **$W_{\text{embd}}$:** Raw GGUF bytes of `token_embd.weight` (`0` when `host_embd=True` on untied models).
- **$\sum_t W_{\text{layer}}(t)$:** Sum over every tensor type $t$ across all $L$ transformer blocks (native quant types `F16/Q5_0/Q8_0/Q4_K/Q6_K` stored in native GGUF bytes; `F32` norms/biases stored as `F16`).
- **$W_{\text{output}}$:** `output.weight` (native GGUF bytes, or `0` if tied) + `output_norm.weight` (`F16`) + `rope_freqs.weight` (`F32`).
- **KV cache ($T_{\text{kv}}$ tokens):** $\text{BPE} \in \{2.0\ (\text{f16}),\ \frac{34}{32}\ (\text{q8\_0}),\ \frac{18}{32}\ (\text{q4\_0})\}$ bytes/element, multiplied by $L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot T_{\text{kv}}$.
- **Scratch floor ($S_{\text{floor}}$):** Non-overlapping single-token decode activations `(2*H + 2*n_q*d_head + 2*n_kv*d_head + 2*I)*2 + 4096` bytes (`0.03–0.13 MiB`, assuming fused norm/lm_head/sampling without full `vocab * 4` logits materialization).
- **CUDA context ($C_{\text{cuda\_ctx}}$):** Measured empty primary CUDA context baseline (`162.0 MiB` on RTX 5070 Driver `620.85.02` / CUDA `13.5`).

Two distinct percentages are always reported without mixing scopes:
- `pool_vs_floor_pct = (engine_internal_pool_mb / floor_pool_mb - 1) * 100`
- `proc_vs_floor_pct = (smi_proc_peak_mb / floor_process_mb - 1) * 100`

*(In the initial M2a.a report, `pool=681.84 MiB` was printed next to `floor_process=672.86 MiB` and `+38.22%`, where `+38.22%` was actually `smi_proc_peak=930 MiB` vs `floor_process=672.86 MiB`, whereas `pool` vs `floor_pool=510.86 MiB` is `+33.47%`.)*

| Stage & Mode (`n_ctx=4096`, `f16` KV) | Model | Pool (MiB) | Floor Pool (MiB) | Pool vs Floor | `smi_proc` Peak (MiB) | Floor Process (MiB) | Proc vs Floor | `llama.cpp` `smi_proc` (MiB) | Ratio (`giggle / llama`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M2a.a** (`f16_dequant` embd) | `Qwen2.5-0.5B` | 681.84 | 510.86 | +33.47% | 930.0 | 672.86 | +38.22% | 914.0 | **101.75%** |
| **M2a.a** (`f16_dequant` embd) | `Qwen2.5-3B` | 2572.52 | 2145.34 | +19.91% | 3042.0 | 2307.34 | +31.84% | 2482.0 | **122.56%** |
| **M2a.a** (`f16_dequant` embd) | `Llama-3.1-8B` | 5917.59 | 5196.89 | +13.87% | 6282.0 | 5358.89 | +17.23% | 5390.0 | **116.55%** |
| **M2a.b** (`quantized` GPU embd) | `Qwen2.5-0.5B` | 511.44 | 510.86 | +0.11% | 760.0 | 672.86 | +12.95% | 914.0 | **83.15%** |
| **M2a.b** (`quantized` GPU embd) | `Qwen2.5-3B` | 2145.94 | 2145.34 | +0.03% | 2616.0 | 2307.34 | +13.38% | 2482.0 | **105.40%** |
| **M2a.b** (`quantized` GPU embd) | `Llama-3.1-8B` | 5197.40 | 5196.89 | +0.01% | 5562.0 | 5358.89 | +3.79% | 5390.0 | **103.19%** |
| **M2a.b** (`host_embd=True`) | `Qwen2.5-0.5B` | 422.19 | 421.60 | +0.14% | 670.0 | 583.60 | +14.80% | 914.0 | **73.30%** |
| **M2a.b** (`host_embd=True`) | `Qwen2.5-3B` | 1979.02 | 1978.42 | +0.03% | 2448.0 | 2140.42 | +14.37% | 2482.0 | **98.63%** |
| **M2a.b** (`host_embd=True`) | `Llama-3.1-8B` | 4915.59 | 4915.08 | +0.01% | 5280.0 | 5077.08 | +4.00% | 5390.0 | **97.96%** |

### 7.3 M2a.b Closure: Output Projection with `host_embd=True`, Streamed Parity & `tg256` Impact
- **Why `0.5B` and `3B` report `weights.embd = 0.0` under `host_embd=True` (and how truly tied models work):**
  - Although Qwen2.5-0.5B and Qwen2.5-3B use tied embeddings during HF training, both quantized GGUF files (`qwen2.5-0.5b-instruct-q4_k_m.gguf` and `qwen2.5-3b-instruct-q4_k_m.gguf`) store a **separate `output.weight` tensor** (`Q8_0` `137.94 MiB` on 0.5B; `Q6_K` `243.43 MiB` on 3B) alongside `token_embd.weight` (`Q5_0` `89.26 MiB` on 0.5B; `Q4_K` `166.92 MiB` on 3B). They are **untied at the GGUF level**, so `host_embd=True` places `token_embd.weight` in host `mmap` (`weights.embd = 0.0`) while keeping `output.weight` on GPU (`weights.output = 137.94 / 243.43 MiB`) for `dispatch_gemv_f32`.
  - When a **truly tied GGUF** (no `output.weight` tensor) is loaded with `host_embd=True`, `GiggleEngine.__init__` (`engine/python/giggle_engine.py:352-355`) sets `self.host_embd = False`, uploads `token_embd.weight` to GPU in its native quantized format, and `giggle_finalize_model` (`engine/src/giggle_engine.cu:487-495`) aliases `model->output_weight = model->token_embd` without duplication. Proven end-to-end by `test_tied_gguf_with_host_embd_flag_end_to_end` (`engine/tests/test_embedding_quant.py`, 4/4 passed; cosine `> 0.9999` vs CPU reference).

- **Streamed Parity (2,048 Prompt Tokens + 1,000 Greedy Tokens, M1b Tolerances):**

| Model (`Q4_K_M`) | `host_embd` | Reference | Max Abs Diff | Mean KL | Cosine Sim | Top-1 | Greedy (256 / 1000) | Status | Report |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Qwen2.5-3B** | `False` | PyTorch FP16 | 0.256623 | 0.000016 | **0.999996** | **99.37%** | 100% / 100% | **PASSED** | `m2a_b_qwen3b_quant_parity.json` |
| **Llama-3.1-8B** | `False` | `llama.cpp` | 1.011983 | 0.000492 | **0.999881** | **98.34%** | Div @ 37 / Div @ 37 | **PASSED** | `m2a_b_llama8b_quant_parity.json` |
| **Qwen2.5-0.5B** | `True` | PyTorch FP16 | 0.169282 | 0.000021 | **0.999995** | **99.90%** | 100% / 100% | **PASSED** | `m2a_b_qwen05b_host_parity.json` |
| **Qwen2.5-3B** | `True` | PyTorch FP16 | 0.256623 | 0.000016 | **0.999996** | **99.37%** | 100% / 100% | **PASSED** | `m2a_b_qwen3b_host_parity.json` |
| **Llama-3.1-8B** | `True` | `llama.cpp` | 1.011983 | 0.000492 | **0.999881** | **98.34%** | Div @ 37 / Div @ 37 | **PASSED** | `m2a_b_llama8b_host_parity.json` |

- **`tg256` Decode Speed (`10` runs, `n_ctx=4096`): `host_embd=False` vs `host_embd=True`:**

| Model (`Q4_K_M`) | `host_embd=False` (Median / CV) | Ratio vs `llama.cpp` | `host_embd=True` (Median / CV) | Ratio vs `llama.cpp` | `host_embd` Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | 328.09 tok/s (1.91%) | 45.66% | 329.32 tok/s (1.33%) | 46.10% | +0.37% (noise) |
| **Qwen2.5-3B** | 99.92 tok/s (0.84%) | 38.76% | 99.45 tok/s (0.74%) | 39.20% | -0.47% (noise) |
| **Llama-3.1-8B** | 46.90 tok/s (0.95%) | - | 46.96 tok/s (1.09%) | - | +0.13% (noise) |

- **NOT verified (M2a.b):**
  - Full-precision FP16 `Llama-3.1-8B` PyTorch reference (exceeds 12 GB RTX 5070 VRAM and 6.0 GiB RSS cap; cross-checked against source-built `llama.cpp` `9b2d800` at 2,048 tokens + `--limit-layers 12` PyTorch FP16 CUDA).
  - Real-world downloaded GGUF with omitted `output.weight` (verified on a synthetic `Q5_0` tied GGUF generated by `gguf.GGUFWriter` in `test_embedding_quant.py` because all three matrix GGUFs carry separate `output.weight` tensors).

### 7.4 VRAM-vs-Tokens Curve Baseline (Pre-M2a.c Static KV, `n_ctx=4096`, `f16` KV)
Measured via `engine/bench/measure_vram.py --curve` (`smi_proc` MiB / `cuda_delta` MiB, `host_embd=False`):

| Model (`Q4_K_M`, `n_ctx=4096`) | Engine | `0` tok (After Load) | `256` tok | `1024` tok | `4096` tok | Ratio (`4096` tok) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | `giggle-engine` | 760 / 597.4 | 760 / 597.4 | 760 / 597.4 | 760 / 594.9 | **83.15%** |
| **Qwen2.5-0.5B** | `llama.cpp` | 894 / 732.0 | 914 / 752.0 | 914 / 752.0 | 914 / 752.0 | 100.0% |
| **Qwen2.5-3B** | `giggle-engine` | 2616 / 2454.0 | 2616 / 2454.0 | 2616 / 2454.0 | 2616 / 2454.0 | **105.40%** |
| **Qwen2.5-3B** | `llama.cpp` | 2462 / 2300.0 | 2482 / 2320.0 | 2482 / 2320.0 | 2482 / 2320.0 | 100.0% |
| **Llama-3.1-8B** | `giggle-engine` | 5562 / 5400.0 | 5562 / 5400.0 | 5562 / 5400.0 | 5562 / 5400.0 | **103.23%** |
| **Llama-3.1-8B** | `llama.cpp` | 5368 / 5204.0 | 5388 / 5224.0 | 5388 / 5224.0 | 5388 / 5224.0 | 100.0% |

Both engines reserve full `n_ctx=4096` KV (`48 / 144 / 512 MiB`) up front; `llama.cpp` adds `+20 MiB` on the first token for lazy CUDA compute workspace init (`894->914`, `2462->2482`, `5368->5388`). Raw data: `docs/benchmarks/m2a_b_vram_curve.csv`.

---

## 8. Milestone M2a.c: Lazy Paged KV Cache (`f16` / `q8_0` / `q4_0`)

### 8.1 Architecture
- **Page & Slab Layout (`engine/include/giggle_engine.h`, `engine/src/giggle_engine.cu`):**
  - `GIGGLE_KV_BLOCK_TOKENS = 16` tokens per logical page; `n_ctx` is only a capacity cap (`d_k_pages`/`d_v_pages` device page tables: `2 KB` at `n_ctx=4096`, `16 KB` at `n_ctx=32768`).
  - Zero KV slabs allocated at load (`kv_bytes = 0`). Slabs grow lazily via `ensure_kv_pages_for_pos` (`4` pages = `64` tokens per slab up to 256 tokens; `16` pages = `256` tokens per slab beyond), hitting exact theoretical KV bytes at `256 / 1024 / 4096 / 32768` tokens.
  - Separate `kv_k` and `kv_v` settings (`f16`, `q8_0`, `q4_0`). Per-page `[L, n_kv, 16, head_dim]` layout places quantized payloads first and per-32-element `half` scales second (`34/32` B/elem for `q8_0`, `18/32` B/elem for `q4_0`).
  - Prefix-cache compatible: attention reads solely through `d_k_pages[page_id]` / `d_v_pages[page_id]` indirection. `giggle_reset_kv_cache` resets `kv_used_tokens = 0` for O(1) reuse; `giggle_release_kv_cache` frees all KV slabs back to CUDA.
- **Fused Online-Softmax Attention & Rademacher-FWHT Rotation (`engine/kernels/rope.cu`, `engine/kernels/attention.cu`, ADR-009):**
  - `decode_attention_paged_kernel` uses streaming online softmax over 16-token pages with fused K/V dequantization in `~1.1 KB` shared memory (`O(1)` in `cur_seq_len`, removing the `16 KB–131 KB` shared-memory limit of M1).
  - For quantized KV (`q8_0` or `q4_0`), `rope_paged_kernel` applies an orthogonal Rademacher sign flip + Fast Walsh-Hadamard Transform (`fwht_rademacher_shared`) to spread channel outliers (such as `Qwen2.5-0.5B` `blk.8.attn_k.bias max_abs = 214.0`).

### 8.2 Lazy Paged `f16` KV VRAM-vs-Tokens Curve (`n_ctx=4096`, `docs/benchmarks/m2a_c_vram_curve_f16*.csv`)
Measured `smi_proc` MiB (`ratio vs llama.cpp default`):

| Model (`Q4_K_M`, `n_ctx=4096`) | Engine / Mode | `0` tok (Load) | `256` tok | `1024` tok | `4096` tok |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | `giggle` (`embd` GPU) | 712 (**79.64%**) | 712 (**77.90%**) | 724 (**79.21%**) | 772 (**84.46%**) |
| **Qwen2.5-0.5B** | `giggle` (`host_embd=True`) | 622 (**69.57%**) | 622 (**68.05%**) | 634 (**69.37%**) | 682 (**74.62%**) |
| **Qwen2.5-0.5B** | `llama.cpp` default | 894 (100%) | 914 (100%) | 914 (100%) | 914 (100%) |
| **Qwen2.5-3B** | `giggle` (`embd` GPU) | 2472 (100.41%) | 2488 (100.24%) | 2524 (101.69%) | 2668 (107.49%) |
| **Qwen2.5-3B** | `giggle` (`host_embd=True`) | 2304 (93.58%) | 2320 (93.47%) | 2356 (94.92%) | 2500 (100.72%) |
| **Qwen2.5-3B** | `llama.cpp` default | 2462 (100%) | 2482 (100%) | 2482 (100%) | 2482 (100%) |
| **Llama-3.1-8B** | `giggle` (`embd` GPU) | 5050 (94.08%) | 5082 (94.32%) | 5178 (96.10%) | 5562 (103.23%) |
| **Llama-3.1-8B** | `giggle` (`host_embd=True`) | 4768 (**88.82%**) | 4800 (**89.09%**) | 4896 (**90.87%**) | 5280 (**97.99%**) |
| **Llama-3.1-8B** | `llama.cpp` default | 5368 (100%) | 5388 (100%) | 5388 (100%) | 5388 (100%) |

*(Note: `0.5B` and `8B` with `host_embd=True` already meet V1(a) $\le 90\%$ and V1(b) $\le 100\%$; `3B` carries `+308–360 MiB` CUDA driver allocation overhead from ~324 individual tensor `cudaMalloc` calls, addressed in M2a.e.)*

### 8.3 Quality Gates (`2048` Prompt Tokens + `256` Greedy Tokens vs `f16` KV, `docs/benchmarks/m2a_c_kv_quality.csv`)

| Model | `kv_k / kv_v` | PPL (`f16` -> Quant) | PPL Delta | Gate | Cosine Sim | Top-1 | Greedy `256` Div | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | `q8_0 / q8_0` | 79.2548 -> 80.2138 | +1.210% | $\le +0.5\%$, 256=0 | 0.997167 | 91.31% | tok 9 | **FAIL** |
| **Qwen2.5-0.5B** | `q8_0 / q4_0` | 79.2548 -> 80.6408 | **+1.749%** | $\le +2.0\%$ | 0.995716 | 88.82% | tok 9 | **PASS** |
| **Qwen2.5-0.5B** | `q4_0 / q4_0` | 79.2548 -> 643.1514 | +711.499% | $\le +2.0\%$ | 0.698628 | 29.98% | tok 0 | **FAIL** |
| **Qwen2.5-3B** | `q8_0 / q8_0` | 39.5114 -> 39.5831 | **+0.182%** | $\le +0.5\%$, 256=0 | 0.999967 | 98.93% | None (100%) | **PASS** |
| **Qwen2.5-3B** | `q8_0 / q4_0` | 39.5114 -> 39.4729 | **-0.097%** | $\le +2.0\%$ | 0.999018 | 94.68% | None (100%) | **PASS** |
| **Qwen2.5-3B** | `q4_0 / q4_0` | 39.5114 -> 97.3366 | +146.351% | $\le +2.0\%$ | 0.846898 | 50.63% | tok 1 | **FAIL** |
| **Llama-3.1-8B** | `q8_0 / q8_0` | 36.5056 -> 36.4901 | **-0.042%** | $\le +0.5\%$, 256=0 | 0.999980 | 98.97% | tok 33 | **FAIL** *(greedy)* |
| **Llama-3.1-8B** | `q8_0 / q4_0` | 36.5056 -> 36.5438 | **+0.105%** | $\le +2.0\%$ | 0.999254 | 96.24% | tok 33 | **PASS** |
| **Llama-3.1-8B** | `q4_0 / q4_0` | 36.5056 -> 37.2369 | +2.003% | $\le +2.0\%$ | 0.995678 | 91.16% | tok 12 | **FAIL** *(+0.003%)* |

### 8.4 Decode Speed Impact (`tg256`, `10` runs, `n_ctx=4096`, `docs/benchmarks/m2a_c_speed_*.csv`)

| Model | `f16/f16` (CV / Ratio vs `llama`) | `q8_0/q8_0` (CV / Ratio vs `llama -fa on`) | Delta vs `f16` | `q8_0/q4_0` (CV / Ratio vs `llama -fa on`) | Delta vs `f16` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | 317.98 (0.57% / 44.50%) | 299.91 (1.67% / 45.15%) | -5.68% | 306.61 (0.42% / 47.10%) | -3.58% |
| **Qwen2.5-3B** | 99.74 (0.71% / 39.42%) | 96.99 (0.91% / 40.24%) | -2.76% | 97.10 (0.41% / 40.50%) | -2.65% |
| **Llama-3.1-8B** | 49.77 (0.41% / 39.65%) | 48.81 (0.21% / 40.00%) | -1.93% | 49.38 (0.35% / 40.75%) | -0.78% |

---

## 9. Milestones M2a.d / M2a.e / M2a.f: Scratch Minimization, Overhead Coalescing & Full VRAM/Speed Report

### 9.1 M2a.d Scratch Minimization (`engine/src/giggle_engine.cu`, `engine/kernels/lm_head_argmax.cu`)
- **Single Static Liveness Arena (`d_work_arena`):** Non-overlapping decode buffers (`d_act_q/k/v/attn_out`, SwiGLU `d_act_gate/up`, `d_embd_row_staging`, and `d_partial_vals`/`d_partial_ids`/`d_sample_out`) share one `cudaMalloc` slab sized to $\max(\text{attn}, \text{mlp}, \text{argmax}, \text{row\_staging})$. Combined with `d_act_x`, `d_act_norm`, and page pointer tables (`d_k_pages`/`d_v_pages`), scratch totals **`0.03 MiB`** (`0.5B`), **`0.05 MiB`** (`3B`), and **`0.07 MiB`** (`8B`) at `n_ctx=4096` (`0.05 / 0.08 / 0.10 MiB` at `n_ctx=32768`).
- **Fused LM-Head + Argmax without Logits Buffer:** `launch_lm_head_argmax` (`fused_lm_head_argmax_stage1_kernel` + `stage2_kernel` using `gemv_dot_row.cuh`) computes greedy argmax directly in two reduction stages without allocating `d_logits` in VRAM (`d_logits` is lazily allocated only if `out_logits != nullptr`).
- **Chunked Prefill:** `prefill_chunk_size` (default `256`) bounds prefill loop chunks cleanly.

### 9.2 M2a.e CUDA Context, Module Loading & Driver Slab Overhead
- **Weight-Slab Coalescing (`giggle_reserve_weight_arena`):** Coalesces ~324–330 per-tensor allocations into **1 slab per tag** (`alloc_counts` at load with `host_embd=True`: `weights_layer=1, weights_output=1, kv=0, scratch=1, other=0`), eliminating CUDA driver `2 MiB` page-alignment fragmentation (such as the prior `+308 MiB` overhead on `Qwen2.5-3B`).
- **Measured `0.5B` Overhead (`CUDA_MODULE_LOADING=LAZY` vs `EAGER`, `host_embd=True`):**
  - Empty CUDA primary context: `162 MiB` (`nvidia-smi` compute app).
  - Loaded `0.5B Q4_K_M` (`n_ctx=4096`): `538 MiB` (`pool = 373.6 MiB`, only **`+2.4 MiB`** above `162 + 373.6 = 535.6 MiB`). Identical `538 MiB` in `LAZY` and `EAGER` on single-arch `sm_120`.
  - Binary & runtime `/proc/<pid>/maps` audit (`ldd engine/build/libgiggle_engine.so`): **zero** `cublas`, `cublasLt`, `cudnn`, `llama`, or `ggml` libraries linked or loaded.

### 9.3 M2a.f Full VRAM & Speed Report (`n_ctx = 4096` and `32768`, `host_embd=True`)

#### `n_ctx = 4096` Default (`f16` KV) VRAM-vs-Tokens Curve (`m2a_f_4k_curve_f16_host.csv`, `smi_proc` MiB)
| Model (`Q4_K_M`) | Engine | `0` tok (Load) | `256` tok | `1024` tok | `4096` tok | `proc_vs_floor` @ 256 tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | `giggle-engine` | 538 (**60.18%**) | 540 (**59.08%**) | 552 (**60.39%**) | 600 (**65.65%**) | **+0.26%** |
| **Qwen2.5-0.5B** | `llama.cpp` default | 894 (100%) | 914 (100%) | 914 (100%) | 914 (100%) | — |
| **Qwen2.5-3B** | `giggle-engine` | 2000 (**81.23%**) | 2014 (**81.14%**) | 2050 (**82.59%**) | 2194 (**88.40%**) | **+0.43%** |
| **Qwen2.5-3B** | `llama.cpp` default | 2462 (100%) | 2482 (100%) | 2482 (100%) | 2482 (100%) | — |
| **Llama-3.1-8B** | `giggle-engine` | 4568 (**85.10%**) | 4600 (**85.37%**) | 4696 (**87.16%**) | 5080 (**94.28%**) | **+0.06%** |
| **Llama-3.1-8B** | `llama.cpp` default | 5368 (100%) | 5388 (100%) | 5388 (100%) | 5388 (100%) | — |

*(Even with `token_embd` on GPU (`host_embd=False`, `m2a_f_4k_256tok_quant.csv`), `256`-tok `smi_proc_peak` is `630 / 2182 / 4882 MiB` = **68.93% / 87.91% / 90.61%** of `llama.cpp` and `proc_vs_floor` = **+0.34% / +0.44% / +0.06%**.)*

#### `n_ctx = 4096` & `32768` Low-VRAM & Default Summary (256 Generated Tokens, `host_embd=True`)
| `n_ctx` | Config (`K/V`) | Model | `giggle` `smi_proc` | `llama.cpp` `smi_proc` | Ratio vs `llama` (vs Default) | `proc_vs_floor` |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `4096` | `-fa on` `q8_0/q4_0` | **0.5B** | 538 MiB | 658 MiB | **81.76%** (58.86%) | +0.22% |
| `4096` | `-fa on` `q8_0/q4_0` | **3B** | 2002 MiB | 2164 MiB | **92.51%** (80.66%) | +0.10% |
| `4096` | `-fa on` `q8_0/q4_0` | **8B** | 4590 MiB | 4872 MiB | **94.21%** (85.19%) | +0.26% |
| `32768` | Default (`f16/f16`) | **0.5B** | 540 MiB | 1278 MiB | **42.25%** | +0.26% |
| `32768` | Default (`f16/f16`) | **3B** | 2014 MiB | 3518 MiB | **57.25%** | +0.43% |
| `32768` | Default (`f16/f16`) | **8B** | 4600 MiB | 9000 MiB | **51.11%** | +0.06% |
| `32768` | Low-VRAM `q8_0/q4_0` (`-b 128`) | **0.5B** | 538 MiB | 802 MiB | **67.08%** (42.10%) | +0.22% |
| `32768` | Low-VRAM `q8_0/q4_0` (`-b 128`) | **3B** | 2002 MiB | 2582 MiB | **77.54%** (56.91%) | +0.10% |
| `32768` | Low-VRAM `q8_0/q4_0` (`-b 128`) | **8B** | 4590 MiB | 6404 MiB | **71.67%** (51.00%) | +0.26% |
| `32768` | Low-VRAM `q4_0/q4_0` (`-b 128`) | **0.5B** | 538 MiB | 754 MiB | **71.35%** | +0.29% |
| `32768` | Low-VRAM `q4_0/q4_0` (`-b 128`) | **3B** | 2002 MiB | 2438 MiB | **82.12%** | +0.15% |
| `32768` | Low-VRAM `q4_0/q4_0` (`-b 128`) | **8B** | 4582 MiB | 5892 MiB | **77.77%** | +0.17% |

- **Goals Check:** **V1(a)** ($\le 90\%$ at load & 256 tok): **PASS** (`60.18%–85.37%`); **V1(b)** ($\le 100\%$ at 4096 tok `f16`): **PASS** (`65.65% / 88.40% / 94.28%`); **V2** ($n_{\text{ctx}}=32768 \le 65\%$ default & $\le 95\%$ low-VRAM): **PASS** (`42.10%–57.25%` default, `67.08%–77.54%` low-VRAM `q8/q4`); **V3** ($\le +3\%$ vs floor): **PASS** (`+0.06% – +0.44%`).

#### Decode Speed Across Settings (`10` runs, `host_embd=True`, `m2a_f_*_speed_*.csv`)
| `n_ctx` | Setting | Model | `giggle` `tg256` (CV) | `llama` `tg256` | Ratio | `giggle` `e2e_256` | Ratio |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `4096` | Default (`f16/f16`) | **0.5B** | 319.37 tok/s (1.83%) | 705.27 tok/s | **45.28%** | 280.94 tok/s | **40.11%** |
| `4096` | Default (`f16/f16`) | **3B** | 97.97 tok/s (0.67%) | 251.33 tok/s | **38.98%** | 89.69 tok/s | **35.53%** |
| `4096` | Default (`f16/f16`) | **8B** | 49.23 tok/s (0.50%) | 125.08 tok/s | **39.36%** | 44.12 tok/s | **35.28%** |
| `4096` | Low-VRAM (`q8/q4`, `-fa on`, `-b 128`) | **0.5B** | 303.90 tok/s (1.59%) | 645.04 tok/s | **47.11%** | 272.43 tok/s | **42.38%** |
| `4096` | Low-VRAM (`q8/q4`, `-fa on`, `-b 128`) | **3B** | 97.48 tok/s (0.37%) | 239.37 tok/s | **40.72%** | 86.81 tok/s | **36.34%** |
| `4096` | Low-VRAM (`q8/q4`, `-fa on`, `-b 128`) | **8B** | 48.57 tok/s (0.57%) | 120.32 tok/s | **40.37%** | 43.62 tok/s | **36.16%** |
| `32768` | Default (`f16/f16`) | **0.5B** | 313.13 tok/s (1.66%) | 718.40 tok/s | **43.59%** | 284.05 tok/s | **40.11%** |
| `32768` | Default (`f16/f16`) | **3B** | 98.28 tok/s (0.84%) | 254.03 tok/s | **38.69%** | 89.37 tok/s | **35.40%** |
| `32768` | Default (`f16/f16`) | **8B** | 49.15 tok/s (0.22%) | 124.43 tok/s | **39.50%** | 44.04 tok/s | **35.35%** |
| `32768` | Low-VRAM (`q8/q4`, `-fa on`, `-b 128`) | **0.5B** | 301.82 tok/s (1.09%) | 641.68 tok/s | **47.04%** | 276.92 tok/s | **43.45%** |
| `32768` | Low-VRAM (`q8/q4`, `-fa on`, `-b 128`) | **3B** | 97.63 tok/s (0.47%) | 236.51 tok/s | **41.28%** | 86.39 tok/s | **36.56%** |
| `32768` | Low-VRAM (`q8/q4`, `-fa on`, `-b 128`) | **8B** | 48.74 tok/s (0.65%) | 120.00 tok/s | **40.62%** | 43.67 tok/s | **36.22%** |

---

## 10. Milestone M2h: Portability Foundation & Runtime Architecture Dispatch
- **Architecture Traits & Dispatch (`engine/include/giggle_arch.cuh`, `engine/src/giggle_engine.cu`, `engine/kernels/gemv_q{4,6}_k.cu`):**
  - `GiggleArchTraits<Arch>` parameterizes shared-memory caps (`48 KB` baseline, `64 KB` Turing opt-in, `101–232 KB` Ampere+), `has_cp_async`, `has_native_bf16`, `has_dp4a`, `has_fp8_tc`, `has_fp4_tc`, and GEMV warps/block (`128` threads/block on Turing `sm_75`, `256` on `sm_80+`).
  - `giggle_get_runtime_arch_info` enforces minimum compute capability `>= sm_75`, exposes driver/runtime/device/feature telemetry, and supports `GIGGLE_FORCE_PATH=sm75|sm80|sm89|sm120` emulation on newer silicon.
- **CMake Multi-Arch Support (`engine/CMakeLists.txt`):**
  - Added `GIGGLE_CUDA_ARCHS` (dev default `"120"` native to keep builds lightweight on 16 GB RAM hosts) and `GIGGLE_CUDA_PTX_LOWEST` (`ON`), compiling `-real` cubins for every listed arch plus `-virtual` PTX only for the lowest arch.
  - Sequential memguard all-arch build (`"75;80;86;89;90;100;120"`) succeeded (`peak_tree_rss=0.31 GiB`); `cuobjdump` verified 7 embedded ELF cubins (`sm_75`–`sm_120`, zero `LDGSTS`/`WGMMA` on Turing) and `sm_75` PTX across all 13 TUs, with **+0 MiB VRAM overhead** (`538 MiB` loaded `0.5B` under both `LAZY` and `EAGER`, identical to single-arch `120`).
- **Diagnostics, Selftest & Docs (`engine/python/selftest.py`, `engine/python/cli.py`, `backend/app/api/system.py`):**
  - Added `giggle-engine selftest [--json]` (8 kernel/quant micro-parity checks + optional 64-tok decode bench, `docs/benchmarks/m2h_selftest_rtx5070.json`), enhanced `scripts/doctor.py` with driver/capability reporting, wrote `docs/GPU_COMPAT.md` & `docs/INSTALL.md`, and added `.github/ISSUE_TEMPLATE/gpu_compatibility_report.yml`. `engine/tests/test_portability.py`: `6/6 passed`.







