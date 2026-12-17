# Giggle Studio - Architectural & Engineering Decisions (ADR)

This document records the foundational architectural, security, and licensing decisions made for Giggle Studio.

---

## ADR-001: Open Source License Selection (Apache-2.0)
- **Status:** Accepted
- **Context:**
  We need a recognized open-source license that protects user freedom, provides patent grant protections, and remains compatible with the ecosystem of machine learning tools (PyTorch, Hugging Face Transformers, llama.cpp, PEFT, TRL).
- **Options Evaluated:**
  1. *MIT:* Highly permissive, but lacks explicit patent grant terms and contributor patent retaliation clauses.
  2. *AGPL-3.0:* Strong copyleft. While it prevents SaaS lock-in, it creates legal friction with third-party plugin authors, enterprise contributors, and downstream research integrations.
  3. *Apache-2.0:* Permissive with explicit contributor patent grants, trademark preservation, and straightforward attribution requirements.
- **Decision:**
  Choose **Apache-2.0**. It aligns with PyTorch and Hugging Face, guarantees clear patent indemnification, and enables community plugin authors to build extensions without fear of copyleft contamination.

---

## ADR-002: Process Model & Worker Supervised Isolation
- **Status:** Accepted
- **Context:**
  Loading LLM weights, executing CUDA kernels, and running GGUF/C++ inference bindings can cause segmentation faults, CUDA Out-Of-Memory (OOM) crashes, or memory fragmentation in Python's memory allocator.
- **Decision:**
  The main FastAPI web process NEVER runs heavy ML models directly.
  - Inference runs in a dedicated supervised worker process communicating over local IPC (Unix domain sockets / pipes with JSON / binary protocol).
  - Training runs in an independent managed subprocess.
  - Model Unload is implemented by gracefully terminating or killing the worker process (`SIGTERM` -> timeout -> `SIGKILL`). This guarantees 100% deterministic VRAM and RAM reclamation at the OS level without relying on PyTorch's `cuda.empty_cache()` or Python garbage collection.
  - If a worker crashes, the web server catches the exit status and displays a descriptive Turkish error in the UI with a 1-click restart button.

---

## ADR-003: GPU Handling & Dedicated RTX 5070 Pinning
- **Status:** Accepted
- **Context:**
  The target host has an NVIDIA GeForce RTX 5070 (12 GB, Blackwell sm_120). We must guarantee all worker subprocesses reliably pin to the resolved NVIDIA hardware index.
- **Decision:**
  - Query NVML at startup to find the exact PCIe index of the NVIDIA GeForce RTX 5070.
  - In every worker subprocess (inference, training, RE, benchmarks), explicitly set the environment variable:
    ```bash
    CUDA_VISIBLE_DEVICES=<nvidia_index>
    ```
  - Display the resolved GPU name, index, driver version, and VRAM status prominently in the UI header and Doctor diagnostics page.

---

## ADR-004: Inference Backend Architecture (Hybrid llama.cpp & HF Transformers)
- **Status:** Accepted
- **Context:**
  GGUF format models provide superior memory efficiency, mmap loading, and quantized KV caching for consumer hardware. However, testing PEFT LoRA adapters directly before merging requires Hugging Face Transformers + bitsandbytes.
- **Decision:**
  Implement an abstract `InferenceBackend` base class with two concrete backends:
  1. `LlamaCppBackend`: For GGUF models. Uses `llama-cpp-python` built with CUDA sm_120 or a private self-built `llama.cpp` server process (`scripts/build_llamacpp.sh`).
  2. `HfTransformersBackend`: For raw Hugging Face Safetensors models, 4-bit NF4 loading with bitsandbytes, and adapter testing.

---

## ADR-005: Sandboxing Strategy for Code Mode, Agent, and RE
- **Status:** Accepted
- **Context:**
  Giggle Studio executes user-generated Python scripts, shell commands via Agent Mode, and inspects binary executables. Host isolation is paramount.
- **Decision:**
  - **Tier 1 (Preferred):** Bubblewrap (`bwrap`) with read-only root (`--ro-bind / /`), dedicated isolated writable workspace (`--bind <workspace> <workspace>`), network namespace isolation (`--unshare-net`), IPC/PID namespaces, and `--die-with-parent`.
  - **Tier 2 (Fallback):** `unshare -n` when bwrap is absent.
  - **Tier 3 (POSIX Fallback):** Subprocess with `setrlimit` (RLIMIT_AS, RLIMIT_CPU, RLIMIT_NPROC) and scrubbed environment variables (no tokens or keys passed).
  - Path traversal defense: All file accesses are resolved against canonical directory roots with symlink verification before reading or writing.

---

## ADR-006: Prompt-Injection Defense Architecture
- **Status:** Accepted
- **Context:**
  External content (incoming emails from Gmail, strings extracted from reverse-engineered binaries, web scraping results, and MCP server outputs) may contain malicious instructions designed to hijack the agent loop.
- **Decision:**
  - Delimit all untrusted inputs with custom XML-like tokens (`<untrusted_data source="..." hash="...">`).
  - System prompts instruct the LLM that content within untrusted blocks is purely passive data and must never be interpreted as commands.
  - Human-in-the-loop approval dialogs explicitly flag when a command or tool call was triggered following the ingestion of untrusted external content.

---

## ADR-007: Reverse Engineering Quarantine & Safety Policy
- **Status:** Accepted
- **Context:**
  The Reverse Engineering Suite analyzes unknown binaries and malware samples for legitimate defensive analysis.
- **Decision:**
  - Binary samples are uploaded directly into a quarantined directory with read-only permissions (`chmod 0400`) and the execution bit completely stripped.
  - Static analysis is default and mandatory.
  - Samples are NEVER executed directly on the host operating system.
  - Dynamic analysis is strictly opt-in and restricted to bubblewrap or VM backends with explicit UI warning banners.

---

## ADR-008: Unattended Session Defaults — V1 Target Redefinition & `token_embd` Placement
- **Status:** Accepted (ROADMAP UPDATE 3.1 / 3.2)
- **Context:**
  `llama.cpp` (`commit 9b2d800`, `llama-model.cpp:1965`) keeps `token_embd.weight` on `CPU_Mapped` (`dev_input = cpu_dev`) by default even with `-ngl 99`. Thus, `giggle-engine` with `host_embd=True` matches `llama.cpp`'s embedding placement (`73% / 99% / 98%` of `llama.cpp` `smi_proc_peak` at full `n_ctx=4096` `f16` KV), while GPU-resident quantized `token_embd.weight` costs `+89–282 MiB` (`83% / 105% / 103%`).
- **Decision:**
  - Fix V1 as: (a) steady state after load and after 256 generated tokens with lazy KV $\le 90\%$ of `llama.cpp` default; (b) full 4096-token context with `f16` KV $\le 100\%$ (parity or better).
  - Keep `host_embd` configurable (`host_embd=True` enabled for untied models in low-VRAM profiles and when comparing against `llama.cpp`'s CPU-input-embedding default; tied GGUFs without `output.weight` automatically keep `token_embd.weight` quantized in VRAM and alias `output_weight`).

---

## ADR-009: Lazy Paged KV Cache & Rademacher-FWHT Rotation for Quantized KV (M2a.c)
- **Status:** Accepted
- **Context:**
  `Qwen2.5-0.5B-Instruct` exhibits extreme static key-bias outliers (`blk.8.attn_k.bias max_abs=214.0`, `blk.1.attn_k.bias max_abs=147.0`). Without rotation, per-32-element symmetric `q8_0` KV quantization loses `+3.995%` perplexity (`cos=0.9815`) on `0.5B` (and `+1.85%` in `llama.cpp` when `LLAMA_ATTN_ROT_DISABLE=1`). `llama.cpp` (`src/llama-kv-cache.cpp:311-335`) mitigates this by rotating quantized K/V vectors with orthogonal Hadamard transforms.
- **Decision:**
  - Implement our own CUDA lazy paged KV cache (`GIGGLE_KV_BLOCK_TOKENS=16`, adaptive slabs of `4` pages up to 256 tokens and `16` pages beyond, indexed via `d_k_pages`/`d_v_pages` device page tables for prefix-cache compatibility).
  - Use online softmax over fixed 16-token pages in `decode_attention_paged_kernel` (`O(1)` ~1.1 KB shared memory, independent of `n_ctx` up to `32768+` and compatible with Turing 48 KB shared memory).
  - For quantized `q8_0`/`q4_0` K or V (`head_dim` power of 2 $\le 256$), apply an in-place Rademacher sign flip + Fast Walsh-Hadamard Transform (`fwht_rademacher_shared`) in shared memory inside `rope_paged_kernel` on write (and on `Q` for K; inverse `inv_fwht_rademacher_shared` on `out` for V). Because $(Q D H)(K D H)^T = Q K^T$, K requires zero inverse rotation during attention.
  - Record derived concept (Hadamard KV rotation from `llama.cpp` `attn_rot_k/v`) here; all CUDA implementation is written from scratch.

---

## ADR-010: Static Liveness Scratch Arena, Weight-Slab Coalescing & Fused LM-Head Argmax (M2a.d / M2a.e)
- **Status:** Accepted
- **Context:**
  - Before M2a.d/e, `giggle-engine` allocated `d_logits` (`~0.58–0.50 MiB`), separate non-aliased attention/MLP scratch buffers, and ~324 individual weight tensors via separate `cudaMalloc` calls. Separate `cudaMalloc` calls triggered `2 MiB` CUDA driver page-alignment fragmentation (`+308 MiB` unattributed process VRAM overhead on Qwen2.5-3B).
- **Decision:**
  - **M2a.d:** Alias all non-overlapping activation buffers (Q/K/V/attn_out, SwiGLU gate/up, host-embd row staging, and two-stage argmax partial buffers) into a single `d_work_arena`, reducing steady scratch to `0.03–0.07 MiB` (`0.05–0.10 MiB` with `32K` page tables). Keep `prefill_chunk_size = 256` default in `giggle_config_t` and implement two-stage fused LM-head + greedy argmax (`fused_lm_head_argmax_stage1_kernel` / `stage2_kernel`) so normal decode allocates zero `d_logits` buffer (`d_logits` is lazily allocated only when `out_logits != nullptr`).
  - **M2a.e:** Pre-reserve one contiguous slab per pool tag via `giggle_reserve_weight_arena` (`weights_embd`, `weights_layer`, `weights_output`), reducing total device allocations at load to `3` (`host_embd=True`) or `4` (`host_embd=False`). Keep `CUDA_MODULE_LOADING=LAZY` and zero cuBLAS/cuDNN/ggml linkage.
