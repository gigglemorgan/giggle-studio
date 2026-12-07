# Baseline Benchmark Report: `llama.cpp` on RTX 5070 (`sm_120`)

- **Last Updated:** 2026-12-07 22:47:39
- **GPU Hardware:** NVIDIA GeForce RTX 5070 12GB (Blackwell `sm_120`, cc 12.0, Driver `620.85.02`, CUDA `13.5`)
- **Primary Baseline Build:** `llama.cpp` built from source (`data/third_party/llama.cpp`, Commit: `9b2d800`)
- **CMake Build Flags:** `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=data/bin/llamacpp -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=$NVCC_CCBIN`
- **Benchmark Protocol:** Synchronized via `scripts/gpu_run.sh` (`flock` + `scripts/memguard.py`), `n_ctx=4096`, `runs=10`, `warmup=8`, `fa=auto`, `-ngl 99`. `llama_probe` uses CUDA backend greedy sampling (`cparams.samplers` + `llama_sampler_chain` with `llama_sampler_init_greedy()`); `tg256` times only the 256 single-token decode steps after prefill & sync.

## 1. Primary Baseline (`llama_probe`, C API Parity Harness)

| Model (`Q4_K_M`, `n_ctx=4096`) | Test | Prompt | Gen | Median t/s | StdDev | CV (%) | Min | Max | TTFT (ms) | Peak `cudaMemGetInfo` Delta | `nvidia-smi` Peak | Temp | SM Clock |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5-0.5b-instruct-q4_k_m.gguf** | `tg256` | 32 | 256 | **733.19** | 0.50 | **0.07%** | 732.20 | 733.70 | 3.29 | 775.1 MiB | 2,424 MiB | 46.9°C | 2,915 MHz |
| **qwen2.5-0.5b-instruct-q4_k_m.gguf** | `e2e_decode_256` | 32 | 256 | **729.27** | 2.66 | **0.37%** | 721.14 | 730.15 | 3.29 | 775.1 MiB | 2,424 MiB | 46.9°C | 2,915 MHz |
| **qwen2.5-0.5b-instruct-q4_k_m.gguf** | `pp512` | 512 | 0 | **50,835.26** | 364.28 | **0.72%** | 49,716.45 | 51,018.39 | - | 775.1 MiB | 2,424 MiB | 46.9°C | 2,915 MHz |
| **qwen2.5-3b-instruct-q4_k_m.gguf** | `tg256` | 32 | 256 | **264.39** | 7.24 | **2.74%** | 243.80 | 265.82 | 8.23 | 2,320.0 MiB | 3,955 MiB | 65.8°C | 2,934 MHz |
| **qwen2.5-3b-instruct-q4_k_m.gguf** | `e2e_decode_256` | 32 | 256 | **262.07** | 11.37 | 4.34% | 235.40 | 264.83 | 8.23 | 2,320.0 MiB | 3,955 MiB | 65.8°C | 2,934 MHz |
| **qwen2.5-3b-instruct-q4_k_m.gguf** | `pp512` | 512 | 0 | **12,441.88** | 600.89 | 4.83% | 11,078.50 | 12,498.98 | - | 2,320.0 MiB | 3,955 MiB | 65.8°C | 2,934 MHz |
| **Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf** | `tg256` | 32 | 256 | **120.00** | 1.27 | **1.06%** | 117.49 | 121.71 | 15.10 | 5,228.0 MiB | 6,863 MiB | 72.5°C | 2,911 MHz |
| **Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf** | `e2e_decode_256` | 32 | 256 | **120.28** | 2.42 | **2.01%** | 115.25 | 122.43 | 15.10 | 5,228.0 MiB | 6,863 MiB | 72.5°C | 2,911 MHz |
| **Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf** | `pp512` | 512 | 0 | **5,021.73** | 160.87 | 3.20% | 4,732.78 | 5,356.65 | - | 5,228.0 MiB | 6,863 MiB | 72.5°C | 2,911 MHz |

## 2. Official `llama-bench` CLI Cross-Check (`commit 9b2d800`, `-ngl 99 -fa auto -p 512,512,4096 -n 256 -r 10`)

| Model (`Q4_K_M`) | Test | Prompt | Gen | `n_ctx` | Median t/s | StdDev | CV (%) | Min | Max |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5-0.5b-instruct-q4_k_m.gguf** | `llama_bench_pp512` | 512 | 0 | 512 | **50,602.56** | 2,775.36 | 5.48% | 41,408.13 | 50,880.50 |
| **qwen2.5-0.5b-instruct-q4_k_m.gguf** | `llama_bench_pp4096` | 4096 | 0 | 4096 | **46,757.28** | 85.77 | **0.18%** | 46,663.67 | 46,955.52 |
| **qwen2.5-0.5b-instruct-q4_k_m.gguf** | `llama_bench_tg256` | 0 | 256 | 256 | **753.76** | 2.73 | **0.36%** | 745.52 | 754.33 |
| **qwen2.5-3b-instruct-q4_k_m.gguf** | `llama_bench_pp512` | 512 | 0 | 512 | **11,243.51** | 253.89 | **2.26%** | 10,441.67 | 11,313.43 |
| **qwen2.5-3b-instruct-q4_k_m.gguf** | `llama_bench_pp4096` | 4096 | 0 | 4096 | **10,740.77** | 212.61 | **1.98%** | 10,673.76 | 11,344.69 |
| **qwen2.5-3b-instruct-q4_k_m.gguf** | `llama_bench_tg256` | 0 | 256 | 256 | **242.19** | 4.52 | **1.87%** | 239.55 | 252.52 |
| **Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf** | `llama_bench_pp512` | 512 | 0 | 512 | **5,155.05** | 175.47 | 3.40% | 4,663.46 | 5,202.20 |
| **Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf** | `llama_bench_pp4096` | 4096 | 0 | 4096 | **4,921.67** | 76.79 | **1.56%** | 4,852.75 | 5,089.06 |
| **Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf** | `llama_bench_tg256` | 0 | 256 | 256 | **123.28** | 1.35 | **1.10%** | 121.84 | 125.76 |

*CV Investigation & Notes:*
- Earlier `llama_probe` runs exhibited 3.5%–6.3% CV because a bare greedy sampler caused per-token full-vocab D2H copies and `2.43 MB` `std::vector<llama_token_data>` `mmap`/`munmap` allocations, while `nvidia-smi` subprocess polling at 5 Hz added NVML contention. Switching to `cparams.samplers` CUDA backend greedy sampling + in-process NVML reduced `0.5B tg256` CV to **0.07%** (`733.19 tok/s`) and brought all pure decode (`tg256`) and `llama-bench pp4096` baselines below `3%` CV.
- Short unpinned-clock prefill bursts (`0.5B pp512` at ~10 ms, `3B pp512` at ~41 ms) still show occasional single-run desktop compositor/clock-ramp outliers (`3.2%–5.5%`).
- Superseded historical reference: `b019be0` / Hermes `b11671` (`ba3c05f71`) on the previous OS install (`docs/benchmarks/baseline_llama_cpp.csv`).
