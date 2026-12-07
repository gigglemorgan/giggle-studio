# Baseline Benchmark Report: `llama.cpp` on RTX 5070 (`sm_120`)

See the canonical, actively updated baseline report at [`docs/BASELINE.md`](../BASELINE.md) (`llama.cpp` source commit `9b2d800`, CMake flags `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release`) and raw datasets in `docs/benchmarks/m1b_comparison.{csv,json}` and `docs/benchmarks/m1b_vram_comparison.{csv,json}`.

*(Historical note: initial `M0` run on the previous OS install with `llama.cpp` commit `b019be0` / prebuilt `b11671` is archived in `docs/benchmarks/baseline_llama_cpp.csv`.)*
