# Giggle Studio & Giggle Engine Installation Guide

## Prerequisites (Linux x86_64)
- **OS:** Linux (kernel >= 5.15; developed on CachyOS / Arch Linux) with `bubblewrap` (`bwrap`) and `util-linux` (`unshare`)
- **Python:** 3.11 or 3.12 (`uv venv --python 3.12`)
- **C++ / CMake:** C++17 compiler (tested with GCC 16.2.1), CMake >= 3.18
- **NVIDIA GPU:** Turing `sm_75` or newer (RTX 20-series through RTX 50-series Blackwell; minimum 6–8 GB VRAM for 0.5B–3B quantized inference, 12 GB+ for 8B)

## NVIDIA Driver & CUDA Toolkit Compatibility Matrix

| CUDA Toolkit (`nvcc`) | Minimum NVIDIA Driver (Linux) | Supported Giggle Engine Target Flags | Status |
| :--- | :---: | :--- | :--- |
| **CUDA 13.x** (e.g. `13.5`) | **>= 580** | `75;80;86;89;90;100;120` | **Verified** on host (`CUDA 13.5.79`, Driver `620.85.02`) |
| **CUDA 12.8 – 12.9** | **>= 570** (`12.0+` base `>= 525`) | `75;80;86;89;90;100;120` | Compatible source APIs; **Not verified** on this host |
| **CUDA < 12.8** | Older driver | Lacks native Blackwell `sm_120` | Unsupported for `sm_120`; omit `120` from `GIGGLE_CUDA_ARCHS` |

Run diagnostics at any time to inspect the detected driver, toolkit, and GPU compute capability:
```bash
.venv/bin/python scripts/doctor.py
```

## Building `libgiggle_engine.so`

### Development Build (Recommended on 16 GB RAM Hosts)
Targets only the native GPU architecture (default `GIGGLE_CUDA_ARCHS=120`) and caps parallelism to stay within 16 GB RAM:
```bash
cmake -S engine -B engine/build -DGIGGLE_CUDA_ARCHS=120
nice -n 10 cmake --build engine/build --target giggle_engine -j 2
```

### Multi-Architecture Release Build (`sm_75` .. `sm_120` + lowest PTX)
Builds SASS for Turing through Blackwell plus `compute_75` PTX forward-compatibility:
```bash
cmake -S engine -B engine/build_all_arch -DGIGGLE_CUDA_ARCHS="75;80;86;89;90;100;120"
nice -n 10 cmake --build engine/build_all_arch --target giggle_engine -j 2
```
Always use `CUDA_MODULE_LOADING=LAZY` (automatically defaulted by `engine/python/giggle_engine.py`) so unused architecture images in the fatbin consume zero GPU VRAM.

## Verification & Selftest
Run the built-in portability selftest and print a JSON report suitable for bug reports:
```bash
.venv/bin/python -m engine.python.cli selftest --json
```
To emulate older architecture dispatch limits on newer GPUs:
```bash
GIGGLE_FORCE_PATH=sm75 .venv/bin/python -m engine.python.cli selftest
```
