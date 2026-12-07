#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -z "${NVCC_CCBIN:-}" ] || [ -z "${CUDA_HOME:-}" ]; then
    if [ -f "${HOME}/.giggle-env.sh" ]; then
        # shellcheck disable=SC1091
        source "${HOME}/.giggle-env.sh"
    fi
fi

# Guard available host RAM before compiling
MEM_LINE="$(free -h | awk '/^Mem:/ {print $0}')"
echo "[BUILD] ${MEM_LINE}"
AVAIL_KB="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
if [ "${AVAIL_KB}" -lt $((4 * 1024 * 1024)) ]; then
    echo "[ERROR] MemAvailable < 4 GiB. Refusing to compile llama.cpp." >&2
    exit 1
fi

BUILD_DIR="${PROJECT_ROOT}/data/third_party/llama.cpp"
INSTALL_DIR="${PROJECT_ROOT}/data/bin/llamacpp"
LOG_DIR="${PROJECT_ROOT}/data/logs"
mkdir -p "${PROJECT_ROOT}/data/third_party" "${INSTALL_DIR}" "${LOG_DIR}"

echo "=========================================================="
echo "      Building llama.cpp from source for Blackwell sm_120"
echo "=========================================================="

if [ ! -d "${BUILD_DIR}/.git" ]; then
    echo "Cloning llama.cpp repository into ${BUILD_DIR}..."
    git clone --depth 1 https://github.com/ggerganov/llama.cpp.git "${BUILD_DIR}"
else
    echo "Using existing llama.cpp checkout at ${BUILD_DIR}"
fi

cd "${BUILD_DIR}"
COMMIT_HASH="$(git rev-parse --short HEAD)"
mkdir -p build && cd build

CMAKE_FLAGS=(
    -DGGML_CUDA=ON
    -DCMAKE_CUDA_ARCHITECTURES=120
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}"
)
if [ -n "${CUDA_HOME:-}" ] && [ -x "${CUDA_HOME}/bin/nvcc" ]; then
    CMAKE_FLAGS+=(-DCMAKE_CUDA_COMPILER="${CUDA_HOME}/bin/nvcc")
fi
if [ -n "${NVCC_CCBIN:-}" ]; then
    CMAKE_FLAGS+=(-DCMAKE_CUDA_HOST_COMPILER="${NVCC_CCBIN}")
fi

echo "Configuring CMake (${CMAKE_FLAGS[*]})..."
cmake .. "${CMAKE_FLAGS[@]}" > "${LOG_DIR}/llamacpp_cmake.log" 2>&1

echo "Building binaries (-j 2, nice -n 10) -> data/logs/llamacpp_build.log..."
nice -n 10 cmake --build . --config Release -j 2 > "${LOG_DIR}/llamacpp_build.log" 2>&1
cmake --install . > "${LOG_DIR}/llamacpp_install.log" 2>&1

{
    echo "commit=${COMMIT_HASH}"
    echo "date=$(date -Iseconds)"
    echo "cuda_home=${CUDA_HOME:-unset}"
    echo "nvcc_ccbin=${NVCC_CCBIN:-unset}"
    echo "cmake_flags=${CMAKE_FLAGS[*]}"
} > "${BUILD_DIR}/BUILD_INFO.txt"

echo "✅ llama.cpp (${COMMIT_HASH}) built successfully into ${BUILD_DIR}/build and ${INSTALL_DIR}"
