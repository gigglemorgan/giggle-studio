#!/usr/bin/env bash
# scripts/gpu_run.sh
# Wraps GPU benchmarks and tests with flock /tmp/giggle-gpu.lock and scripts/memguard.py.
# Ensures one GPU job at a time, sources toolchain env, checks GPU & RAM idle state.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOCKFILE="/tmp/giggle-gpu.lock"

# Source ~/.giggle-env.sh if NVCC_CCBIN or CUDA_HOME are unset (never rely on interactive shell config)
if [ -z "${NVCC_CCBIN:-}" ] || [ -z "${CUDA_HOME:-}" ]; then
    if [ -f "${HOME}/.giggle-env.sh" ]; then
        # shellcheck disable=SC1091
        source "${HOME}/.giggle-env.sh"
    fi
fi

# Fallback CUDA Toolkit discovery
if [ -z "${CUDA_HOME:-}" ]; then
    if [ -d "/opt/cuda" ]; then
        export CUDA_HOME="/opt/cuda"
    elif [ -d "/usr/local/cuda-13.0" ]; then
        export CUDA_HOME="/usr/local/cuda-13.0"
    elif [ -d "/usr/local/cuda" ]; then
        export CUDA_HOME="/usr/local/cuda"
    fi
fi

if [ -n "${CUDA_HOME:-}" ] && [ -d "${CUDA_HOME}/bin" ]; then
    case ":${PATH}:" in
        *":${CUDA_HOME}/bin:"*) ;;
        *) export PATH="${CUDA_HOME}/bin:${PATH}" ;;
    esac
    if [ -d "${CUDA_HOME}/lib64" ]; then
        export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
    elif [ -d "${CUDA_HOME}/lib" ]; then
        export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"
    fi
fi

if [ -n "${NVCC_CCBIN:-}" ] && [ -z "${CUDAHOSTCXX:-}" ]; then
    export CUDAHOSTCXX="${NVCC_CCBIN}"
fi

# Resolve Python interpreter with psutil for memguard.py
if [ -x "${PROJECT_ROOT}/.venv/bin/python3" ]; then
    MEMGUARD_PYTHON="${PROJECT_ROOT}/.venv/bin/python3"
else
    MEMGUARD_PYTHON="python3"
fi

check_gpu_load() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        local retry_count=0
        while [ "$retry_count" -lt 6 ]; do
            local util
            util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo "0")

            # Check for unexpected heavy compute processes (excluding desktop compositors / Xwayland)
            local compute_procs
            compute_procs=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v -iE "cosmic|xwayland|kwin|hyprland|wayfire|sway|gnome-shell|--type=gpu-process" || true)
            if [ -n "$compute_procs" ]; then
                echo "[WARN] Active GPU compute process(es) detected: ${compute_procs}" >&2
            fi

            if [ -n "$util" ] && [ "$util" -gt 30 ]; then
                echo "[WARN] GPU utilization is elevated (${util}%). Waiting 5s for GPU to settle (attempt $((retry_count + 1))/6)..." >&2
                sleep 5
                retry_count=$((retry_count + 1))
            else
                break
            fi
        done

        local final_util
        final_util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo "0")
        if [ -n "$final_util" ] && [ "$final_util" -gt 45 ]; then
            echo "[ERROR] GPU utilization still too high (${final_util}%). Aborting benchmark to prevent contaminated numbers." >&2
            return 1
        fi
    fi
    return 0
}

check_ram_idle() {
    local mem_line
    mem_line=$(free -h | awk '/^Mem:/ {print $0}')
    echo "[GPU_RUN] ${mem_line}" >&2
    local avail_kb
    avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    local min_kb=$((4 * 1024 * 1024))
    if [ -n "$avail_kb" ] && [ "$avail_kb" -lt "$min_kb" ]; then
        echo "[ERROR] MemAvailable ($((avail_kb / 1024)) MiB) is below 4096 MiB safety floor. Refusing to start GPU job." >&2
        return 1
    fi
    return 0
}

# Re-entrant check: if already holding the GPU lock and memguard in parent, execute directly
if [ "${GIGGLE_GPU_LOCKED:-0}" = "1" ]; then
    exec "$@"
fi

(
    flock -x 200 || {
        echo "[ERROR] Failed to acquire lock on $LOCKFILE" >&2
        exit 1
    }
    check_gpu_load
    check_ram_idle
    export GIGGLE_GPU_LOCKED=1
    exec "${MEMGUARD_PYTHON}" "${SCRIPT_DIR}/memguard.py" -- "$@"
) 200>"$LOCKFILE"
