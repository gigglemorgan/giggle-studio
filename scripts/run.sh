#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"

# Load non-interactive CUDA toolchain environment if unset
if [ -z "${NVCC_CCBIN:-}" ] || [ -z "${CUDA_HOME:-}" ]; then
    if [ -f "${HOME}/.giggle-env.sh" ]; then
        # shellcheck disable=SC1091
        source "${HOME}/.giggle-env.sh"
    fi
fi

if [ ! -d "${PROJECT_ROOT}/.venv" ]; then
    echo "[ERROR] .venv not found. Run ./scripts/setup.sh first." >&2
    if [ -f /etc/os-release ]; then
        # shellcheck disable=SC1091
        . /etc/os-release
        case "${ID:-}:${ID_LIKE:-}" in
            *cachyos*|*arch*) echo "[HINT] On CachyOS/Arch: ensure uv, cuda, bubblewrap are installed, then run ./scripts/setup.sh" >&2 ;;
            *ubuntu*|*debian*|*pop*) echo "[HINT] On Ubuntu/Debian/Pop!_OS: ensure python3.12-venv, bubblewrap are installed, then run ./scripts/setup.sh" >&2 ;;
            *fedora*|*rhel*) echo "[HINT] On Fedora: ensure python3.12, bubblewrap are installed, then run ./scripts/setup.sh" >&2 ;;
        esac
    fi
    exit 1
fi

# shellcheck disable=SC1091
source "${PROJECT_ROOT}/.venv/bin/activate"
export PYTHONPATH="${PROJECT_ROOT}/backend:${PYTHONPATH:-}"

echo "🚀 Starting Giggle Studio..."
exec "${PROJECT_ROOT}/.venv/bin/python" -m giggle_studio.cli run
