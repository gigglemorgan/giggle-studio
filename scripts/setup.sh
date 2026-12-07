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

detect_distro_family() {
    if [ -f /etc/os-release ]; then
        # shellcheck disable=SC1091
        . /etc/os-release
        case "${ID:-}:${ID_LIKE:-}" in
            *cachyos*|*arch*) echo "arch" ;;
            *ubuntu*|*debian*|*pop*) echo "debian" ;;
            *fedora*|*rhel*|*centos*) echo "fedora" ;;
            *) echo "unknown" ;;
        esac
    else
        echo "unknown"
    fi
}

print_pkg_hints() {
    local family="$1"
    echo "[HINT] Required system packages (install manually with your package manager):"
    case "$family" in
        arch)
            echo "  sudo pacman -S --needed base-devel cmake ninja cuda bubblewrap util-linux uv nodejs npm"
            ;;
        debian)
            echo "  sudo apt update && sudo apt install -y build-essential cmake ninja-build bubblewrap util-linux nodejs npm"
            ;;
        fedora)
            echo "  sudo dnf install -y @development-tools cmake ninja-build bubblewrap util-linux nodejs npm"
            ;;
        *)
            echo "  Install: C/C++ compiler, cmake, ninja, CUDA toolkit >= 12.8, bubblewrap, util-linux, uv, python 3.12, nodejs LTS, npm"
            ;;
    esac
}

DISTRO_FAMILY="$(detect_distro_family)"

echo "=========================================================="
echo "          Giggle Studio - Setup Environment (${DISTRO_FAMILY})"
echo "=========================================================="

# 1. Check Python 3.12 via uv (preferred on CachyOS/Arch where system python is >= 3.13)
VENV_DIR="${PROJECT_ROOT}/.venv"
if command -v uv >/dev/null 2>&1; then
    PY_312_PATH="$(uv python find 3.12 2>/dev/null || true)"
    if [ -z "${PY_312_PATH}" ]; then
        echo "[WARN] Python 3.12 not found by uv. Run: uv python install 3.12"
        print_pkg_hints "${DISTRO_FAMILY}"
        exit 1
    fi
    echo "✓ Found Python 3.12 via uv: ${PY_312_PATH}"
    if [ ! -d "${VENV_DIR}" ]; then
        echo "📦 Creating .venv with uv venv --python 3.12..."
        uv venv --python 3.12 "${VENV_DIR}"
    fi
else
    PYTHON_BIN=""
    for cand in python3.12 python3.11 python3; do
        if command -v "${cand}" >/dev/null 2>&1; then
            ver="$("${cand}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
            if [ "${ver}" = "3.11" ] || [ "${ver}" = "3.12" ]; then
                PYTHON_BIN="${cand}"
                break
            fi
        fi
    done
    if [ -z "${PYTHON_BIN}" ]; then
        echo "❌ Error: Python 3.11 or 3.12 (or uv) is required."
        print_pkg_hints "${DISTRO_FAMILY}"
        exit 1
    fi
    echo "✓ Found ${PYTHON_BIN}"
    if [ ! -d "${VENV_DIR}" ]; then
        echo "📦 Creating virtual environment at .venv..."
        "${PYTHON_BIN}" -m venv "${VENV_DIR}"
    fi
fi

# 2. Check optional sandbox & toolchain binaries (report hints only, never invoke sudo/pacman)
for tool in bwrap unshare cmake nvcc; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "[WARN] '${tool}' not found in PATH."
        print_pkg_hints "${DISTRO_FAMILY}"
    fi
done

# 3. Install backend dependencies
echo "📦 Installing backend packages in editable mode..."
if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${VENV_DIR}/bin/python" -e ".[dev]"
else
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
    pip install --upgrade pip setuptools wheel
    pip install -e ".[dev]"
fi

# 4. Initialize Data Directories & SQLite DB
echo "🔧 Running setup CLI..."
"${VENV_DIR}/bin/python" -m giggle_studio.cli setup

# 5. Frontend dependency installation & build
if [ -d "${PROJECT_ROOT}/frontend" ] && command -v npm >/dev/null 2>&1; then
    echo "📦 Installing frontend dependencies (Node $(node --version 2>/dev/null || echo unknown))..."
    cd "${PROJECT_ROOT}/frontend"
    npm install
    echo "🔨 Building frontend distribution..."
    npm run build
    cd "${PROJECT_ROOT}"
fi

echo "=========================================================="
echo "✅ Giggle Studio setup completed successfully!"
echo "Run 'scripts/run.sh' to start the application."
echo "=========================================================="
