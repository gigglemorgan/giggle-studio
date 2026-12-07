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

if [ -f "${PROJECT_ROOT}/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/.venv/bin/activate"
fi

export PYTHONPATH="${PROJECT_ROOT}/backend:${PYTHONPATH:-}"

echo "=========================================================="
echo "          Giggle Studio - Quality & Security Checks"
echo "=========================================================="

echo "🔍 1. Running Ruff (Linter & Formatter)..."
ruff check backend/
ruff format --check backend/

echo "🔍 2. Running Mypy (Type Checker)..."
mypy backend/app

echo "🔍 3. Running Pytest (Unit Tests)..."
pytest backend/tests/unit -v -m "not gpu"

if [ -d "${PROJECT_ROOT}/frontend/node_modules" ]; then
    echo "🔍 4. Checking Frontend (TypeScript Build & Vitest Unit Tests)..."
    cd "${PROJECT_ROOT}/frontend"
    npm run build
    npm test
    cd "${PROJECT_ROOT}"
fi

echo "=========================================================="
echo "✅ All checks passed successfully!"
echo "=========================================================="
