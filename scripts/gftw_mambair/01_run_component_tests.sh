#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

GPU_ID="$(select_gpu "${1:-}")"
cd "${PROJECT_ROOT}"
echo "Running component tests on physical GPU ${GPU_ID}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONPATH=. "${PYTHON_BIN}" tests/test_gftw_components.py
