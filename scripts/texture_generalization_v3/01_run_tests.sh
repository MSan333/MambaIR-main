#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
GPU_ID="${1:-0}"
cd "${PROJECT_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONPATH=. "${PYTHON_BIN}" -m pytest -q \
  tests/test_v3_scan_routing.py \
  tests/test_v3_hfrc.py \
  tests/test_v3_texture_self_similarity_loss.py
CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONPATH=. "${PYTHON_BIN}" \
  tests/test_texture_generalization_components.py

