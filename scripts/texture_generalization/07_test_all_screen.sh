#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
GPU_ID="${1:-${DEFAULT_TEST_GPU}}"
CHECKPOINT="${PROJECT_ROOT}/experiments/TextureGeneralizationMambaIR_v2_1_ccfa_lightSR_x4/models/net_g_best.pth"
[[ -f "${CHECKPOINT}" ]] || { echo "ERROR: missing ${CHECKPOINT}" >&2; exit 1; }
SESSION="texture_gen_test_x4"
LOG_FILE="${LOG_DIR}/test_all_$(date +%Y%m%d_%H%M%S).log"
launch_screen "${SESSION}" "${GPU_ID}" "${LOG_FILE}" \
  "${PYTHON_BIN}" basicsr/test.py -opt "${TEST_CONFIG}"
echo "Five-dataset test started: ${SESSION}, GPU ${GPU_ID}"
