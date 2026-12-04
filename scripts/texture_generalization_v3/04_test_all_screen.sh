#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
GPU_ID="${1:-0}"
CHECKPOINT="${PROJECT_ROOT}/experiments/TextureGeneralizationMambaIR_v3_continuity_erf_selfsim_lightSR_x4/models/net_g_best.pth"
[[ -f "${CHECKPOINT}" ]] || { echo "Missing ${CHECKPOINT}" >&2; exit 1; }
SESSION="texture_gen_v3_test_x4"
LOG_FILE="${LOG_DIR}/test_all_$(date +%Y%m%d_%H%M%S).log"
launch_screen "${SESSION}" "${GPU_ID}" "${LOG_FILE}" \
  "${PYTHON_BIN}" basicsr/test.py -opt "${TEST_CONFIG}"
echo "v3 five-set test started: screen=${SESSION} gpu=${GPU_ID} log=${LOG_FILE}"

