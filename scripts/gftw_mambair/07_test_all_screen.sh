#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

GPU_ID="$(select_gpu "${1:-}")"
SESSION="gftw_test_x4"
LOG_FILE="${LOG_DIR}/test_all_$(date +%Y%m%d_%H%M%S).log"
CHECKPOINT="${PROJECT_ROOT}/experiments/GFTWMambaIR_lightSR_x4/models/net_g_best.pth"

if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "ERROR: best checkpoint not found: ${CHECKPOINT}" >&2
  exit 1
fi

launch_screen "${SESSION}" "${GPU_ID}" "${LOG_FILE}" \
  "${PYTHON_BIN}" basicsr/test.py -opt "${TEST_CONFIG}"
echo "Testing started in screen session ${SESSION}"
echo "Log: ${LOG_FILE}"
