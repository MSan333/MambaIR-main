#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

require_runtime
GPU_ID="$(select_gpu "${1:-}")"
LOG_FILE="${LOG_DIR}/resume_$(date +%Y%m%d_%H%M%S).log"
STATE_DIR="${PROJECT_ROOT}/experiments/GFTWMambaIR_lightSR_x4/training_states"

if [[ ! -d "${STATE_DIR}" ]] || ! find "${STATE_DIR}" -maxdepth 1 -name '*.state' -print -quit | grep -q .; then
  echo "ERROR: no training state found under ${STATE_DIR}" >&2
  exit 1
fi

launch_screen "${FULL_SESSION}" "${GPU_ID}" "${LOG_FILE}" \
  "${PYTHON_BIN}" basicsr/train.py -opt "${TRAIN_CONFIG}" --auto_resume

echo "Resumed in screen session: ${FULL_SESSION}"
echo "Log: ${LOG_FILE}"
