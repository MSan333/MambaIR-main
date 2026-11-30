#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
GPU_ID="${1:-${DEFAULT_GPU}}"
STATE="${PROJECT_ROOT}/experiments/TextureGeneralizationMambaIR_lightSR_x4/training_states/latest.state"
[[ -f "${STATE}" ]] || { echo "ERROR: missing ${STATE}" >&2; exit 1; }
LOG_FILE="${LOG_DIR}/resume_$(date +%Y%m%d_%H%M%S).log"
launch_screen "${FULL_SESSION}" "${GPU_ID}" "${LOG_FILE}" \
  "${PYTHON_BIN}" basicsr/train.py -opt "${TRAIN_CONFIG}" --auto_resume
echo "Full training resumed: ${FULL_SESSION}, GPU ${GPU_ID}, ${LOG_FILE}"
