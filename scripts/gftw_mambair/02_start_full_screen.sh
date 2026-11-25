#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

require_runtime
GPU_ID="$(select_gpu "${1:-}")"
LOG_FILE="${LOG_DIR}/full_$(date +%Y%m%d_%H%M%S).log"

if pgrep -af 'basicsr/train.py.*train_GFTWMambaIR_lightSR_x4.yml' >/dev/null; then
  echo "ERROR: a full GFTW training process is already running." >&2
  pgrep -af 'basicsr/train.py.*train_GFTWMambaIR_lightSR_x4.yml' >&2
  exit 1
fi

echo "Starting full training from scratch on physical GPU ${GPU_ID}"
show_gpu_table
launch_screen "${FULL_SESSION}" "${GPU_ID}" "${LOG_FILE}" \
  "${PYTHON_BIN}" basicsr/train.py -opt "${TRAIN_CONFIG}"

echo "Started screen session: ${FULL_SESSION}"
echo "Attach: screen -r ${FULL_SESSION}"
echo "Log: ${LOG_FILE}"
