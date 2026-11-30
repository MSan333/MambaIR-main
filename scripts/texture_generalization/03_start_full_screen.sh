#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
require_runtime
GPU_ID="${1:-${DEFAULT_GPU}}"
if pgrep -af 'basicsr/train.py.*train_TextureGeneralizationMambaIR_lightSR_x4.yml' >/dev/null; then
  echo "ERROR: full texture-generalization training already runs" >&2
  exit 1
fi
LOG_FILE="${LOG_DIR}/full_$(date +%Y%m%d_%H%M%S).log"
launch_screen "${FULL_SESSION}" "${GPU_ID}" "${LOG_FILE}" \
  "${PYTHON_BIN}" basicsr/train.py -opt "${TRAIN_CONFIG}"
echo "Full training started: ${FULL_SESSION}, GPU ${GPU_ID}, ${LOG_FILE}"
