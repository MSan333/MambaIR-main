#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
require_runtime
GPU_IDS="${1:-${DEFAULT_GPUS}}"
require_two_gpus "${GPU_IDS}"
if pgrep -af 'basicsr/train.py.*train_TextureGeneralizationMambaIR_v2_1_lightSR_x4.yml' >/dev/null; then
  echo "ERROR: full texture-generalization training already runs" >&2
  exit 1
fi
LOG_FILE="${LOG_DIR}/full_$(date +%Y%m%d_%H%M%S).log"
launch_screen "${FULL_SESSION}" "${GPU_IDS}" "${LOG_FILE}" \
  "${TORCHRUN_BIN}" --nproc_per_node=2 --master_port=29512 \
  basicsr/train.py --launcher pytorch -opt "${TRAIN_CONFIG}"
echo "Full 2-GPU training started: ${FULL_SESSION}, GPUs ${GPU_IDS}, ${LOG_FILE}"
