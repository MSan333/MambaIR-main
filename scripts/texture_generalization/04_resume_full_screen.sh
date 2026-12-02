#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
GPU_IDS="${1:-${DEFAULT_GPUS}}"
require_two_gpus "${GPU_IDS}"
STATE="${PROJECT_ROOT}/experiments/TextureGeneralizationMambaIR_v2_1_ccfa_lightSR_x4/training_states/latest.state"
[[ -f "${STATE}" ]] || { echo "ERROR: missing ${STATE}" >&2; exit 1; }
LOG_FILE="${LOG_DIR}/resume_$(date +%Y%m%d_%H%M%S).log"
launch_screen "${FULL_SESSION}" "${GPU_IDS}" "${LOG_FILE}" \
  "${TORCHRUN_BIN}" --nproc_per_node=2 --master_port=29512 \
  basicsr/train.py --launcher pytorch -opt "${TRAIN_CONFIG}" --auto_resume
echo "Full training resumed: ${FULL_SESSION}, GPUs ${GPU_IDS}, ${LOG_FILE}"
