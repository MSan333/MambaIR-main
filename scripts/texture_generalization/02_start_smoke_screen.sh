#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
GPU_IDS="${1:-${DEFAULT_GPUS}}"
require_two_gpus "${GPU_IDS}"
LOG_FILE="${LOG_DIR}/smoke_$(date +%Y%m%d_%H%M%S).log"
launch_screen "${SMOKE_SESSION}" "${GPU_IDS}" "${LOG_FILE}" \
  "${TORCHRUN_BIN}" --nproc_per_node=2 --master_port=29513 \
  basicsr/train.py --launcher pytorch -opt "${SMOKE_CONFIG}"
echo "2-GPU smoke started: ${SMOKE_SESSION}, GPUs ${GPU_IDS}, ${LOG_FILE}"
