#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
GPUS="${1:-0,1}"
[[ "${GPUS}" =~ ^[0-9]+,[0-9]+$ ]] || { echo "Expected two GPU ids" >&2; exit 1; }
SOURCE_CHECKPOINT="/home/guoshuaile/pyproject/MambaIR-main-v2_1-ccfa/experiments/TextureGeneralizationMambaIR_v2_1_ccfa_lightSR_x4/models/net_g_best.pth"
[[ -f "${SOURCE_CHECKPOINT}" ]] || { echo "Missing v2.1 best: ${SOURCE_CHECKPOINT}" >&2; exit 1; }
SESSION="texture_gen_v3_finetune_x4"
LOG_FILE="${LOG_DIR}/finetune_$(date +%Y%m%d_%H%M%S).log"
PORT="$((29612 + RANDOM % 100))"
launch_screen "${SESSION}" "${GPUS}" "${LOG_FILE}" \
  "${TORCHRUN_BIN}" --nproc_per_node=2 --master_port="${PORT}" \
  basicsr/train.py --launcher pytorch -opt "${TRAIN_CONFIG}"
echo "v3 fine-tune started: screen=${SESSION} gpus=${GPUS} log=${LOG_FILE}"

