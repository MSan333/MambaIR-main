#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
GPUS="${1:-0,1}"
[[ "${GPUS}" =~ ^[0-9]+,[0-9]+$ ]] || { echo "Expected two GPU ids" >&2; exit 1; }
SOURCE_CHECKPOINT="/home/guoshuaile/pyproject/MambaIR-main-v2_1-ccfa/experiments/TextureGeneralizationMambaIR_v2_1_ccfa_lightSR_x4/models/net_g_best_445000.pth"
EXPECTED_SHA256="d6934a01d5b01e1be5250a257d16f6e3384af943e7ae9204a406ab8dfdbc5597"
[[ -f "${SOURCE_CHECKPOINT}" ]] || { echo "Missing v2.1 best: ${SOURCE_CHECKPOINT}" >&2; exit 1; }
ACTUAL_SHA256="$(sha256sum "${SOURCE_CHECKPOINT}" | awk '{print $1}')"
[[ "${ACTUAL_SHA256}" == "${EXPECTED_SHA256}" ]] || {
  echo "Unexpected v2.1 source checkpoint hash: ${ACTUAL_SHA256}" >&2
  exit 1
}
"${PYTHON_BIN}" -c \
  'import sys, torch; state = torch.load(sys.argv[1], map_location="cpu"); assert "params_ema" in state' \
  "${SOURCE_CHECKPOINT}"
if pgrep -u "$(id -u)" -f '[b]asicsr/train.py.*train_TextureGeneralizationMambaIR_v3_lightSR_x4.yml' >/dev/null; then
  echo "A v3 fine-tune process is already running" >&2
  exit 1
fi
SESSION="texture_gen_v3_finetune_x4"
LOG_FILE="${LOG_DIR}/finetune_$(date +%Y%m%d_%H%M%S).log"
PORT="$((29612 + RANDOM % 100))"
launch_screen "${SESSION}" "${GPUS}" "${LOG_FILE}" \
  "${TORCHRUN_BIN}" --nproc_per_node=2 --master_port="${PORT}" \
  basicsr/train.py --launcher pytorch -opt "${TRAIN_CONFIG}" --auto_resume
echo "v3 fine-tune started: screen=${SESSION} gpus=${GPUS} log=${LOG_FILE}"

