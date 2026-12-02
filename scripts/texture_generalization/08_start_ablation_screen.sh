#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
MODE="${1:-}"; GPU_IDS="${2:-${DEFAULT_GPUS}}"
require_two_gpus "${GPU_IDS}"
case "${MODE}" in
  baseline) NAME=TG_A0_baseline_x4; TPFR=false; TC=false; HF=false ;;
  tpfr) NAME=TG_A1_TPFR_x4; TPFR=true; TC=false; HF=false ;;
  tc_lss) NAME=TG_A2_TC_LSS_x4; TPFR=false; TC=true; HF=false ;;
  ec_hfrc) NAME=TG_A3_EC_HFRC_x4; TPFR=false; TC=false; HF=true ;;
  full) NAME=TextureGeneralizationMambaIR_v2_1_ccfa_lightSR_x4; TPFR=true; TC=true; HF=true ;;
  *) echo "Usage: $0 {baseline|tpfr|tc_lss|ec_hfrc|full} [gpu]" >&2; exit 2 ;;
esac
SESSION="texture_gen_${MODE}_x4"
LOG_FILE="${LOG_DIR}/${MODE}_$(date +%Y%m%d_%H%M%S).log"
launch_screen "${SESSION}" "${GPU_IDS}" "${LOG_FILE}" \
  "${TORCHRUN_BIN}" --nproc_per_node=2 --master_port=29514 \
  basicsr/train.py --launcher pytorch -opt "${TRAIN_CONFIG}" --force_yml \
  "name=${NAME}" "datasets:train:tpfr:enabled=${TPFR}" \
  "network_g:use_tc_lss=${TC}" "network_g:use_ec_hfrc=${HF}"
echo "Ablation ${MODE} started: ${SESSION}, GPUs ${GPU_IDS}"
