#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

MODE="${1:-}"
GPU_ID="$(select_gpu "${2:-}")"
case "${MODE}" in
  baseline)
    EXP_NAME="GFTW_A0_baseline_x4"
    FDSR=0.0; FTG=false; LRWB=false ;;
  fdsr)
    EXP_NAME="GFTW_A1_FDSR_x4"
    FDSR=0.25; FTG=false; LRWB=false ;;
  ftg)
    EXP_NAME="GFTW_A2_FTG_x4"
    FDSR=0.0; FTG=true; LRWB=false ;;
  lrwb)
    EXP_NAME="GFTW_A3_LRWB_x4"
    FDSR=0.0; FTG=false; LRWB=true ;;
  full)
    EXP_NAME="GFTWMambaIR_lightSR_x4"
    FDSR=0.25; FTG=true; LRWB=true ;;
  *)
    echo "Usage: $0 {baseline|fdsr|ftg|lrwb|full} [gpu_id]" >&2
    exit 2 ;;
esac

SESSION="gftw_${MODE}_x4"
LOG_FILE="${LOG_DIR}/${MODE}_$(date +%Y%m%d_%H%M%S).log"
launch_screen "${SESSION}" "${GPU_ID}" "${LOG_FILE}" \
  "${PYTHON_BIN}" basicsr/train.py -opt "${TRAIN_CONFIG}" --force_yml \
  "name=${EXP_NAME}" \
  "datasets:train:frequency_style_aug:probability=${FDSR}" \
  "network_g:use_ftg=${FTG}" \
  "network_g:use_lrwb=${LRWB}"

echo "Ablation ${MODE} started in ${SESSION} on physical GPU ${GPU_ID}"
echo "Log: ${LOG_FILE}"
