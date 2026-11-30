#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
GPU_ID="${1:-${DEFAULT_GPU}}"
LOG_FILE="${LOG_DIR}/smoke_$(date +%Y%m%d_%H%M%S).log"
launch_screen "${SMOKE_SESSION}" "${GPU_ID}" "${LOG_FILE}" \
  "${PYTHON_BIN}" basicsr/train.py -opt "${SMOKE_CONFIG}"
echo "Smoke training started: ${SMOKE_SESSION}, GPU ${GPU_ID}, ${LOG_FILE}"
