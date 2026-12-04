#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
GPU_ID="${1:-0}"
SESSION="texture_gen_v3_smoke"
LOG_FILE="${LOG_DIR}/smoke_$(date +%Y%m%d_%H%M%S).log"
launch_screen "${SESSION}" "${GPU_ID}" "${LOG_FILE}" \
  "${PYTHON_BIN}" basicsr/train.py -opt "${SMOKE_CONFIG}"
echo "v3 smoke started: screen=${SESSION} gpu=${GPU_ID} log=${LOG_FILE}"

