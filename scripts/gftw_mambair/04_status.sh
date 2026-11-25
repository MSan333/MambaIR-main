#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

echo "--- screen sessions ---"
screen -ls 2>/dev/null || true
echo "--- training processes ---"
ps -eo pid,ppid,etimes,stat,args | grep '[b]asicsr/train.py' || true
echo "--- GPU status ---"
show_gpu_table

META="${LOG_DIR}/${FULL_SESSION}.meta"
if [[ -f "${META}" ]]; then
  echo "--- full run metadata ---"
  cat "${META}"
  LOG_FILE="$(awk -F= '$1=="log" {print substr($0,5)}' "${META}")"
  if [[ -f "${LOG_FILE}" ]]; then
    echo "--- latest full log ---"
    tail -40 "${LOG_FILE}"
  fi
fi
