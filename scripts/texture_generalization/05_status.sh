#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
screen -ls 2>/dev/null || true
pgrep -af 'basicsr/(train|test).py' || true
show_gpu
for session in "${SMOKE_SESSION}" "${FULL_SESSION}"; do
  meta="${LOG_DIR}/${session}.meta"
  if [[ -f "${meta}" ]]; then
    echo "--- ${session} ---"
    sed -n '1,20p' "${meta}"
    log_file="$(awk -F= '$1=="log" {print substr($0,5)}' "${meta}")"
    [[ -f "${log_file}" ]] && tail -40 "${log_file}"
  fi
done
