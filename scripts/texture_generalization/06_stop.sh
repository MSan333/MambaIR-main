#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
SESSION="${1:-${FULL_SESSION}}"
if ! screen_exists "${SESSION}"; then echo "No session: ${SESSION}"; exit 0; fi
screen -S "${SESSION}" -X stuff $'\003'
for _ in {1..20}; do
  screen_exists "${SESSION}" || { echo "Stopped ${SESSION}"; exit 0; }
  sleep 1
done
echo "ERROR: ${SESSION} did not stop in 20 seconds" >&2
exit 1
