#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

if ! screen_exists "${FULL_SESSION}"; then
  echo "No active screen session: ${FULL_SESSION}"
  exit 0
fi

echo "Sending Ctrl-C to ${FULL_SESSION}"
screen -S "${FULL_SESSION}" -X stuff $'\003'
for _ in {1..20}; do
  if ! screen_exists "${FULL_SESSION}"; then
    echo "Stopped ${FULL_SESSION}"
    exit 0
  fi
  sleep 1
done

echo "ERROR: session did not stop within 20 seconds; inspect it with screen -r ${FULL_SESSION}" >&2
exit 1
