#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

if ! screen_exists "${FULL_SESSION}"; then
  echo "ERROR: screen session does not exist: ${FULL_SESSION}" >&2
  exit 1
fi
exec screen -r "${FULL_SESSION}"
