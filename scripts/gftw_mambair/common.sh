#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONDA_SH="/opt/miniconda3/etc/profile.d/conda.sh"
ENV_NAME="sr"
TRAIN_CONFIG="options/train/gftw_mambair/train_GFTWMambaIR_lightSR_x4.yml"
TEST_CONFIG="options/test/gftw_mambair/test_GFTWMambaIR_lightSR_x4.yml"
FULL_SESSION="gftw_full_x4"
LOG_DIR="${PROJECT_ROOT}/screen_logs/gftw_mambair"

if [[ ! -f "${CONDA_SH}" ]]; then
  echo "ERROR: Conda initialization script not found: ${CONDA_SH}" >&2
  exit 1
fi

# shellcheck disable=SC1090
set +u
source "${CONDA_SH}"
conda activate "${ENV_NAME}"
set -u
PYTHON_BIN="${CONDA_PREFIX}/bin/python"
mkdir -p "${LOG_DIR}"

screen_exists() {
  local session="$1"
  screen -ls 2>/dev/null | grep -Eq "[.]${session}[[:space:]]"
}

select_gpu() {
  local requested="${1:-}"
  if [[ -n "${requested}" ]]; then
    if ! [[ "${requested}" =~ ^[0-9]+$ ]]; then
      echo "ERROR: GPU id must be an integer, got: ${requested}" >&2
      return 1
    fi
    echo "${requested}"
    return 0
  fi

  # Prefer the card with the most free memory; break ties with lower utilization.
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader,nounits | awk -F',' '
      {
        for (i=1; i<=4; i++) gsub(/^[ \t]+|[ \t]+$/, "", $i)
        free=$3-$2
        score=free*100-$4
        if (NR==1 || score>best) {best=score; gpu=$1}
      }
      END {print gpu}'
}

show_gpu_table() {
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu \
    --format=csv,noheader
}

require_runtime() {
  command -v python >/dev/null
  command -v screen >/dev/null
  command -v nvidia-smi >/dev/null
  PYTHONPATH="${PROJECT_ROOT}" python -c 'import torch, swanlab, basicsr' >/dev/null
}

launch_screen() {
  local session="$1"
  local gpu="$2"
  local log_file="$3"
  shift 3
  local command=("$@")

  if screen_exists "${session}"; then
    echo "ERROR: screen session already exists: ${session}" >&2
    return 1
  fi

  local quoted_command
  printf -v quoted_command '%q ' "${command[@]}"
  local inner
  printf -v inner \
    'set -eo pipefail; set +u; source %q; conda activate %q; set -u; cd %q; export CUDA_VISIBLE_DEVICES=%q PYTHONPATH=.; %s 2>&1 | tee -a %q' \
    "${CONDA_SH}" "${ENV_NAME}" "${PROJECT_ROOT}" "${gpu}" \
    "${quoted_command}" "${log_file}"

  screen -dmS "${session}" bash -lc "${inner}"
  sleep 3
  if ! screen_exists "${session}"; then
    echo "ERROR: screen session exited during startup. Inspect ${log_file}" >&2
    tail -80 "${log_file}" 2>/dev/null || true
    return 1
  fi
  printf 'session=%s\ngpu=%s\nlog=%s\nstarted_at=%s\n' \
    "${session}" "${gpu}" "${log_file}" "$(date --iso-8601=seconds)" \
    > "${LOG_DIR}/${session}.meta"
}
