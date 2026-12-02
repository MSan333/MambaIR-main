#!/usr/bin/env bash
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONDA_SH="/opt/miniconda3/etc/profile.d/conda.sh"
ENV_NAME="sr"
TRAIN_CONFIG="options/train/texture_generalization/train_TextureGeneralizationMambaIR_v2_1_lightSR_x4.yml"
SMOKE_CONFIG="options/train/texture_generalization/train_TextureGeneralizationMambaIR_v2_1_lightSR_x4_smoke.yml"
TEST_CONFIG="options/test/texture_generalization/test_TextureGeneralizationMambaIR_v2_1_lightSR_x4.yml"
FULL_SESSION="texture_gen_v2_1_full_x4"
SMOKE_SESSION="texture_gen_v2_1_smoke_x4"
LOG_DIR="${PROJECT_ROOT}/screen_logs/texture_generalization_v2_1"
DEFAULT_GPUS="1,3"
DEFAULT_TEST_GPU="1"

if [[ ! -f "${CONDA_SH}" ]]; then
  echo "ERROR: missing Conda initialization: ${CONDA_SH}" >&2
  exit 1
fi
set +u
# shellcheck disable=SC1090
source "${CONDA_SH}"
conda activate "${ENV_NAME}"
set -u
PYTHON_BIN="${CONDA_PREFIX}/bin/python"
TORCHRUN_BIN="${CONDA_PREFIX}/bin/torchrun"
mkdir -p "${LOG_DIR}"

screen_exists() { screen -ls 2>/dev/null | grep -Eq "[.]$1[[:space:]]"; }

show_gpu() {
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader
}

require_runtime() {
  command -v screen >/dev/null
  command -v nvidia-smi >/dev/null
  [[ -x "${TORCHRUN_BIN}" ]]
  PYTHONPATH="${PROJECT_ROOT}" "${PYTHON_BIN}" -c 'import torch, swanlab, basicsr' >/dev/null
}

require_two_gpus() {
  local gpu_ids="$1"
  [[ "${gpu_ids}" =~ ^[0-9]+,[0-9]+$ ]] || {
    echo "ERROR: expected two physical GPU ids such as 1,3; got ${gpu_ids}" >&2
    return 1
  }
}

launch_screen() {
  local session="$1" gpu="$2" log_file="$3"
  shift 3
  if screen_exists "${session}"; then
    echo "ERROR: screen session exists: ${session}" >&2
    return 1
  fi
  local quoted command
  printf -v quoted '%q ' "$@"
  printf -v command \
    'set -eo pipefail; set +u; source %q; conda activate %q; set -u; cd %q; export CUDA_VISIBLE_DEVICES=%q PYTHONPATH=.; %s 2>&1 | tee -a %q' \
    "${CONDA_SH}" "${ENV_NAME}" "${PROJECT_ROOT}" "${gpu}" "${quoted}" "${log_file}"
  screen -dmS "${session}" bash -lc "${command}"
  sleep 3
  if ! screen_exists "${session}"; then
    echo "ERROR: ${session} exited at startup" >&2
    tail -100 "${log_file}" 2>/dev/null || true
    return 1
  fi
  printf 'session=%s\ngpu=%s\nlog=%s\nstarted_at=%s\n' \
    "${session}" "${gpu}" "${log_file}" "$(date --iso-8601=seconds)" \
    > "${LOG_DIR}/${session}.meta"
}
