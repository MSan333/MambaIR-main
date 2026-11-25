#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

cd "${PROJECT_ROOT}"
require_runtime

echo "project=${PROJECT_ROOT}"
echo "conda_env=${CONDA_DEFAULT_ENV:-unset}"
echo "python=$(command -v python)"
python - <<'PY'
import torch
import swanlab
print(f'torch={torch.__version__}')
print(f'cuda={torch.version.cuda}')
print(f'cuda_available={torch.cuda.is_available()}')
print(f'swanlab={getattr(swanlab, "__version__", "unknown")}')
PY
echo "screen=$(screen --version | head -1)"
echo "branch=$(git branch --show-current)"
echo "commit=$(git rev-parse --short HEAD)"
echo "train_config=${TRAIN_CONFIG}"
echo "--- GPU status ---"
show_gpu_table
