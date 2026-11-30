#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
cd "${PROJECT_ROOT}"
require_runtime
echo "project=${PROJECT_ROOT}"
echo "branch=$(git branch --show-current)"
echo "commit=$(git rev-parse --short HEAD)"
echo "python=${PYTHON_BIN}"
"${PYTHON_BIN}" - <<'PY'
import torch, swanlab
print(f'torch={torch.__version__} cuda={torch.version.cuda}')
print(f'cuda_available={torch.cuda.is_available()}')
print(f'swanlab={getattr(swanlab, "__version__", "unknown")}')
PY
show_gpu
