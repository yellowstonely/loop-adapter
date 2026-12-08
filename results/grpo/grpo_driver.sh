#!/usr/bin/env bash
# GRPO stage on the 4090: both arms 150 steps, then 2048-token evals. Holds the shared GPU lock.
set -euo pipefail
cd /home/frank/repo/loop-adapter
source /home/frank/loop-venv/bin/activate
export PYTHONUNBUFFERED=1 TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "start $(date -Is)"
flock /tmp/gpu.lock bash scripts/run_grpo.sh
echo "all done $(date -Is)"
