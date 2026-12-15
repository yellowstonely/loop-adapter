#!/usr/bin/env bash
# Seeds 1 and 2: Stage 1b then GRPO for each (scripts/run_seeds.sh), under the shared GPU lock.
set -euo pipefail
cd /home/frank/repo/loop-adapter
echo "start $(date -Is)"
source /home/frank/loop-venv/bin/activate
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1 TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SEEDS="1 2" MODEL=Qwen/Qwen3-1.7B TEACHER=Qwen/Qwen3-4B CORE=10-18 TRAIN_ARGS="--batch-size 1 --grad-accum 16" \
  GEN_PY="env PYTHONPATH=/home/frank/repo/loop-adapter /home/frank/vllm-venv/bin/python" \
  flock /tmp/gpu.lock bash scripts/run_seeds.sh
echo "all done $(date -Is)"
