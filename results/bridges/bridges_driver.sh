#!/usr/bin/env bash
# Bridges-only ablation (scripts/run_bridges.sh), queued behind the laptop's other GPU units.
set -euo pipefail
cd /home/frank/repo/loop-adapter
echo "queued $(date -Is)"
AHEAD="eval-runs decision-runs h23-serving-fix6-10 inference-sglang"
while true; do
  busy=0
  for u in $AHEAD; do
    case "$(systemctl --user is-active $u 2>/dev/null)" in active|activating|reloading|deactivating) busy=1;; esac
  done
  [ $busy = 0 ] && break
  sleep 300
done
echo "start $(date -Is)"
source /home/frank/loop-venv/bin/activate
export PYTHONUNBUFFERED=1 TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GRPO=0 SEEDS="0 1 2" MODEL=Qwen/Qwen3-1.7B TEACHER=Qwen/Qwen3-4B CORE=10-18 TRAIN_ARGS="--batch-size 1 --grad-accum 16" \
  flock /tmp/gpu.lock bash scripts/run_bridges.sh
echo "all done $(date -Is)"
