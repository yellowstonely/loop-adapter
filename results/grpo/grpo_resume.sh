#!/usr/bin/env bash
# Finish the GRPO evals after the T=3 OOM: skip arms that already have summary.json.
set -euo pipefail
cd /home/frank/repo/loop-adapter
source /home/frank/loop-venv/bin/activate
export PYTHONUNBUFFERED=1 TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=Qwen/Qwen3-1.7B; O=runs/Qwen3-1.7B-grpo
run() {  # out, args...
  local out=$1; shift
  [ -f $out/summary.json ] && return 0
  python -m loop_adapter.evaluate --model $M --max-new-tokens 2048 --out $out "$@"
}
echo "resume $(date -Is)"
flock /tmp/gpu.lock bash -c "$(declare -f run); M=$M O=$O; set -e
for B in gsm8k math500; do
  run \$O/eval/\$B/control-s0 --bench \$B --T 1 --adapter \$O/control-s0/final
  for T in 2 3; do run \$O/eval/\$B/loop-T\$T-s0 --bench \$B --T \$T --adapter \$O/loop-s0/final; done
done"
echo "all done $(date -Is)"
