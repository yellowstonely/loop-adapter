#!/usr/bin/env bash
# Finish Stage 1b evals after the T=3 OOM: skip arms that have summary.json; retry at batch 16 on failure.
set -uo pipefail
cd /home/frank/repo/loop-adapter
source /home/frank/loop-venv/bin/activate
export PYTHONUNBUFFERED=1
M=Qwen/Qwen3-1.7B; O=runs/Qwen3-1.7B-1b
run() {  # out, args...
  local out=$1; shift
  [ -f $out/summary.json ] && return 0
  python -m loop_adapter.evaluate --model $M --max-new-tokens 2048 --out $out "$@" \
    || { echo "retry $out at batch 16"; python -m loop_adapter.evaluate --model $M --max-new-tokens 2048 --batch-size 16 --out $out "$@"; }
}
echo "resume $(date -Is)"
for B in gsm8k math500; do
  run $O/eval/$B/stock-2048 --bench $B --T 1
  run $O/eval/$B/control-s0 --bench $B --T 1 --adapter $O/control-s0/final
  for T in 2 3; do run $O/eval/$B/loop-T$T-s0 --bench $B --T $T --adapter $O/loop-s0/final; done
done
echo "all done $(date -Is)"
