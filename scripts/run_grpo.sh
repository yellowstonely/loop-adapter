#!/usr/bin/env bash
# GRPO on top of the Stage 1b SFT adapters, for both arms, then the same evals as Stage 1b.
# Prompts: problems the student solved on some but not all of its 4 samples in Stage 1,
# so most groups mix right and wrong answers and carry a learning signal.
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
SEED=${SEED:-0}
STEPS=${STEPS:-150}
GRPO_ARGS=${GRPO_ARGS:-}
TAG=$(basename "$MODEL")
SFT=runs/$TAG-1b
OUT=runs/$TAG-grpo
mkdir -p $OUT

python - <<PY
import json
rows = [json.loads(l) for l in open("data/$TAG.jsonl") if l.strip()]
mixed = [r for r in rows if 0 < r["pass_k"] < 1]
with open("data/$TAG-mixed.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in mixed)
print(json.dumps({"mixed_problems": len(mixed)}))
PY

for ARM in loop control; do
  python -m loop_adapter.grpo --model "$MODEL" --adapter $SFT/$ARM-s$SEED/final --problems data/$TAG-mixed.jsonl \
    --steps $STEPS --seed $SEED $GRPO_ARGS --out $OUT/$ARM-s$SEED
done

for BENCH in gsm8k math500; do
  python -m loop_adapter.evaluate --model "$MODEL" --bench $BENCH --T 1 --max-new-tokens 2048 \
    --adapter $OUT/control-s$SEED/final --out $OUT/eval/$BENCH/control-s$SEED
  for T in 2 3; do
    python -m loop_adapter.evaluate --model "$MODEL" --bench $BENCH --T $T --max-new-tokens 2048 \
      --adapter $OUT/loop-s$SEED/final --out $OUT/eval/$BENCH/loop-T$T-s$SEED
  done
done
