#!/usr/bin/env bash
# Stage 1b: the same student and core as Stage 1, but with something to learn.
#   - data: a teacher's correct solutions to the problems the student found hard
#   - no KL toward the stock model (it pulled the adapter back to stock in Stage 1)
#   - MATH-500 at 2,048 new tokens so the cap does not hide differences
# The 1-pass control trains on the same data, so a teacher effect shows in both arms.
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
TEACHER=${TEACHER:-Qwen/Qwen3-4B}
CORE=${CORE:-10-18}
SEED=${SEED:-0}
TRAIN_ARGS=${TRAIN_ARGS:-}
GEN_PY=${GEN_PY:-python}        # a Python with vLLM, if it lives in another venv
TAG=$(basename "$MODEL")
TTAG=$(basename "$TEACHER")
OUT=runs/$TAG-1b
mkdir -p data $OUT

[ -f data/$TAG.jsonl ] || $GEN_PY scripts/gen_traces.py --model "$MODEL" --out data/$TAG.jsonl
[ -f data/$TTAG-hard-for-$TAG.jsonl ] || $GEN_PY scripts/gen_traces.py --model "$TEACHER" \
  --hard-for data/$TAG.jsonl --max-pass 0.75 --max-tokens 1536 --out data/$TTAG-hard-for-$TAG.jsonl

DATA=data/$TTAG-hard-for-$TAG.jsonl
python -m loop_adapter.train --model "$MODEL" --data $DATA --core $CORE --seed $SEED --lam-kl 0 $TRAIN_ARGS \
  --out $OUT/loop-s$SEED
python -m loop_adapter.train --model "$MODEL" --data $DATA --core $CORE --seed $SEED --lam-kl 0 $TRAIN_ARGS \
  --control --out $OUT/control-s$SEED

for BENCH in gsm8k math500; do
  [ -f $OUT/eval/$BENCH/stock-2048/summary.json ] || \
  python -m loop_adapter.evaluate --model "$MODEL" --bench $BENCH --T 1 --max-new-tokens 2048 \
    --out $OUT/eval/$BENCH/stock-2048   # the stock eval does not depend on the seed
  python -m loop_adapter.evaluate --model "$MODEL" --bench $BENCH --T 1 --max-new-tokens 2048 \
    --adapter $OUT/control-s$SEED/final --out $OUT/eval/$BENCH/control-s$SEED
  for T in 2 3; do
    python -m loop_adapter.evaluate --model "$MODEL" --bench $BENCH --T $T --max-new-tokens 2048 \
      --adapter $OUT/loop-s$SEED/final --out $OUT/eval/$BENCH/loop-T$T-s$SEED
  done
done
