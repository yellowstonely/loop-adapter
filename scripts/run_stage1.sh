#!/usr/bin/env bash
# Stage 1: Qwen3-1.7B, one seed, every arm. About a day on one 16 GB GPU (estimate).
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
CORE=${CORE:-10-18}          # 8 of 28 layers, middle third
SEED=${SEED:-0}
TRAIN_ARGS=${TRAIN_ARGS:-}      # e.g. "--batch-size 1 --grad-accum 16" on a 16 GB GPU
TAG=$(basename "$MODEL")
mkdir -p data runs

[ -f data/$TAG.jsonl ] || python scripts/gen_traces.py --model "$MODEL" --out data/$TAG.jsonl

python -m loop_adapter.train --model "$MODEL" --data data/$TAG.jsonl --core $CORE --seed $SEED $TRAIN_ARGS \
  --out runs/$TAG/loop-s$SEED
python -m loop_adapter.train --model "$MODEL" --data data/$TAG.jsonl --core $CORE --seed $SEED $TRAIN_ARGS --control \
  --out runs/$TAG/control-s$SEED

for BENCH in gsm8k math500; do
  python -m loop_adapter.evaluate --model "$MODEL" --bench $BENCH --T 1 --out runs/$TAG/eval/$BENCH/stock
  python -m loop_adapter.evaluate --model "$MODEL" --bench $BENCH --T 1 --max-new-tokens 2048 \
    --out runs/$TAG/eval/$BENCH/stock-2048
  python -m loop_adapter.evaluate --model "$MODEL" --bench $BENCH --T 1 \
    --adapter runs/$TAG/control-s$SEED/final --out runs/$TAG/eval/$BENCH/control-s$SEED
  for T in 2 3; do
    python -m loop_adapter.evaluate --model "$MODEL" --bench $BENCH --T $T \
      --adapter runs/$TAG/loop-s$SEED/final --out runs/$TAG/eval/$BENCH/loop-T$T-s$SEED
  done
done
