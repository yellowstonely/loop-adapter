#!/usr/bin/env bash
# Bridges-only arm: Stage 1b data and settings, but no core or coda LoRA. Only the entry blocks and
# gates train, so T = 1 is exactly the stock model and stock is this arm's 1-pass control.
# Titus found the layer LoRAs took ~98% of the gradient and kept the gates shut; this tests that here.
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
TEACHER=${TEACHER:-Qwen/Qwen3-4B}
CORE=${CORE:-10-18}
SEEDS=${SEEDS:-"0 1 2"}
TRAIN_ARGS=${TRAIN_ARGS:-}
TAG=$(basename "$MODEL"); TTAG=$(basename "$TEACHER")
DATA=data/$TTAG-hard-for-$TAG.jsonl
OUT=runs/$TAG-bridges
mkdir -p $OUT
for SEED in $SEEDS; do
  python -m loop_adapter.train --model "$MODEL" --data $DATA --core $CORE --seed $SEED --lam-kl 0 --no-lora \
    $TRAIN_ARGS --out $OUT/loop-s$SEED
  for BENCH in gsm8k math500; do
    for T in 2 3; do
      python -m loop_adapter.evaluate --model "$MODEL" --bench $BENCH --T $T --max-new-tokens 2048 \
        --adapter $OUT/loop-s$SEED/final --out $OUT/eval/$BENCH/loop-T$T-s$SEED
    done
  done
done
