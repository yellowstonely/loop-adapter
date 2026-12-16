#!/usr/bin/env bash
# Bridges-only ablation: the Stage 1b loop arm with no core or coda LoRA (--lora-rank 0), so only the
# workspace entries and gates train. With no LoRA, T = 1 is the stock model, and the existing Stage 1b and
# GRPO arms (loop, control) are the comparison. Phase 1 runs SFT + evals for every seed, phase 2 GRPO + evals.
# Finished steps (final/ or summary.json present) are skipped, so the script can be rerun after a stop.
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
TEACHER=${TEACHER:-Qwen/Qwen3-4B}
CORE=${CORE:-10-18}
SEEDS=${SEEDS:-"0 1 2"}
TRAIN_ARGS=${TRAIN_ARGS:-}
GRPO_ARGS=${GRPO_ARGS:-}
GRPO=${GRPO:-1}               # 0: phase 1 only
TAG=$(basename "$MODEL")
DATA=data/$(basename "$TEACHER")-hard-for-$TAG.jsonl
SFT=runs/$TAG-1b
RL=runs/$TAG-grpo

evals() {  # adapter dir, eval root
  for BENCH in gsm8k math500; do
    for T in 2 3; do
      out=$2/$BENCH/bridges-T$T-s$S
      [ -f $out/summary.json ] || python -m loop_adapter.evaluate --model "$MODEL" --bench $BENCH --T $T \
        --max-new-tokens 2048 --adapter $1 --out $out
    done
  done
}

for S in $SEEDS; do
  [ -d $SFT/bridges-s$S/final ] || python -m loop_adapter.train --model "$MODEL" --data $DATA --core $CORE \
    --seed $S --lam-kl 0 --lora-rank 0 --no-coda-lora $TRAIN_ARGS --out $SFT/bridges-s$S
  evals $SFT/bridges-s$S/final $SFT/eval
done

[ "$GRPO" = 1 ] || exit 0
[ -f data/$TAG-mixed.jsonl ] || { echo "data/$TAG-mixed.jsonl missing: run scripts/run_grpo.sh once"; exit 1; }
for S in $SEEDS; do
  [ -d $RL/bridges-s$S/final ] || python -m loop_adapter.grpo --model "$MODEL" --adapter $SFT/bridges-s$S/final \
    --problems data/$TAG-mixed.jsonl --seed $S $GRPO_ARGS --out $RL/bridges-s$S
  evals $RL/bridges-s$S/final $RL/eval
done
