#!/usr/bin/env bash
# Repeat Stage 1b (teacher SFT) and GRPO for more seeds, to test whether the MATH-500 pass trend holds.
# Reuses the Stage 1 and teacher data and the seed-independent stock eval.
set -euo pipefail
SEEDS=${SEEDS:-"1 2"}
for S in $SEEDS; do
  SEED=$S bash scripts/run_stage1b.sh
  SEED=$S bash scripts/run_grpo.sh
done
