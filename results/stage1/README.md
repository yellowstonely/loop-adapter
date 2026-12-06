# Stage 1: Qwen3-1.7B, core 10-18, seed 0

One RTX 4090 Laptop GPU (16 GB), 2026-12-06. `scripts/run_stage1.sh` with
`TRAIN_ARGS="--batch-size 1 --grad-accum 16"` (the default batch 2 × accum 8 peaked at 14.3 GB).
All other hyperparameters are the defaults.

- **Traces:** 14,967 GSM8K-train + MATH-train problems, k = 4. 13,026 solved (87%); 78% of samples were correct. 2 h 20 min.
- **Training:** 900 steps each, 12.0M adapter parameters, peak 10.6 GB, 45 min per arm.
- **Evaluation:** greedy, 1,024 new tokens unless stated otherwise.

## Accuracy

| bench | arm | accuracy | mean tokens | capped | relative compute |
|---|---|---|---|---|---|
| GSM8K (1319) | stock | 0.8294 | 302.9 | 8 | 302.9 |
| | stock, 2048 tokens | 0.8309 | 305.8 | 2 | 305.8 |
| | 1-pass control | 0.8347 | 301.2 | 12 | 301.2 |
| | loop T=2 | 0.8287 | 300.5 | 6 | 386.4 |
| | loop T=3 | 0.8370 | 300.8 | 10 | 472.7 |
| MATH-500 | stock | 0.6560 | 607.9 | 121 | 607.9 |
| | stock, 2048 tokens | **0.7260** | 765.6 | 47 | 765.6 |
| | 1-pass control | 0.6640 | 612.8 | 124 | 612.8 |
| | loop T=2 | 0.6420 | 613.7 | 129 | 789.0 |
| | loop T=3 | 0.6440 | 606.9 | 125 | 953.6 |

## Paired tests

The table counts problems the arm solves that the reference does not (+), and the reverse (−).
p is a two-sided exact sign test (McNemar).

| bench | comparison | + | − | p |
|---|---|---|---|---|
| GSM8K | loop T=2 vs control | 31 | 39 | 0.40 |
| GSM8K | loop T=3 vs control | 41 | 38 | 0.82 |
| GSM8K | control vs stock | 44 | 37 | 0.51 |
| MATH-500 | loop T=2 vs control | 12 | 23 | 0.09 |
| MATH-500 | loop T=3 vs control | 14 | 24 | 0.14 |
| MATH-500 | control vs stock | 26 | 22 | 0.67 |
| MATH-500 | stock 2048 vs stock | 35 | 0 | <0.001 |

## Training, last step and mean of the last 50 steps

| arm | ce | ce_stock | last-50 ce | last-50 ce_stock | gs1 | gs2 | gm1 | gm2 |
|---|---|---|---|---|---|---|---|---|
| loop | 0.0639 | 0.0725 | 0.0753 | 0.0844 | 0.0166 | 0.0130 | 0.0185 | 0.0125 |
| control | 0.0555 | 0.0632 | 0.0766 | 0.0858 | 0 | 0 | 0 | 0 |

## Reading

- **No loop effect at this scale.** Neither T = 2 nor T = 3 beats the 1-pass control on either bench. On MATH-500 both are slightly worse (−2 points, not significant).
- **The CE gain is the LoRA's, not the loop's.** Both arms cut response CE by about 0.009 below stock, so training on the model's own answers gives the LoRA little to learn.
- **The gates barely opened.** At |tanh(g_s)| ≈ 0.015, the extra passes add only a small correction to pass 0.
- **The 1,024-token cap dominates MATH-500.** About 25% of answers hit it. Doubling the budget gains 7 points at 1.26× the stock compute, more than any adapter arm.
