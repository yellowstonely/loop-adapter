# Stage 1b: Qwen3-1.7B, Qwen3-4B teacher on hard problems, core 10-18, seed 0

One RTX 4090 Laptop GPU (16 GB), 2026-12-06 to 07. `scripts/run_stage1b.sh` with
`TRAIN_ARGS="--batch-size 1 --grad-accum 16"`; other hyperparameters are the script's
(`--lam-kl 0`, 2,048 new tokens in every eval).

- **Hard problems:** 5,003 of the 14,967 Stage 1 training problems. The student solved 3,062 of them on at most 3 of 4 samples and never solved the other 1,941.
- **Teacher traces:** Qwen3-4B, k = 4, 1,536 tokens. It solved 3,620 problems (72%), and 59% of samples were correct. 783 of the solved problems are ones the student never solved. The kept rows are 2,129 MATH and 1,491 GSM8K. Generation took 3 h 47 min.
- **SFT rows:** 3,620 kept, 0 dropped by `--max-len 2048`.
- **Training:** 900 steps per arm, about 57 min each, peak 6.3 GB.
- **Eval batch size:** both T = 3 evals ran out of memory at the default batch of 32. Each pass adds a KV cache for every core layer, and 2,048 tokens did not fit in 16 GB. They were rerun at `--batch-size 16` by `stage1b_resume.sh`; all other arms ran at 32. Decoding is greedy, so batch size changes only padding and numerical noise.

## Accuracy

| bench | arm | accuracy | mean tokens | capped | relative compute |
|---|---|---|---|---|---|
| GSM8K (1319) | stock, 2048 | **0.8309** | 305.8 | 2 | 305.8 |
| | 1-pass control | 0.8203 | 323.0 | 11 | 323.0 |
| | loop T=2 | 0.8105 | 315.1 | 8 | 405.1 |
| | loop T=3 (batch 16) | 0.8120 | 318.8 | 8 | 501.0 |
| MATH-500 | stock, 2048 | **0.7260** | 765.6 | 47 | 765.6 |
| | 1-pass control | 0.7020 | 827.0 | 73 | 827.0 |
| | loop T=2 | 0.7120 | 832.7 | 66 | 1070.6 |
| | loop T=3 (batch 16) | **0.7260** | 818.0 | 56 | 1285.4 |

## Paired tests

The table counts problems the arm solves that the reference does not (+), and the reverse (−).
p is a two-sided exact sign test.

| bench | comparison | + | − | p |
|---|---|---|---|---|
| GSM8K | loop T=2 vs control | 43 | 56 | 0.23 |
| GSM8K | loop T=3 vs control | 35 | 46 | 0.27 |
| GSM8K | control vs stock | 77 | 91 | 0.32 |
| GSM8K | loop T=2 vs stock | 74 | 101 | 0.049 |
| GSM8K | loop T=3 vs stock | 77 | 102 | 0.07 |
| MATH-500 | loop T=2 vs control | 32 | 27 | 0.60 |
| MATH-500 | loop T=3 vs control | 29 | 17 | 0.10 |
| MATH-500 | loop T=3 vs loop T=2 | 33 | 26 | 0.44 |
| MATH-500 | control vs stock | 26 | 38 | 0.17 |
| MATH-500 | loop T=3 vs stock | 33 | 33 | 1.00 |

## Training: gates and response CE

| arm | step | ce | ce_stock | gs1 | gm1 | gs2 | gm2 |
|---|---|---|---|---|---|---|---|
| loop | 100 | 0.2163 | 0.2434 | 0.0180 | 0.0265 | 0.0091 | 0.0101 |
| loop | 300 | 0.2120 | 0.2572 | 0.0347 | 0.0329 | 0.0189 | 0.0201 |
| loop | 600 | 0.1964 | 0.2359 | 0.0484 | 0.0389 | 0.0290 | 0.0246 |
| loop | 900 | 0.2111 | 0.2778 | 0.0526 | 0.0413 | 0.0309 | 0.0255 |
| control | 900 | 0.2028 | 0.2517 | 0 | 0 | 0 | 0 |

Means of the last 50 steps:
- **loop:** ce 0.2072 vs ce_stock 0.2551, a 18.8% reduction.
- **control:** ce 0.2037 vs ce_stock 0.2475, a 17.7% reduction.

## Reading

- **The gates opened** about 3× further than in Stage 1 (gs1 0.053 vs 0.017) and were still rising slowly at step 900. Teacher data on hard problems and no KL gave the extra passes something to do.
- **The loop does not beat the control on the training objective.** The two CE reductions are within about a point of each other.
- **On MATH-500 the loop's accuracy rises with passes:** control 0.702 → T=2 0.712 → T=3 0.726. T=3 against the control (+29 / −17, p = 0.10) is the strongest loop-over-control result so far, but it is not significant at n = 500 and one seed.
- **No arm beats the stock model at the same token budget.** Fine-tuning on the teacher data costs about 2 points on GSM8K and on MATH-500 (control vs stock). Loop T=3 only wins that back on MATH-500, matching stock at 1.68× its compute.
- **Next:** more seeds, to test whether the MATH-500 trend from control to T=3 holds.
