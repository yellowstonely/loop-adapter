# GRPO: Qwen3-1.7B, on top of the Stage 1b adapters, core 10-18, seed 0

One RTX 4090 Laptop GPU (16 GB), 2026-12-07 to 08. `scripts/run_grpo.sh` with its defaults
(150 steps, 4 prompts × 8 answers per step, 1,024 sampled tokens, temperature 1.0, lr 1e-5, no KL),
started from `runs/Qwen3-1.7B-1b/{loop,control}-s0/final`. Evals at 2,048 new tokens, greedy, as in Stage 1b.

- **Prompts:** 3,062 Stage 1 problems the student solved on 1 to 3 of its 4 samples (`0 < pass_k < 1`).
- **Sampling:** the loop arm samples and updates at a random T ∈ {2, 3} per step (76 steps at T = 2, 74 at T = 3). The control samples and updates at T = 1.
- **Training:** loop 115 min (about 46 s per step), peak 13.9 GB. Control 83 min (about 33 s per step), peak 10.1 GB.
- **Groups with signal:** on average 2.9 of the 4 groups per step had both right and wrong answers (control 3.0). The rest scored all-equal and gave no gradient.
- **Two memory fixes on the way:**
  - The first loop-arm attempt ran out of memory at step 88: `LoopedModel.generate` computed the vocabulary logits for every prompt position on the prefill step, 8.4 GB for 32 rows. It now applies `lm_head` to the last position only; the arm was rerun from step 0.
  - The GSM8K T = 3 eval ran out of memory, and the automatic batch halving in `evaluate.py` could not recover: it retried inside the `except` block, where the exception still held the failed attempt's KV cache. The retry now runs after the handler, and `grpo_resume.sh` finished the four missing evals with it.
  - Both fixes leave the math unchanged; only bf16 rounding can differ.

## Accuracy

Stock and Stage 1b rows are copied from [results/stage1b](../stage1b/README.md) for reference.

| bench | arm | accuracy | mean tokens | capped | relative compute |
|---|---|---|---|---|---|
| GSM8K (1319) | stock, 2048 | **0.8309** | 305.8 | 2 | 305.8 |
| | 1b control | 0.8203 | 323.0 | 11 | 323.0 |
| | 1b loop T=3 | 0.8120 | 318.8 | 8 | 501.0 |
| | GRPO control | 0.8165 | 317.5 | 7 | 317.5 |
| | GRPO loop T=2 | 0.8241 | 318.9 | 10 | 410.0 |
| | GRPO loop T=3 | 0.8105 | 313.1 | 2 | 492.1 |
| MATH-500 | stock, 2048 | 0.7260 | 765.6 | 47 | 765.6 |
| | 1b control | 0.7020 | 827.0 | 73 | 827.0 |
| | 1b loop T=3 | 0.7260 | 818.0 | 56 | 1285.4 |
| | GRPO control | 0.7120 | 854.2 | 76 | 854.2 |
| | GRPO loop T=2 | 0.7260 | 823.9 | 70 | 1059.3 |
| | GRPO loop T=3 | **0.7400** | 809.8 | 60 | 1272.6 |

## Paired tests

The table counts problems the arm solves that the reference does not (+), and the reverse (−).
p is a two-sided exact sign test, uncorrected for the 18 comparisons.

| bench | comparison | + | − | p |
|---|---|---|---|---|
| GSM8K | GRPO loop T=2 vs GRPO control | 79 | 69 | 0.46 |
| GSM8K | GRPO loop T=3 vs GRPO control | 61 | 69 | 0.54 |
| GSM8K | GRPO loop T=3 vs GRPO loop T=2 | 41 | 59 | 0.089 |
| GSM8K | GRPO loop T=2 vs 1b control | 71 | 66 | 0.73 |
| GSM8K | GRPO loop T=3 vs 1b control | 50 | 63 | 0.26 |
| GSM8K | GRPO control vs 1b control | 56 | 61 | 0.71 |
| GSM8K | GRPO loop T=3 vs 1b loop T=3 | 56 | 58 | 0.93 |
| GSM8K | GRPO control vs stock | 79 | 98 | 0.18 |
| GSM8K | GRPO loop T=3 vs stock | 69 | 96 | 0.043 |
| MATH-500 | GRPO loop T=2 vs GRPO control | 32 | 25 | 0.43 |
| MATH-500 | GRPO loop T=3 vs GRPO control | 37 | 23 | 0.092 |
| MATH-500 | GRPO loop T=3 vs GRPO loop T=2 | 32 | 25 | 0.43 |
| MATH-500 | GRPO loop T=2 vs 1b control | 39 | 27 | 0.18 |
| MATH-500 | GRPO loop T=3 vs 1b control | 44 | 25 | 0.029 |
| MATH-500 | GRPO control vs 1b control | 33 | 28 | 0.61 |
| MATH-500 | GRPO loop T=3 vs 1b loop T=3 | 34 | 27 | 0.44 |
| MATH-500 | GRPO control vs stock | 29 | 36 | 0.46 |
| MATH-500 | GRPO loop T=3 vs stock | 38 | 31 | 0.47 |

## Training: reward and gates

Means over 25-step blocks; gate values are at the block's last step. Reward is the fraction of the
32 sampled answers that are correct; finished is the fraction that ended before 1,024 tokens.

| arm | steps | reward | finished | answer tokens/step | gs1 | gm1 | gs2 | gm2 | peak GB |
|---|---|---|---|---|---|---|---|---|---|
| loop | 1–25 | 0.451 | 0.667 | 15397 | 0.0529 | 0.0414 | 0.0309 | 0.0257 | 11.26 |
| loop | 26–50 | 0.509 | 0.767 | 14013 | 0.0529 | 0.0417 | 0.0311 | 0.0258 | 12.79 |
| loop | 51–75 | 0.516 | 0.769 | 13063 | 0.0529 | 0.0419 | 0.0312 | 0.0258 | 12.79 |
| loop | 76–100 | 0.464 | 0.728 | 14517 | 0.0529 | 0.0420 | 0.0313 | 0.0257 | 13.91 |
| loop | 101–125 | 0.479 | 0.701 | 14232 | 0.0528 | 0.0419 | 0.0313 | 0.0257 | 13.91 |
| loop | 126–150 | 0.449 | 0.646 | 14140 | 0.0528 | 0.0419 | 0.0313 | 0.0257 | 13.91 |
| control | 1–25 | 0.429 | 0.639 | 15694 | 0 | 0 | 0 | 0 | 8.63 |
| control | 26–50 | 0.487 | 0.713 | 13788 | 0 | 0 | 0 | 0 | 8.63 |
| control | 51–75 | 0.506 | 0.750 | 14055 | 0 | 0 | 0 | 0 | 9.37 |
| control | 76–100 | 0.501 | 0.776 | 16211 | 0 | 0 | 0 | 0 | 9.37 |
| control | 101–125 | 0.463 | 0.711 | 14275 | 0 | 0 | 0 | 0 | 10.09 |
| control | 126–150 | 0.484 | 0.726 | 15850 | 0 | 0 | 0 | 0 | 10.09 |

Means of the first and last 50 steps:
- **loop:** reward 0.480 → 0.464.
- **control:** reward 0.458 → 0.473.

## Reading

- **GRPO barely moved either policy.** Training reward is flat within noise for both arms, and the gates did not change (gs1 0.0526 → 0.0528). 150 steps of 32 samples at lr 1e-5 is a small update.
- **Both arms gain about a point on MATH-500 from GRPO,** and neither gain is significant: control 0.702 → 0.712 (p = 0.61), loop T=3 0.726 → 0.740 (p = 0.44). GSM8K is flat.
- **The MATH-500 order from Stage 1b repeats:** control 0.712 < T=2 0.726 < T=3 0.740. T=3 against the GRPO control is +37 / −23, p = 0.092. That is about the same gap and strength as Stage 1b (+29 / −17, p = 0.10). It is the same seed and nearly the same weights, so it is not an independent replication.
- **GRPO loop T=3 is the first arm above stock on MATH-500** (0.740 vs 0.726, +38 / −31, p = 0.47), at 1.66× stock's compute. That difference is noise at n = 500.
- **The p = 0.029 against the Stage 1b control should not be read as a result.** It compares a model with more training against one with less, and it is the smallest p of 18 uncorrected tests.
- **GSM8K shows no loop benefit.** T=3 is below T=2 (p = 0.089) and below stock (p = 0.043).
- **Next:** seeds 1 and 2 for both Stage 1b arms, with GRPO on each, to test whether the MATH-500 control < T=2 < T=3 order holds across seeds. A longer or higher-lr GRPO run is a separate question, since this one hardly changed the policy.
