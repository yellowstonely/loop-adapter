# Seeds 0, 1, 2: Stage 1b and GRPO, Qwen3-1.7B, core 10-18

One RTX 4090 Laptop GPU (16 GB). Seed 0 ran on 2026-12-06 to 08 ([stage1b](../stage1b/README.md),
[grpo](../grpo/README.md)); seeds 1 and 2 ran on 2026-12-14 to 16 with `scripts/run_seeds.sh`
(`logs/seeds_driver.sh` here: `TRAIN_ARGS="--batch-size 1 --grad-accum 16"`, `expandable_segments`).
Same data, hyperparameters and 2,048-token greedy evals as seed 0. Only the seed changes, which sets
adapter initialisation, data order, which T the loop arm trains at on each step, and the GRPO samples.

- **Per seed:** Stage 1b arms about 56 min each, peak 6.3 GB. GRPO loop arm 115 min, peak 13.9 GB. GRPO control 84 min, peak 10.1 GB. Twelve evals about 6 h. In total about 11.5 h of GPU time per seed.
- **Stock eval:** run once; it does not depend on the seed.
- **Seed 2 was paused** for 6.5 h during its GRPO evals (SIGSTOP / SIGCONT on the unit), so its wall time is longer. The run itself is unaffected.
- **Files:** `eval/<stage>/<bench>/<arm>/` holds `summary.json` and `correct.jsonl` (per-problem `id`, `correct`, `tokens`; no responses), for all three seeds and stock. `train/` holds the training histories. `python scripts/seed_tables.py --seeds 0 1 2` rebuilds both tables below from `runs/`.

## Accuracy

| bench | arm | seed 0 | seed 1 | seed 2 | mean ± sd |
|---|---|---|---|---|---|
| GSM8K (1319) | stock | 0.831 | 0.831 | 0.831 | **0.831** |
| | 1b control | 0.820 | 0.817 | 0.812 | 0.816 ± 0.004 |
| | 1b loop T=2 | 0.810 | 0.819 | 0.823 | 0.817 ± 0.006 |
| | 1b loop T=3 | 0.812 | 0.809 | 0.816 | 0.812 ± 0.003 |
| | GRPO control | 0.817 | 0.809 | 0.811 | 0.812 ± 0.004 |
| | GRPO loop T=2 | 0.824 | 0.818 | 0.829 | 0.824 ± 0.006 |
| | GRPO loop T=3 | 0.810 | 0.813 | 0.826 | 0.817 ± 0.009 |
| MATH-500 | stock | 0.726 | 0.726 | 0.726 | **0.726** |
| | 1b control | 0.702 | 0.714 | 0.704 | 0.707 ± 0.006 |
| | 1b loop T=2 | 0.712 | 0.706 | 0.698 | 0.705 ± 0.007 |
| | 1b loop T=3 | 0.726 | 0.718 | 0.706 | 0.717 ± 0.010 |
| | GRPO control | 0.712 | 0.702 | 0.696 | 0.703 ± 0.008 |
| | GRPO loop T=2 | 0.726 | 0.714 | 0.714 | 0.718 ± 0.007 |
| | GRPO loop T=3 | 0.740 | 0.700 | 0.716 | 0.719 ± 0.020 |

## Paired tests, pooled over the three seeds

Each seed contributes its own problem pairs (3 × 1,319 for GSM8K, 3 × 500 for MATH-500).
+ counts problems the first arm solves and the second does not; − the reverse.
p is a two-sided exact sign test, uncorrected for the 12 comparisons.

| bench | comparison | + | − | p |
|---|---|---|---|---|
| GSM8K | 1b loop T=3 vs 1b control | 112 | 128 | 0.33 |
| GSM8K | 1b loop T=3 vs stock | 224 | 298 | 0.0014 |
| GSM8K | GRPO loop T=3 vs GRPO control | 181 | 164 | 0.39 |
| GSM8K | GRPO loop T=3 vs stock | 218 | 275 | 0.012 |
| GSM8K | GRPO loop T=2 vs GRPO control | 227 | 181 | 0.026 |
| GSM8K | GRPO control vs 1b control | 154 | 170 | 0.40 |
| MATH-500 | 1b loop T=3 vs 1b control | 85 | 70 | 0.26 |
| MATH-500 | 1b loop T=3 vs stock | 96 | 110 | 0.37 |
| MATH-500 | GRPO loop T=3 vs GRPO control | 100 | 77 | 0.098 |
| MATH-500 | GRPO loop T=3 vs stock | 97 | 108 | 0.49 |
| MATH-500 | GRPO loop T=2 vs GRPO control | 100 | 78 | 0.12 |
| MATH-500 | GRPO control vs 1b control | 88 | 93 | 0.77 |

## Training

| seed | 1b loop ce, first → last 50 | 1b control ce | gs1 at 900 | GRPO loop reward, first → last 50 | GRPO control reward |
|---|---|---|---|---|---|
| 0 | 0.239 → 0.207 | 0.240 → 0.204 | 0.0526 | 0.480 → 0.464 | 0.458 → 0.473 |
| 1 | 0.237 → 0.202 | 0.243 → 0.202 | 0.0535 | 0.448 → 0.487 | 0.436 → 0.440 |
| 2 | 0.237 → 0.203 | 0.237 → 0.199 | 0.0531 | 0.493 → 0.508 | 0.486 → 0.426 |

GRPO did not move the gates on any seed (gs1 changed by less than 0.0003).

## Reading

- **Training is reproducible across seeds.** The gates open to the same place (gs1 0.053 ± 0.0005), and the loop and control arms reach the same SFT loss on every seed.
- **On MATH-500 the loop is ahead of its control in direction, not in significance.**
  - After GRPO, T=3 beats the control by 1.5 points on average (+100 / −77, p = 0.098). The per-seed gaps are +2.8, −0.2 and +2.0.
  - After Stage 1b, T=3 beats the control by 1.0 point (p = 0.26), with gaps of +2.4, +0.4 and +0.2.
- **Seed 0 overstated the effect.** Its GRPO T=3 at 0.740 was the best of the three seeds. Across seeds that arm has the largest spread (sd 0.020), larger than the loop-over-control gap.
- **No fine-tuned arm beats the stock model.** Every arm's mean is at or below stock on both benchmarks, and the loop arms spend 1.3–1.7× stock's compute per token. The teacher SFT costs the control about 2 points on MATH-500, and the loop wins back roughly half of that.
- **GSM8K:** the loop arms are below stock (T=3 vs stock p = 0.0014 after 1b, 0.012 after GRPO). GRPO T=2 vs control (+1.2 points, p = 0.026) is the only loop-over-control test under 0.05. With 12 uncorrected tests, and T=3 showing nothing, I would not count it.
- **What it would take to settle.** If the true MATH-500 effect is the observed +1.5 points, about 8 seeds (2.6× the discordant pairs here) would give 80% power at p < 0.05. That is about 60 more GPU-hours at this size (5 more seeds × 11.5 h).
- **Verdict for Qwen3-1.7B:** the loop adapter learns stable, nonzero gates and may add about a point on MATH-500 over an equal-data control. It does not beat the untouched model at any compute, and three seeds cannot tell the gain from zero.
