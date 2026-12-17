# Bridges only: no core or coda LoRA, Qwen3-1.7B, core 10-18, seeds 0-2

One RTX 4090 Laptop GPU (16 GB), 2026-12-16, 20:18 to 06:03 UTC. `scripts/run_bridges.sh` with `GRPO=0`
(phase 1 only) and `TRAIN_ARGS="--batch-size 1 --grad-accum 16"` (`bridges_driver.sh`).

The arm is the Stage 1b loop arm with `--lora-rank 0 --no-coda-lora`:
- **Data and settings:** the same Qwen3-4B teacher data on hard problems, `--lam-kl 0`, 900 steps and learning rates as Stage 1b.
- **What trains:** only the two workspace entries (A, B and the gates g_s, g_m), about 0.8M parameters.
- **Why:** in the looped-Qwen4 reanalysis, removing the layer LoRAs let the gates open about 13× wider. This arm tests whether the same happens here.
- **Built-in control:** with no LoRA, T = 1 is exactly the stock model, so stock is this arm's own 1-pass control.

Comparison arms are the three-seed Stage 1b loop and control arms in [results/seeds](../seeds/README.md).

- **Training:** 48 min per seed (vs about 56 with LoRA), peak 6.2 GB.
- **Files:** `eval/<bench>/bridges-T{2,3}-s<seed>/` holds `summary.json` and `correct.jsonl` (per-problem `id`, `correct`, `tokens`). `train/bridges-s<seed>/` holds the training history with gate values every step, and the loop config. No weights.

## Gates at step 900

Mean |tanh(g)| over the hidden dimension. Entry 1 feeds pass 2 and entry 2 feeds pass 3; g_s scales the carried state and g_m scales the mix.

| arm | seed | gs1 | gm1 | gs2 | gm2 |
|---|---|---|---|---|---|
| bridges only | 0 | 0.0607 | 0.0750 | 0.0406 | 0.0646 |
| | 1 | 0.0614 | 0.0770 | 0.0394 | 0.0648 |
| | 2 | 0.0610 | 0.0738 | 0.0400 | 0.0655 |
| 1b loop (with LoRA) | 0 | 0.0526 | 0.0413 | 0.0309 | 0.0255 |
| | 1 | 0.0535 | 0.0405 | 0.0287 | 0.0261 |
| | 2 | 0.0531 | 0.0390 | 0.0307 | 0.0263 |

- **The state gate gs1 opens only 15% further** without LoRA (0.061 vs 0.053), far from the 13× seen on Qwen4.
- **The mix gates open about twice as far** (gm1 0.076 vs 0.040; gm2 0.065 vs 0.026).
- **gs1 was still rising at the end:** 0.028, 0.043, 0.057 and 0.061 at steps 100, 300, 600 and 900.
- **Training loss:** means of the last 50 steps, bridges 0.219–0.223 vs loop 0.202–0.207 vs stock 0.251–0.255. That is about a 12.5% reduction over stock without LoRA, against 19% with it.

## Accuracy

| bench | arm | seed 0 | seed 1 | seed 2 | mean ± sd |
|---|---|---|---|---|---|
| GSM8K (1319) | stock (= bridges T=1) | 0.831 | 0.831 | 0.831 | **0.831** |
| | bridges T=2 | 0.834 | 0.824 | 0.818 | 0.825 ± 0.008 |
| | bridges T=3 | 0.817 | 0.821 | 0.814 | 0.818 ± 0.003 |
| | 1b control | 0.820 | 0.817 | 0.812 | 0.816 ± 0.004 |
| | 1b loop T=3 | 0.812 | 0.809 | 0.816 | 0.812 ± 0.003 |
| MATH-500 | stock (= bridges T=1) | 0.726 | 0.726 | 0.726 | **0.726** |
| | bridges T=2 | 0.706 | 0.708 | 0.712 | 0.709 ± 0.003 |
| | bridges T=3 | 0.718 | 0.702 | 0.720 | 0.713 ± 0.010 |
| | 1b control | 0.702 | 0.714 | 0.704 | 0.707 ± 0.006 |
| | 1b loop T=3 | 0.726 | 0.718 | 0.706 | 0.717 ± 0.010 |

Mean tokens per answer are within a few tokens of the 1b arms: about 316 on GSM8K, and about 820 at T = 2 and 808 at T = 3 on MATH-500.

## Paired tests, pooled over the three seeds

+ counts problems the first arm solves and the second does not; − the reverse.
p is a two-sided exact sign test, uncorrected.

| bench | comparison | + | − | p |
|---|---|---|---|---|
| GSM8K | bridges T=2 vs stock | 234 | 256 | 0.34 |
| GSM8K | bridges T=3 vs stock | 210 | 263 | 0.017 |
| GSM8K | bridges T=3 vs 1b control | 231 | 226 | 0.85 |
| GSM8K | bridges T=3 vs 1b loop T=3 | 241 | 220 | 0.35 |
| MATH-500 | bridges T=2 vs stock | 89 | 115 | 0.08 |
| MATH-500 | bridges T=3 vs stock | 91 | 110 | 0.20 |
| MATH-500 | bridges T=3 vs 1b control | 114 | 104 | 0.54 |
| MATH-500 | bridges T=3 vs 1b loop T=3 | 107 | 112 | 0.79 |

## Reading

- **Dropping the LoRA opens the gates a little, not a lot.** The carry gate gs1 ends 15% wider and the mix gates about 2× wider. That is nowhere near the 13× reported for Qwen4. At 1.7B, with this entry design and learning rate, the LoRA was not what kept the gates shut.
- **This arm gives the cleanest test of the extra passes.** T = 1 is the untouched stock model, so T = 2 and T = 3 measure the extra passes alone, with no fine-tuning of the layers to confound them. The extra passes do not help. On MATH-500 they cost 1.3–1.7 points (p = 0.08 and 0.20). On GSM8K, T = 3 costs 1.3 points (p = 0.017), and T = 2 is closest to stock (−0.6, p = 0.34).
- **Bridges only and LoRA-plus-loop land in the same place.** Bridges T = 3 vs 1b loop T = 3 is p = 0.79 on MATH-500 and 0.35 on GSM8K. Both sit at about the 1b control's level and below stock.
- **The LoRA's 19% loss reduction did not turn into accuracy.** The LoRA fine-tune cut training loss more than the bridges did (19% vs 12.5%), yet bridges match it on both benchmarks. The teacher-data loss is not a good proxy for benchmark accuracy here.
- **Verdict:** at Qwen3-1.7B, extra passes through layers 10–18 do not improve accuracy, with or without the layer LoRA. The gates stay at about 6%, and every looped arm stays below the stock model it started from.
