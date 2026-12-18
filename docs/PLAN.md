# Experiment plan

The question: **does running a frozen model's middle layers more than once, through a small trained
adapter, make it better at multi-step math, and is that better than spending the same compute on
longer answers?**

## Arms (every comparison uses all of them)

| Arm | What runs | Why it is there |
|---|---|---|
| stock | the frozen base model, T = 1 | the starting point |
| control | the same LoRA, trained the same way, T = 1, no loop | separates "the loop helps" from "the extra LoRA helps" |
| loop T = 2 | loop adapter, 2 passes of the core | |
| loop T = 3 | loop adapter, 3 passes of the core | |
| more tokens | stock with a larger answer budget | compute-matched: is looping better than thinking longer? |

`relative_compute` in each `summary.json` is answer tokens times layer applications per token,
in units of the stock model, so arms can be compared at equal compute.

## Data

Self-distilled: the stock model's own correct solutions to GSM8K-train and MATH-train problems
(`scripts/gen_traces.py`, rejection sampling, k = 4). No outside teacher, so any gain cannot
come from distilling a stronger model.

## Evaluation

GSM8K test (1,319) and MATH-500, greedy, non-thinking mode, 1,024 new tokens. Three training
seeds per arm. We report the mean and the spread over seeds, and a paired test against the
control on the same problems.

## Ablations

1. **Which layers to loop.** Middle third vs last third, at the same number of looped layers.
   Inkling 2 Mini's trained-from-scratch ablation favoured the middle; does that hold for a retrofit?
2. **Model size.** Qwen3-0.6B, 1.7B and 4B on one 16 GB GPU, then one larger model on a rented GPU.
3. **Gate learning rate.** 1x vs 20x on the gates (the looped-Qwen v3.1 failure: gates stayed ~1.5% open).
4. **Quantized base ("quantization rescue").** Train the adapter on the BF16 model, then attach it unchanged
   to a 4-bit and a 3-bit copy of the same model (bitsandbytes / HQQ inside transformers, or EXL3).
   Arms: BF16 stock, quantized stock, quantized + control LoRA, quantized + loop T = 2 / 3.
   Question: does the loop recover accuracy lost to quantization beyond what the extra LoRA does?
   Looped Qwen3.8-27B reported a lower KL to the 8-bit model on a 1.76-bit ternary base (0.217 to 0.160),
   but only 8/18 to 9/18 on the task. Sub-2-bit is skipped for 0.6B to 4B models, which lose most of
   their math ability there.

## Stage 1 result and Stage 1b

Stage 1 (self-distilled data, KL 0.2 to stock) gave no loop effect and gates about 1.5% open
([results/stage1](../results/stage1/README.md)). Stage 1b (`scripts/run_stage1b.sh`) changes only what
the adapter can learn: correct solutions from Qwen3-4B to the problems Qwen3-1.7B solved at most 3 of 4
times, KL off, and MATH-500 at 2,048 new tokens. The control trains on the same data.

Stage 1b result ([results/stage1b](../results/stage1b/README.md)): the gates opened (gs1 0.053 at step
900, still rising). MATH-500: control 70.2, T = 2 71.2, T = 3 72.6, stock 72.6; T = 3 vs control p = 0.10.
GSM8K: all fine-tuned arms 1–2 points below stock, loop no better than control. Verdict: a weak, unconfirmed
pass trend on MATH-500 only.

GRPO result ([results/grpo](../results/grpo/README.md)), 150 steps on the 1b adapters, seed 0: flat reward,
gates unchanged (gs1 0.0526 → 0.0528). MATH-500 control 71.2, T = 2 72.6, T = 3 74.0 (vs control p = 0.09,
vs stock p = 0.47); GSM8K no loop benefit. GRPO adds about a point to each arm, not significant. Next: seeds
1 and 2 for loop and control (1b SFT + GRPO) to test whether the MATH-500 pass trend holds.

Three-seed result ([results/seeds](../results/seeds/README.md)): MATH-500 GRPO loop T = 3 0.719 ± 0.020 vs
control 0.703 ± 0.008 (pooled p = 0.098), stock 0.726; Stage 1b T = 3 vs control p = 0.26. GSM8K loop arms
below stock. Verdict at 1.7B: at most a small effect (~1.5 points on MATH-500) that does not beat the
untouched model. Resolving it needs ~8 seeds (~60 more GPU-hours); a larger base model is the other option.

## Stages

1. Qwen3-1.7B, one seed, all arms: debug the pipeline end to end.
2. Qwen3-0.6B / 1.7B / 4B, three seeds, all arms, plus the layer ablation at 1.7B.
3. The quantized-base ablation, at the best size from stage 2.
4. One cloud point (an 8B dense model or Qwen4-35B-A3B on a single 80 GB GPU), only if stage 2 shows a signal or a clean null worth confirming at scale.

## Outcome (2026-12-18)

Stopped after the bridges-only ablation. At Qwen3-1.7B no loop arm beat stock in any setup (Stage 1, 1b, GRPO,
3 seeds, bridges only), and the extra passes alone cost 1–2 points. Titus's controlled Qwen4-35B re-test also
tied stock. Stages 2–4 above (more sizes, the layer and quantized-base ablations, the cloud point) were not run;
the repo is published as a controlled negative result.
