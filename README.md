# loop-adapter

A plain-PyTorch implementation of **loop adapters**: a small trained module that lets a frozen Hugging Face
language model run its middle layers more than once per token, and a **controlled test of whether that
helps**. At Qwen3-1.7B it does not.

```
tokens ─► prelude (run once) ─► a ─► core ─► s₀ ─► entry(a, s₀) ─► core+LoRA ─► s₁ ─► … ─► coda ─► logits
                                     └ pass 0: the stock model ┘   └────── extra passes p = 1 … T−1 ──────┘
```

## Result

**Looping the middle layers of a frozen Qwen3-1.7B did not make it more accurate.** Over five setups and three
seeds, no looped arm beat the untouched model. This agrees with the controlled re-test of the original loop
adapters on Qwen4-35B, which tied stock.

Mean accuracy over seeds 0–2 (MATH-500 n = 500, GSM8K n = 1,319; 2,048 new tokens, greedy):

| arm | trains | MATH-500 | GSM8K | compute vs stock |
|---|---|---|---|---|
| stock Qwen3-1.7B | nothing | **72.6** | **83.1** | 1.0× |
| teacher SFT, 1 pass (control) | core + coda LoRA | 70.7 | 81.6 | 1.0× |
| teacher SFT, loop T = 3 | entries, gates, LoRA | 71.7 | 81.2 | ~1.7× |
| + GRPO, 1 pass (control) | core + coda LoRA | 70.3 | 81.2 | 1.0× |
| + GRPO, loop T = 3 | entries, gates, LoRA | 71.9 | 81.7 | ~1.7× |
| bridges only, loop T = 3 | entries and gates | 71.3 | 81.8 | ~1.7× |

What the runs show:

- **No loop arm beats stock.** GRPO loop T = 3 vs stock on MATH-500: +97 / −108 problems, p = 0.49. On GSM8K the
  loop arms are below stock (p = 0.0014 to 0.017).
- **The extra passes alone cost 1 to 2 points.** With no LoRA (bridges only), T = 1 is exactly the stock model, so
  this isolates the passes: MATH-500 T = 2 70.9, T = 3 71.3 vs 72.6; GSM8K T = 3 81.8 vs 83.1 (p = 0.017).
- **Against the same fine-tune at one pass the loop gains about 1.5 points on MATH-500, not significant.**
  Per-seed gaps +2.8, −0.2, +2.0; pooled p = 0.098. The control itself is about 2 points below stock, because the
  teacher fine-tune hurts, so the loop at best wins back part of that, at about 1.7× the compute.
- **Single seeds mislead.** Seed 0 alone gave GRPO loop T = 3 74.0 vs stock 72.6. Seeds 1 and 2 gave 70.0 and 71.6.
- **Training is stable and reproducible.** The gates open to the same value on every seed (|tanh g_s| ≈ 0.053 with
  LoRA, 0.061 without). Removing the LoRA did not open them much further, unlike the 13× reported on Qwen4.
- **Answers did not get shorter.** Mean MATH-500 answer length was 818 tokens at T = 3 vs 827 for the control (Stage 1b, seed 0).

Limits: one model size (1.7B), one looped range (layers 10–17), math benchmarks only, and a 2,048-token answer
budget, so a token-saving effect on long reasoning was not tested.

## The adapter

Before each extra pass, a **workspace entry** builds the core's input from the anchor `a` (the
prelude's output, computed once) and the last state `s`:

```
ŝ   = RMSNorm(s) rescaled to a's RMS
x_p = a + tanh(g_s) ⊙ (ŝ − a) + g_m ⊙ ([RMSNorm(s); RMSNorm(a)] · A · B)
```

- `g_s`, `g_m` are per-channel gates of shape `(d,)`, initialised to **zero**.
  `A` is `(2d, r)` and `B` is `(r, d)` with `r = 64`.
- With zero gates `x_p = a`, so every pass repeats pass 0: **at init the looped model returns
  the stock model's logits bit for bit, for every T** (tested).
- Extra passes share one LoRA on the core (rank 16); the coda gets its own LoRA, active only when `T > 1`.
  With `--no-lora` only the entries and gates train, and `T = 1` is exactly the stock model.
- The base weights never change. With a KV cache, every pass of every core layer gets its own cache slot.

Training (`loop_adapter/train.py`): `T` is drawn from {2, 3} with `P(T=2) = 0.65`; the loss is
cross-entropy on the response, plus `0.2 · KL(p_stock ‖ p_T)`, plus an optional margin hinge.
The gates train at 20× the entry's learning rate, because Adam moves a zero-initialised weight by
only about one learning rate per step.

## Use

```bash
pip install -e ".[eval,dev]"
pytest -q                                            # 27 tests on a tiny random Qwen3

python scripts/gen_traces.py --model Qwen/Qwen3-1.7B --out data/qwen3-1.7b.jsonl   # needs vllm
python -m loop_adapter.train --model Qwen/Qwen3-1.7B --data data/qwen3-1.7b.jsonl --core 10-18 --out runs/loop
python -m loop_adapter.train ... --control --out runs/control                       # same LoRA, no loop
python -m loop_adapter.train ... --no-lora --out runs/bridges                       # entries and gates only
python -m loop_adapter.evaluate --model Qwen/Qwen3-1.7B --adapter runs/loop/final --T 3 --bench gsm8k --out runs/eval
python -m loop_adapter.grpo --model Qwen/Qwen3-1.7B --adapter runs/loop/final --problems data/mixed.jsonl --out runs/grpo
```

`loop_adapter/grpo.py` continues from an SFT adapter with GRPO on a correctness reward: answers are
sampled from the looped model itself (same `T` for sampling and the update), group-normalised
advantages, one on-policy update per batch (so no clipping), no KL term. The control gets the same GRPO at `T = 1`.

```python
from transformers import AutoModelForCausalLM
from loop_adapter import LoopConfig, LoopedModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B")
model = LoopedModel(base, LoopConfig(core_start=10, core_end=18))
logits = model(input_ids, T=3)
```

Tested with Qwen3 on `transformers` 5.x. Llama-style models with `model.model.layers` should work
but are not tested yet.

## How the experiments were run

- Every loop arm is compared with the **same LoRA run for one pass**, trained on the same data, so a gain
  from the extra parameters is not read as a gain from looping; and with the **untouched stock model**.
- Full GSM8K (1,319) and MATH-500 test sets, greedy decoding, 2,048 new tokens for every arm.
- Three seeds; paired exact sign tests per problem, pooled over seeds; per-problem correctness is in `results/`.
- Everything ran on one 16 GB laptop RTX 4090. One seed of Stage 1b + GRPO + evals is about 11.5 GPU-hours.
- Stages: [stage1](results/stage1/README.md) (self-distilled data), [stage1b](results/stage1b/README.md)
  (Qwen3-4B teacher on hard problems), [grpo](results/grpo/README.md) (looped rollouts),
  [seeds](results/seeds/README.md) (all of it for seeds 0–2), [bridges](results/bridges/README.md) (no LoRA).
  The plan and reasoning for each stage are in [docs/PLAN.md](docs/PLAN.md).

## Prior work

- **Inkling 2 Mini** (Thinking Machines, 2026): a 26.4B mixture of experts trained looped from the
  start; layers 7–18 of 24 run three times, with a gated message from the previous pass that starts closed.
- **Looped Qwen3.8-27B and looped DeepSeek-V4.1-Flash** (Jason Titus, 2026;
  [loopedqwen](https://github.com/jasontitus/loopedqwen), [mlx-stq-trainer](https://github.com/jasontitus/mlx-stq-trainer)):
  the gated workspace entry and training recipe this repo reimplements in plain PyTorch. His December 2026
  [controlled re-test on Qwen4-35B-A3B](https://blog.tiltastech.com/projects/looped-qwen4-controlled-reanalysis/)
  (8 benchmarks, 3 samples per problem) found accuracy tied with stock, 82.6% vs 82.0% (p = 0.80), after an
  independent audit of the first release found +1.9 points (p = 0.31,
  [issue #7](https://github.com/jasontitus/loopedqwen/issues/7)). The claim that held up is fewer thinking
  tokens on easier tasks.
- **Huginn** (Geiping et al., 2025): prelude / recurrent core / coda, re-reading the prelude's output every pass.
- **Ouro** (Zhu et al., 2025) and the **Universal Transformer** (Dehghani et al., 2019).
- **Flamingo** (Alayrac et al., 2022): zero-initialised `tanh` gates to add layers to a frozen model.
- **LoRA** (Hu et al., 2021).

## License

MIT.
