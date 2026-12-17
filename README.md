# loop-adapter

Retrofit **recurrent depth** onto a frozen Hugging Face language model. A small trained adapter
lets the model run its middle layers more than once per token, with the number of passes `T`
chosen at run time.

```
tokens ─► prelude (run once) ─► a ─► core ─► s₀ ─► entry(a, s₀) ─► core+LoRA ─► s₁ ─► … ─► coda ─► logits
                                     └ pass 0: the stock model ┘   └────── extra passes p = 1 … T−1 ──────┘
```

Status: **early**. The library and tests are done; experiments are in progress (see
[docs/PLAN.md](docs/PLAN.md)).

**Stage 1 (Qwen3-1.7B, self-distilled data): no loop effect.** Neither T = 2 nor T = 3 beat the same
LoRA at one pass on GSM8K or MATH-500, and the gates stayed about 1.5% open. Training on the model's own
answers with a KL term toward the stock model left nothing for extra depth to learn. Full tables:
[results/stage1](results/stage1/README.md).

**Stage 1b (Qwen3-4B teacher on hard problems, no KL): gates open, a hint on MATH-500, no win over stock.**
The gates opened about 3× further (gs1 0.053). On MATH-500 accuracy rises with passes: 1-pass control 70.2,
T = 2 71.2, T = 3 72.6 (T = 3 vs control +29 / −17, p = 0.10, one seed). The teacher fine-tune itself costs the
control about 2 points, so T = 3 only matches stock (72.6) at 1.7× its compute. Full tables:
[results/stage1b](results/stage1b/README.md).

**GRPO on top of Stage 1b (150 steps, looped rollouts): barely moves either model.** Reward stayed flat and
the gates did not move. MATH-500: control 71.2, T = 2 72.6, T = 3 74.0 (stock 72.6). T = 3 vs control is
+37 / −23 (p = 0.09); T = 3 vs stock is +38 / −31 (p = 0.47). The same control < T = 2 < T = 3 order as Stage 1b,
but on the same seed, so not an independent replication. GSM8K: no loop benefit. Full tables:
[results/grpo](results/grpo/README.md).

**Three seeds (Stage 1b + GRPO, seeds 0–2): a possible 1.5-point MATH-500 edge, not established.**
MATH-500 mean over seeds: stock 72.6, GRPO control 70.3, GRPO loop T = 3 71.9 (per-seed gaps +2.8, −0.2, +2.0;
pooled sign test p = 0.10). Seed 0's 74.0 was the lucky seed. No fine-tuned arm beats stock, and on GSM8K
the loop arms are below stock (p ≤ 0.012). Gates reach the same value on every seed. Full tables:
[results/seeds](results/seeds/README.md). About 8 seeds would be needed to resolve a 1.5-point effect.

**Bridges only (no core or coda LoRA, seeds 0–2): the gates barely open further and the loop still doesn't help.**
Titus found that removing the layer LoRAs opened his Qwen4 gates about 13×. Here gs1 goes from 0.053 to 0.061.
With no LoRA, T = 1 is the stock model itself, so this is the cleanest test of the extra passes: MATH-500
T = 2 70.9, T = 3 71.3 vs stock 72.6; GSM8K T = 3 81.8 vs 83.1 (p = 0.017). Full tables:
[results/bridges](results/bridges/README.md).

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
- The base weights never change. With a KV cache, every pass of every core layer gets its own cache slot.

Training (`loop_adapter/train.py`): `T` is drawn from {2, 3} with `P(T=2) = 0.65`; the loss is
cross-entropy on the response, plus `0.2 · KL(p_stock ‖ p_T)`, plus an optional margin hinge.
The gates train at 20× the entry's learning rate, because Adam moves a zero-initialised weight by
only about one learning rate per step.

## Use

```bash
pip install -e ".[eval,dev]"
pytest -q                                            # 25 tests on a tiny random Qwen3

python scripts/gen_traces.py --model Qwen/Qwen3-1.7B --out data/qwen3-1.7b.jsonl   # needs vllm
python -m loop_adapter.train --model Qwen/Qwen3-1.7B --data data/qwen3-1.7b.jsonl --core 10-18 --out runs/loop
python -m loop_adapter.train ... --control --out runs/control                       # same LoRA, no loop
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

## What this repo adds

The idea is not new. This repo's goal is a small, readable implementation and **careful evidence**:

- every comparison includes the **same LoRA at one pass**, so a gain from the extra parameters is not
  read as a gain from looping;
- a **compute-matched** baseline (the stock model with a longer answer budget);
- three seeds, full test sets, and paired tests;
- ablations on which layers to loop, model size and the gate learning rate.

## Prior work

- **Inkling 2 Mini** (Thinking Machines, 2026): a 26.4B mixture of experts trained looped from the
  start; layers 7–18 of 24 run three times, with a gated message from the previous pass that starts closed.
- **Looped Qwen3.8-27B and looped DeepSeek-V4.1-Flash** (Jason Titus, 2026;
  [loopedqwen](https://github.com/jasontitus/loopedqwen), [mlx-stq-trainer](https://github.com/jasontitus/mlx-stq-trainer)):
  the gated workspace entry and training recipe this repo reimplements in plain PyTorch.
- **Huginn** (Geiping et al., 2025): prelude / recurrent core / coda, re-reading the prelude's output every pass.
- **Ouro** (Zhu et al., 2025) and the **Universal Transformer** (Dehghani et al., 2019).
- **Flamingo** (Alayrac et al., 2022): zero-initialised `tanh` gates to add layers to a frozen model.
- **LoRA** (Hu et al., 2021).

## License

MIT.
