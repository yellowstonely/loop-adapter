"""GRPO on top of an SFT'd loop adapter (or the 1-pass control), with a correctness reward.

One step:
  1. take B prompts; draw T (loop arm: from {2, ..., max_passes}; control: 1)
  2. sample G answers per prompt from the model itself at that T
  3. reward r = 1 if the final answer is right, else 0
  4. advantage A_i = (r_i - mean_group) / (std_group + eps); groups with all-equal rewards are skipped
  5. one on-policy update: loss = - sum_i sum_t A_i * log p(token_t) / (number of answer tokens)

With one update per batch the policy ratio is exactly 1, so no clipping is needed, and there is
no KL term (beta = 0). The base model stays frozen; only the adapter trains.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F

from .adapter import LoopConfig, LoopedModel
from .train import cosine, gate_stats, make_optimizer, save


def answer_logprobs(model: LoopedModel, prompt_ids, answer_ids, T: int):
    """Sum of log p(answer token) and the token count, for one prompt (P,) and answer (A,)."""
    ids = torch.cat([prompt_ids, answer_ids])[None]  # (1, P + A)
    hidden = model(ids, T=T, return_hidden=True)  # (1, P + A, d)
    P = prompt_ids.shape[0]
    h = hidden[0, P - 1:-1]  # positions that predict the answer tokens, (A, d)
    logp = F.log_softmax(model.base.lm_head(h).float(), -1)  # (A, V)
    return logp.gather(-1, answer_ids[:, None]).squeeze(-1).sum(), answer_ids.shape[0]


def group_advantages(rewards: list[float], eps: float = 1e-4):
    t = torch.tensor(rewards, dtype=torch.float32)
    std = t.std(unbiased=False)
    if std < 1e-8:
        return None  # every answer scored the same: no signal
    return ((t - t.mean()) / (std + eps)).tolist()


def strip_answer(row: list[int], eos: set[int]):
    """Cut a generated row after its first end token (kept, so the model learns to stop)."""
    for k, t in enumerate(row):
        if t in eos:
            return row[:k + 1], True
    return row, False


def grpo(model: LoopedModel, problems, reward_fn, encode_prompt, decode, *, steps, prompts_per_step, group_size,
         max_new_tokens, temperature, lr, entry_lr, gate_lr_mult, wd, max_passes, eos_ids, device,
         out_dir=None, seed=0, log_every=1, save_every=0, clip=1.0, log=print):
    """problems: list of dicts with 'question' and 'gold'. reward_fn(text, gold) -> float.
    encode_prompt(question) -> list[int]. decode(list[int]) -> str."""
    rng = random.Random(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = make_optimizer(model, lr, entry_lr, gate_lr_mult, wd)
    eos = set(eos_ids)
    history, t0 = [], time.time()
    for step in range(steps):
        scale = cosine(step, steps)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * scale
        T = 1 if model.cfg.control else rng.randint(2, max_passes)
        batch = rng.sample(problems, prompts_per_step)
        prompts = [encode_prompt(p["question"]) for p in batch]
        # 1-2. sample G answers per prompt at this T (left-padded batch)
        flat = [p for p in prompts for _ in range(group_size)]
        L = max(len(p) for p in flat)
        pad = next(iter(eos))
        ids = torch.tensor([[pad] * (L - len(p)) + p for p in flat], device=device)
        mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in flat], device=device)
        model.eval()
        with torch.no_grad():
            new = model.generate(ids, mask, T=T, max_new_tokens=max_new_tokens, temperature=temperature,
                                 eos_token_id=sorted(eos), generator=gen).tolist()
        model.train()
        # 3-4. rewards and group advantages
        rewards, n_used, n_tokens, finished = [], 0, 0, 0
        items = []
        for gi, prob in enumerate(batch):
            rows = [strip_answer(new[gi * group_size + j], eos) for j in range(group_size)]
            r = [reward_fn(decode(row), prob["gold"]) for row, _ in rows]
            rewards += r
            finished += sum(done for _, done in rows)
            adv = group_advantages(r)
            if adv is None:
                continue
            n_used += 1
            for (row, _), a in zip(rows, adv):
                if row:
                    items.append((torch.tensor(prompts[gi], device=device), torch.tensor(row, device=device), a))
                    n_tokens += len(row)
        # 5. one on-policy update, normalised by the number of answer tokens
        if items:
            for p_ids, a_ids, a in items:
                logp, _ = answer_logprobs(model, p_ids, a_ids, T)
                (-(a * logp) / n_tokens).backward()
            params = [p for g in opt.param_groups for p in g["params"]]
            gn = torch.nn.utils.clip_grad_norm_(params, clip).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
        else:
            gn = 0.0
        rec = {"step": step + 1, "T": T, "reward": sum(rewards) / len(rewards), "groups_used": n_used,
               "answer_tokens": n_tokens, "finished": finished / len(rewards), "grad_norm": gn,
               "sec": round(time.time() - t0, 1), **gate_stats(model)}
        if torch.cuda.is_available():
            rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        history.append(rec)
        if (step + 1) % log_every == 0 or step == 0:
            log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}))
        if out_dir and save_every and (step + 1) % save_every == 0:
            save(model, out_dir, f"step{step + 1}")
    if out_dir:
        save(model, out_dir, "final")
        with open(os.path.join(out_dir, "history.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in history)
    return history


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True, help="SFT adapter directory (loop or control) to start from")
    ap.add_argument("--problems", required=True,
                    help="JSONL with prompt (already ending in the boxed-answer instruction), gold and src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--prompts-per-step", type=int, default=4,
                    help="32 sequences of up to ~1.2k tokens keep the looped KV cache under ~7 GB for a 1.7B model")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5, help="LoRA learning rate")
    ap.add_argument("--entry-lr", type=float, default=5e-5)
    ap.add_argument("--gate-lr-mult", type=float, default=20.0)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .grading import check_gsm8k, check_math

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(device)
    with open(os.path.join(a.adapter, "loop_config.json")) as f:
        cfg = LoopConfig.from_dict(json.load(f))
    model = LoopedModel(base, cfg)
    model.load_adapter_state_dict(torch.load(os.path.join(a.adapter, "adapter.pt"), map_location=device))
    model.gradient_checkpointing = True
    with open(a.problems) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    problems = [{"question": r["prompt"], "gold": r["gold"], "src": r.get("src", "math")} for r in rows]
    gold_src = {p["gold"]: p["src"] for p in problems}
    kw = {"enable_thinking": False} if "qwen3" in a.model.lower() else {}

    def encode_prompt(q):
        text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                       add_generation_prompt=True, **kw)
        return tok(text, add_special_tokens=False)["input_ids"]

    def reward_fn(text, gold):
        return float((check_gsm8k if gold_src.get(gold) == "gsm8k" else check_math)(text, gold))

    eos = [t for t in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(t, int) and t >= 0]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "run.json"), "w") as f:
        json.dump({"args": vars(a), "problems": len(problems)}, f, indent=1)
    grpo(model, problems, reward_fn, encode_prompt, lambda ids: tok.decode(ids, skip_special_tokens=True),
         steps=a.steps, prompts_per_step=a.prompts_per_step, group_size=a.group_size,
         max_new_tokens=a.max_new_tokens, temperature=a.temperature, lr=a.lr, entry_lr=a.entry_lr,
         gate_lr_mult=a.gate_lr_mult, wd=a.wd, max_passes=cfg.max_passes, eos_ids=eos, device=device,
         out_dir=a.out, seed=a.seed, save_every=a.save_every)


if __name__ == "__main__":
    main()
