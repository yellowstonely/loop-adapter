"""Train a loop adapter on (prompt, response) pairs with a frozen base model.

Loss on the response tokens, for a step that runs T passes:

    L = CE(y_T) + lam_kl * KL(p_stock || p_T) + lam_margin * relu(CE(y_T) - sg(CE(y_stock)) + margin)

T is drawn from {2, ..., max_train_passes} with P(T = 2) = t2_prob (the rest spread evenly).
The control arm trains the same LoRA with no loop (T = 1, LoRA on in pass 0).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from .adapter import LoopConfig, LoopedModel


def head_on_targets(model, hidden, labels):
    """Apply the LM head only where there is a next-token label. Returns logits (N, V) and targets (N,)."""
    m = labels[:, 1:] != -100  # (B, L-1)
    return model.base.lm_head(hidden[:, :-1][m]).float(), labels[:, 1:][m]


def kl_teacher_student(student, teacher):
    """Mean KL(p_teacher || p_student) over rows of (N, V) logits."""
    s, t = F.log_softmax(student, -1), F.log_softmax(teacher, -1)
    return (t.exp() * (t - s)).sum(-1).mean()


def sample_T(rng: random.Random, max_train_passes: int, t2_prob: float) -> int:
    if max_train_passes <= 2 or rng.random() < t2_prob:
        return 2
    return rng.randint(3, max_train_passes)


def loop_loss(model: LoopedModel, batch, T: int, lam_kl: float, lam_margin: float, margin: float):
    ids, mask, labels = batch["input_ids"], batch["attention_mask"], batch["labels"]
    if model.cfg.control:
        t_hidden = model.stock_logits(ids, mask, return_hidden=True)
        hidden = model(ids, attention_mask=mask, T=1, return_hidden=True)
    else:
        hidden, t_hidden = model(ids, attention_mask=mask, T=T, return_teacher=True, return_hidden=True)
    logits, tgt = head_on_targets(model, hidden, labels)  # (N, V), (N,)
    with torch.no_grad():
        t_logits, _ = head_on_targets(model, t_hidden, labels)
        ce_stock = F.cross_entropy(t_logits, tgt)
    ce = F.cross_entropy(logits, tgt)
    kl = kl_teacher_student(logits, t_logits) if lam_kl > 0 else ce.new_zeros(())
    hinge = F.relu(ce - ce_stock + margin) if lam_margin > 0 else ce.new_zeros(())
    loss = ce + lam_kl * kl + lam_margin * hinge
    return loss, {"ce": ce.item(), "ce_stock": ce_stock.item(), "kl": kl.item(), "hinge": hinge.item()}


def make_optimizer(model: LoopedModel, lr: float, entry_lr: float, gate_lr_mult: float, wd: float):
    groups = [
        {"params": model.adapter_parameters("lora"), "lr": lr, "weight_decay": wd, "name": "lora"},
        {"params": model.adapter_parameters("entry"), "lr": entry_lr, "weight_decay": wd, "name": "entry"},
        # Adam moves a weight by about one learning rate per step, so zero-init gates need a larger one.
        {"params": model.adapter_parameters("gates"), "lr": entry_lr * gate_lr_mult, "weight_decay": 0.0,
         "name": "gates"},
    ]
    groups = [g for g in groups if g["params"]]
    for g in groups:
        g["base_lr"] = g["lr"]
    return torch.optim.AdamW(groups, betas=(0.9, 0.95))


def cosine(step, steps, warmup_frac=0.05, min_ratio=0.1):
    w = max(1, int(steps * warmup_frac))
    if step < w:
        return (step + 1) / w
    t = (step - w) / max(1, steps - w)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))


def gate_stats(model: LoopedModel):
    out = {}
    for i, e in enumerate(model.entries):
        out[f"gs{i + 1}"] = torch.tanh(e.g_s).abs().mean().item()  # mean |tanh(g_s)|: how far the carry is open
        out[f"gm{i + 1}"] = e.g_m.abs().mean().item()
    return out


# ---------------- data ----------------

def load_pairs(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def encode_pair(tok, prompt, response, max_len, enable_thinking=False):
    """Chat-format one pair. Labels are -100 on the prompt, so only the response is learned."""
    msgs = [{"role": "user", "content": prompt}]
    kw = {"enable_thinking": enable_thinking} if "qwen3" in (tok.name_or_path or "").lower() else {}
    head = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    p_ids = tok(head, add_special_tokens=False)["input_ids"]
    r_ids = tok(response + (tok.eos_token or ""), add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(r_ids) > max_len:
        return None  # drop over-long rows instead of cutting an answer
    return {"input_ids": p_ids + r_ids, "labels": [-100] * len(p_ids) + r_ids}


def collate(rows, pad_id, device):
    L = max(len(r["input_ids"]) for r in rows)
    ids = torch.full((len(rows), L), pad_id, dtype=torch.long)
    lab = torch.full((len(rows), L), -100, dtype=torch.long)
    mask = torch.zeros((len(rows), L), dtype=torch.long)
    for i, r in enumerate(rows):  # right padding for training
        n = len(r["input_ids"])
        ids[i, :n] = torch.tensor(r["input_ids"])
        lab[i, :n] = torch.tensor(r["labels"])
        mask[i, :n] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device), "labels": lab.to(device)}


# ---------------- loop ----------------

def train(model: LoopedModel, rows, *, steps, batch_size, grad_accum, lr, entry_lr, gate_lr_mult, wd,
          max_train_passes, t2_prob, lam_kl, lam_margin, margin, pad_id, device, out_dir=None, seed=0,
          log_every=10, save_every=0, clip=1.0, log=print):
    rng = random.Random(seed)
    opt = make_optimizer(model, lr, entry_lr, gate_lr_mult, wd)
    model.train()
    history, order, k = [], [], 0
    t0 = time.time()
    for step in range(steps):
        scale = cosine(step, steps)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * scale
        T = 1 if model.cfg.control else sample_T(rng, max_train_passes, t2_prob)
        stats = {}
        for _ in range(grad_accum):
            if k >= len(order):
                order, k = list(range(len(rows))), 0
                rng.shuffle(order)
            batch = collate([rows[i] for i in order[k:k + batch_size]], pad_id, device)
            k += batch_size
            loss, st = loop_loss(model, batch, T, lam_kl, lam_margin, margin)
            (loss / grad_accum).backward()
            for key, v in st.items():
                stats[key] = stats.get(key, 0.0) + v / grad_accum
        params = [p for g in opt.param_groups for p in g["params"]]
        gn = torch.nn.utils.clip_grad_norm_(params, clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        rec = {"step": step + 1, "T": T, "grad_norm": gn, "sec": round(time.time() - t0, 1), **stats,
               **gate_stats(model)}
        if torch.cuda.is_available():
            rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        history.append(rec)
        if (step + 1) % log_every == 0 or step == 0:
            log(json.dumps({k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in rec.items()}))
        if out_dir and save_every and (step + 1) % save_every == 0:
            save(model, out_dir, f"step{step + 1}")
    if out_dir:
        save(model, out_dir, "final")
        with open(os.path.join(out_dir, "history.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in history)
    return history


def save(model: LoopedModel, out_dir, tag):
    d = os.path.join(out_dir, tag)
    os.makedirs(d, exist_ok=True)
    torch.save(model.adapter_state_dict(), os.path.join(d, "adapter.pt"))
    with open(os.path.join(d, "loop_config.json"), "w") as f:
        json.dump(model.cfg.to_dict(), f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="JSONL of {prompt, response}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--core", required=True, help="looped layers as start-end, end exclusive, e.g. 10-18")
    ap.add_argument("--control", action="store_true", help="1-pass control: same LoRA, no loop")
    ap.add_argument("--max-train-passes", type=int, default=3)
    ap.add_argument("--t2-prob", type=float, default=0.65)
    ap.add_argument("--entry-rank", type=int, default=64)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--no-coda-lora", action="store_true")
    ap.add_argument("--no-lora", action="store_true",
                    help="bridges only: no core or coda LoRA, train just the entry blocks and gates")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-5, help="LoRA learning rate")
    ap.add_argument("--entry-lr", type=float, default=1e-4, help="learning rate of A and B")
    ap.add_argument("--gate-lr-mult", type=float, default=20.0, help="gates train at entry_lr times this")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--lam-kl", type=float, default=0.2)
    ap.add_argument("--lam-margin", type=float, default=0.0)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(device)
    c0, c1 = (int(x) for x in a.core.split("-"))
    cfg = LoopConfig(core_start=c0, core_end=c1, max_passes=a.max_train_passes, entry_rank=a.entry_rank,
                     lora_rank=a.lora_rank, coda_lora=not (a.no_coda_lora or a.no_lora), control=a.control,
                     seed=a.seed, **({"lora_targets": ()} if a.no_lora else {}))
    if a.no_lora and a.control:
        raise SystemExit("--no-lora with --control trains nothing; T = 1 is the stock model")
    model = LoopedModel(base, cfg)
    model.gradient_checkpointing = not a.no_grad_ckpt
    pairs = load_pairs(a.data)
    rows = [r for r in (encode_pair(tok, p["prompt"], p["response"], a.max_len) for p in pairs) if r]
    os.makedirs(a.out, exist_ok=True)
    n_train = sum(p.numel() for p in model.adapter_parameters())
    meta = {"args": vars(a), "rows": len(rows), "dropped": len(pairs) - len(rows), "adapter_params": n_train}
    with open(os.path.join(a.out, "run.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))
    train(model, rows, steps=a.steps, batch_size=a.batch_size, grad_accum=a.grad_accum, lr=a.lr,
          entry_lr=a.entry_lr, gate_lr_mult=a.gate_lr_mult, wd=a.wd, max_train_passes=a.max_train_passes,
          t2_prob=a.t2_prob, lam_kl=a.lam_kl, lam_margin=a.lam_margin, margin=a.margin,
          pad_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id, device=device,
          out_dir=a.out, seed=a.seed, save_every=a.save_every)


if __name__ == "__main__":
    main()
