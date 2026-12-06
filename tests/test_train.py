import random

import torch

from loop_adapter import LoopConfig, LoopedModel
from loop_adapter.train import collate, sample_T, train
from test_adapter import tiny


def rows(n=16, seed=0):
    g = random.Random(seed)
    out = []
    for _ in range(n):  # toy task: response repeats the prompt
        p = [g.randrange(3, 97) for _ in range(5)]
        out.append({"input_ids": p + p, "labels": [-100] * 5 + p})
    return out


def test_sample_T():
    r = random.Random(0)
    ts = [sample_T(r, 3, 0.65) for _ in range(2000)]
    assert set(ts) == {2, 3} and abs(ts.count(2) / 2000 - 0.65) < 0.04


def test_training_opens_gates_and_lowers_loss():
    m = LoopedModel(tiny(), LoopConfig(core_start=2, core_end=4))
    data = rows()
    hist = train(m, data, steps=40, batch_size=8, grad_accum=1, lr=3e-3, entry_lr=3e-3, gate_lr_mult=5,
                 wd=0.0, max_train_passes=3, t2_prob=0.65, lam_kl=0.0, lam_margin=0.0, margin=0.0,
                 pad_id=0, device="cpu", log=lambda s: None)
    assert hist[-1]["ce"] < hist[0]["ce"]
    assert hist[-1]["gs1"] > 0.01  # the carry gate has opened


def test_control_trains():
    m = LoopedModel(tiny(), LoopConfig(core_start=2, core_end=4, control=True))
    hist = train(m, rows(), steps=20, batch_size=8, grad_accum=1, lr=3e-3, entry_lr=3e-3, gate_lr_mult=5,
                 wd=0.0, max_train_passes=3, t2_prob=0.65, lam_kl=0.2, lam_margin=0.0, margin=0.0,
                 pad_id=0, device="cpu", log=lambda s: None)
    assert all(h["T"] == 1 for h in hist) and hist[-1]["ce"] < hist[0]["ce"]


def test_grad_checkpointing_same_gradients():
    data = collate(rows(4), 0, "cpu")
    grads = []
    for ckpt in (False, True):
        m = LoopedModel(tiny(), LoopConfig(core_start=2, core_end=4))
        with torch.no_grad():
            for e in m.entries:
                e.g_s.fill_(0.3)
        m.gradient_checkpointing = ckpt
        m.train()
        out = m(data["input_ids"], attention_mask=data["attention_mask"], T=3)
        out.float().pow(2).mean().backward()
        grads.append(torch.cat([p.grad.flatten() for p in m.adapter_parameters() if p.grad is not None]))
    assert torch.allclose(grads[0], grads[1], atol=1e-6)
