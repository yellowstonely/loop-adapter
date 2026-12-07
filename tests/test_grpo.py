import torch

from loop_adapter import LoopConfig, LoopedModel
from loop_adapter.grpo import answer_logprobs, group_advantages, grpo, strip_answer
from test_adapter import tiny



def test_group_advantages():
    assert group_advantages([1.0, 1.0, 1.0]) is None
    a = group_advantages([1.0, 0.0, 0.0, 1.0])
    assert abs(sum(a)) < 1e-6 and a[0] > 0 > a[1]


def test_strip_answer():
    assert strip_answer([4, 5, 2, 9], {2}) == ([4, 5, 2], True)
    assert strip_answer([4, 5], {2}) == ([4, 5], False)


def test_answer_logprobs_match_full_forward():
    m = LoopedModel(tiny(), LoopConfig(core_start=2, core_end=4))
    with torch.no_grad():
        for e in m.entries:
            e.g_s.fill_(0.4)
    p, a = torch.tensor([3, 9, 11, 4]), torch.tensor([8, 1, 5])
    with torch.no_grad():
        lp, n = answer_logprobs(m, p, a, T=3)
        full = torch.log_softmax(m(torch.cat([p, a])[None], T=3)[0].float(), -1)
        ref = sum(full[3 + k, a[k]] for k in range(3))
    assert n == 3 and torch.allclose(lp, ref, atol=1e-5)


def _run(control, steps, model=None):
    m = model or LoopedModel(tiny(seed=1), LoopConfig(core_start=2, core_end=4, control=control))
    probs = [{"question": [3 + i, 4 + i], "gold": None} for i in range(8)]
    reward = lambda ids, gold: float(bool(ids) and ids[0] % 2 == 0)  # toy: first answer token is even
    return grpo(m, probs, reward, encode_prompt=lambda q: q, decode=lambda ids: ids, steps=steps,
                prompts_per_step=4, group_size=8, max_new_tokens=3, temperature=1.0, lr=3e-2, entry_lr=3e-2,
                gate_lr_mult=5, wd=0.0, max_passes=3, eos_ids=[2], device="cpu", seed=0, log=lambda s: None)


def test_grpo_moves_policy_toward_reward():
    torch.manual_seed(0)
    m = LoopedModel(tiny(seed=1), LoopConfig(core_start=2, core_end=4))

    def p_even():
        with torch.no_grad():
            return torch.softmax(m(torch.tensor([[3, 4]]), T=2)[0, -1].float(), -1)[0::2].sum().item()

    before = p_even()
    h = _run(False, 30, model=m)
    assert p_even() > before + 0.03
    assert all(r["T"] in (2, 3) for r in h)
    assert h[-1]["gs1"] > 0  # the gates move under RL too


def test_grpo_control_uses_one_pass():
    h = _run(True, 3)
    assert all(r["T"] == 1 for r in h)
