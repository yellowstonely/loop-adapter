import copy

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from loop_adapter import LoopConfig, LoopedModel


def tiny(seed=0, attn="eager"):
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128)
    cfg._attn_implementation = attn
    return Qwen3ForCausalLM(cfg).eval()


def ids(b=2, l=12, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 97, (b, l), generator=g)


@pytest.mark.parametrize("T", [1, 2, 3, 5])
def test_init_equals_stock(T):
    base = tiny()
    x = ids()
    with torch.no_grad():
        ref = base(x).logits
    m = LoopedModel(copy.deepcopy(base), LoopConfig(core_start=2, core_end=4))
    with torch.no_grad():
        out = m(x, T=T)
    assert torch.equal(out, ref)  # bit for bit: zero gates, zero LoRA B


def test_teacher_is_stock():
    base = tiny()
    x = ids()
    with torch.no_grad():
        ref = base(x).logits
    m = LoopedModel(copy.deepcopy(base), LoopConfig(core_start=2, core_end=4))
    _, teacher = m(x, T=2, return_teacher=True)
    assert torch.equal(teacher, ref)


@pytest.mark.parametrize("T", [2, 3])
def test_only_adapter_trains_and_last_gate_gets_gradient(T):
    m = LoopedModel(tiny(), LoopConfig(core_start=2, core_end=4))
    m.train()
    x = ids()
    loss = torch.nn.functional.cross_entropy(m(x, T=T)[:, :-1].reshape(-1, 97), x[:, 1:].reshape(-1))
    loss.backward()
    assert all(p.grad is None for p in m.base.parameters() if not p.requires_grad)
    last = m.entries[T - 2]  # the entry of the last pass
    assert last.g_s.grad.abs().sum() > 0  # its gates move at step 0
    assert last.g_m.grad.abs().sum() > 0
    if T == 3:
        # with closed gates the last pass ignores s_1, so the first entry gets no gradient yet:
        # entry 1 is trained by the T = 2 steps
        assert m.entries[0].g_s.grad is None or m.entries[0].g_s.grad.abs().sum() == 0
    assert any(l.lora_B.grad.abs().sum() > 0 for l in m.core_loras)


def test_loop_changes_output_once_gates_open():
    m = LoopedModel(tiny(), LoopConfig(core_start=2, core_end=4))
    x = ids()
    with torch.no_grad():
        for e in m.entries:
            e.g_s.fill_(0.5)
        assert not torch.allclose(m(x, T=1), m(x, T=2))


def test_cache_matches_full_forward():
    m = LoopedModel(tiny(), LoopConfig(core_start=2, core_end=4))
    with torch.no_grad():
        for e in m.entries:
            e.g_s.fill_(0.7)
            e.g_m.fill_(0.3)
        for l in m.core_loras + m.coda_loras:
            l.lora_B.normal_(0, 0.05)
    x = ids(b=1, l=8)
    for T in (1, 2, 3):
        new = m.generate(x, T=T, max_new_tokens=5)  # greedy with a cache
        seq = x
        for _ in range(5):  # greedy without a cache
            with torch.no_grad():
                nxt = m(seq, T=T)[:, -1].argmax(-1, keepdim=True)
            seq = torch.cat([seq, nxt], 1)
        assert torch.equal(new, seq[:, 8:]), T


def test_left_padding_matches_unpadded():
    m = LoopedModel(tiny(), LoopConfig(core_start=2, core_end=4))
    with torch.no_grad():
        for e in m.entries:
            e.g_s.fill_(0.7)
    a, b = ids(b=1, l=8, seed=2), ids(b=1, l=5, seed=3)
    batch = torch.cat([a, torch.cat([torch.zeros(1, 3, dtype=torch.long), b], 1)])
    mask = torch.ones_like(batch)
    mask[1, :3] = 0
    out = m.generate(batch, attention_mask=mask, T=2, max_new_tokens=4)
    assert torch.equal(out[0], m.generate(a, T=2, max_new_tokens=4)[0])
    assert torch.equal(out[1], m.generate(b, T=2, max_new_tokens=4)[0])


def test_control_runs_lora_in_pass_zero():
    m = LoopedModel(tiny(), LoopConfig(core_start=2, core_end=4, control=True))
    x = ids()
    with torch.no_grad():
        stock = m(x)
        for l in m.core_loras:
            l.lora_B.normal_(0, 0.05)
        assert not torch.allclose(m(x), stock)
    with pytest.raises(ValueError):
        m(x, T=2)


def test_adapter_state_roundtrip():
    m = LoopedModel(tiny(), LoopConfig(core_start=2, core_end=4))
    with torch.no_grad():
        for e in m.entries:
            e.g_s.fill_(0.3)
    sd = m.adapter_state_dict()
    assert sd and all("lora_" in k or k.startswith("entries.") for k in sd)
    m2 = LoopedModel(tiny(), LoopConfig(core_start=2, core_end=4))
    m2.load_adapter_state_dict(sd)
    x = ids()
    with torch.no_grad():
        assert torch.equal(m(x, T=2), m2(x, T=2))


def test_init_equals_stock_sdpa():
    base = tiny(attn="sdpa")
    x = ids()
    with torch.no_grad():
        ref = base(x).logits
        m = LoopedModel(copy.deepcopy(base), LoopConfig(core_start=2, core_end=4))
        assert torch.equal(m(x, T=3), ref)


def test_bridges_only_trains_just_entry_and_gates():
    m = LoopedModel(tiny(), LoopConfig(core_start=2, core_end=4, lora_targets=(), coda_lora=False))
    assert not m.core_loras and not m.coda_loras
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert names and all("lora" not in n.lower() for n in names)
    x = torch.randint(0, 64, (2, 7))
    with torch.no_grad():
        stock = m.stock_logits(x)
        assert torch.allclose(m(x, T=1), stock, atol=1e-5)  # no LoRA: one pass is the stock model
def test_bridges_only_has_no_lora_and_t1_is_stock():
    base = tiny()
    x = ids()
    with torch.no_grad():
        ref = base(x).logits
    m = LoopedModel(copy.deepcopy(base), LoopConfig(core_start=2, core_end=4, lora_rank=0, coda_lora=False))
    assert m.adapter_parameters("lora") == [] and all(k.startswith("entries.") for k in m.adapter_state_dict())
    with torch.no_grad():
        for e in m.entries:
            e.g_s.fill_(0.5)
        assert torch.equal(m(x, T=1), ref)  # nothing but the bridges, which act only from pass 2
        assert not torch.allclose(m(x, T=2), ref)
