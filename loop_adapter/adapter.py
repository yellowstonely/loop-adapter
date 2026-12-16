"""Loop adapter: run the middle layers of a frozen causal LM more than once.

Layout for a model with layers [0, n):

    prelude = layers [0, core_start)        run once, frozen, no adapter
    core    = layers [core_start, core_end) run T times with shared weights
    coda    = layers [core_end, n)          run once

    a   = prelude(embed(x))                 the anchor, computed once
    s_0 = core(a)                           pass 0: the stock model, no adapter
    x_p = entry_p(a, s_{p-1})               p = 1 .. T-1
    s_p = core_lora(x_p)                    the core with its shared LoRA on
    y   = head(norm(coda_lora(s_{T-1})))    coda LoRA on only when T > 1

The workspace entry (Titus, looped-Qwen v2) is

    s_hat = rms_match(rmsnorm(s), a)
    x     = a + tanh(g_s) * (s_hat - a) + g_m * ([rmsnorm(s); rmsnorm(a)] @ A @ B)

with g_s = g_m = 0 at init, so x = a and every pass repeats pass 0: at init the
looped model returns the stock model's logits exactly, for every T.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

EPS = 1e-6
DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class LoopConfig:
    core_start: int  # first looped layer (0-based)
    core_end: int  # one past the last looped layer
    max_passes: int = 3  # largest T with its own trained entry
    entry_rank: int = 64  # rank r of A (2d, r) and B (r, d)
    lora_rank: int = 16  # rank of the core and coda LoRA
    lora_alpha: float = 32.0  # LoRA scale = alpha / rank
    lora_targets: tuple = DEFAULT_TARGETS  # linear layers that get a LoRA
    coda_lora: bool = True  # also put a LoRA on the coda
    control: bool = False  # 1-pass control: core LoRA on in pass 0, no loop
    seed: int = 0  # init seed for the adapter

    def to_dict(self):
        d = asdict(self)
        d["lora_targets"] = list(self.lora_targets)
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["lora_targets"] = tuple(d.get("lora_targets", DEFAULT_TARGETS))
        return cls(**d)


def _rms(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(x.pow(2).mean(-1, keepdim=True) + EPS)  # (..., 1)


class WorkspaceEntry(nn.Module):
    """Builds the core's input for one extra pass from the anchor a and the last state s."""

    def __init__(self, d: int, rank: int, generator: torch.Generator | None = None):
        super().__init__()
        self.g_s = nn.Parameter(torch.zeros(d))  # carry gate, tanh(0) = 0
        self.g_m = nn.Parameter(torch.zeros(d))  # mixer gate
        a = torch.randn(2 * d, rank, generator=generator) / math.sqrt(2 * d)
        b = torch.randn(rank, d, generator=generator) * 1e-3
        self.A = nn.Parameter(a)  # (2d, r)
        self.B = nn.Parameter(b)  # (r, d)

    def forward(self, anchor: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        af, sf = anchor.float(), s.float()  # fp32 inside
        ns, na = sf / _rms(sf), af / _rms(af)  # RMS-normalised state and anchor
        s_hat = ns * (_rms(af) / _rms(ns))  # state at the anchor's size
        delta = torch.cat([ns, na], dim=-1) @ self.A.float() @ self.B.float()  # (..., d)
        out = af + torch.tanh(self.g_s.float()) * (s_hat - af) + self.g_m.float() * delta
        return out.to(anchor.dtype)


class LoRALinear(nn.Module):
    """A frozen linear layer plus a low-rank update that can be switched on and off."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, generator: torch.Generator | None = None):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        a = torch.empty(base.in_features, rank)
        bound = 1.0 / math.sqrt(base.in_features)
        a.uniform_(-bound, bound, generator=generator)
        w = getattr(base, "weight", None)
        # a quantized layer stores packed integers: keep the LoRA in its compute dtype instead
        dtype = w.dtype if w is not None and w.dtype.is_floating_point else getattr(base, "compute_dtype", torch.bfloat16)
        self.lora_A = nn.Parameter(a.to(dtype))  # (in, r)
        self.lora_B = nn.Parameter(torch.zeros(rank, base.out_features, dtype=dtype))  # (r, out), zero init
        self.active = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.active:
            y = y + ((x.to(self.lora_A.dtype) @ self.lora_A) @ self.lora_B * self.scale).to(y.dtype)
        return y


def _wrap_lora(layer: nn.Module, cfg: LoopConfig, gen: torch.Generator) -> list[LoRALinear]:
    """Replace the target linear layers inside one decoder layer with LoRALinear (none when lora_rank is 0)."""
    wrapped = []
    if cfg.lora_rank == 0:  # bridges only: the loop trains just the workspace entries and gates
        return wrapped
    for name, module in list(layer.named_modules()):
        for child_name, child in list(module.named_children()):
            # nn.Linear, or a quantized replacement that keeps in_features / out_features
            linear_like = isinstance(child, nn.Linear) or (
                hasattr(child, "in_features") and hasattr(child, "out_features"))
            if linear_like and child_name in cfg.lora_targets:
                dev = next(child.parameters(), torch.empty(0)).device
                lora = LoRALinear(child, cfg.lora_rank, cfg.lora_alpha, gen)
                lora.lora_A.data, lora.lora_B.data = lora.lora_A.data.to(dev), lora.lora_B.data.to(dev)
                setattr(module, child_name, lora)
                wrapped.append(lora)
    return wrapped


class LoopedModel(nn.Module):
    """Wraps a Hugging Face decoder-only causal LM (Llama / Qwen2 / Qwen3 style)."""

    def __init__(self, base: nn.Module, cfg: LoopConfig):
        super().__init__()
        self.base = base
        self.cfg = cfg
        inner = base.model
        n = len(inner.layers)
        if not (0 < cfg.core_start < cfg.core_end <= n):
            raise ValueError(f"need 0 < core_start < core_end <= {n}, got {cfg.core_start}, {cfg.core_end}")
        if cfg.max_passes < 1:
            raise ValueError("max_passes >= 1")
        for p in base.parameters():
            p.requires_grad_(False)  # the base model stays frozen
        d = base.config.hidden_size
        gen = torch.Generator().manual_seed(cfg.seed)
        dev = next(base.parameters()).device
        self.entries = nn.ModuleList(
            WorkspaceEntry(d, cfg.entry_rank, gen).to(dev) for _ in range(max(cfg.max_passes - 1, 0))
        )
        self.core_loras = [m for i in range(cfg.core_start, cfg.core_end) for m in _wrap_lora(inner.layers[i], cfg, gen)]
        coda = range(cfg.core_end, n) if cfg.coda_lora else range(0)
        self.coda_loras = [m for i in coda for m in _wrap_lora(inner.layers[i], cfg, gen)]
        self.gradient_checkpointing = False

    # ---------- parameters ----------
    def adapter_parameters(self, group: str | None = None):
        """Trainable parameters. group: 'gates' (g_s, g_m), 'entry' (A, B), 'lora', or None for all."""
        out = []
        for e in self.entries:
            if group in (None, "gates"):
                out += [e.g_s, e.g_m]
            if group in (None, "entry"):
                out += [e.A, e.B]
        if group in (None, "lora"):
            for m in self.core_loras + self.coda_loras:
                out += [m.lora_A, m.lora_B]
        return out

    def adapter_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if "lora_" in k or k.startswith("entries.")}

    def load_adapter_state_dict(self, sd):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad = [k for k in missing if "lora_" in k or k.startswith("entries.")]
        if bad or unexpected:
            raise KeyError(f"adapter mismatch: missing {bad[:5]}, unexpected {list(unexpected)[:5]}")

    # ---------- forward ----------
    def _set(self, loras, on: bool):
        for m in loras:
            m.active = on

    def _run(self, layer, h, kw, train_grad: bool):
        if self.gradient_checkpointing and train_grad and torch.is_grad_enabled():
            # The recompute runs during backward, after the LoRA switches have moved on,
            # so record this call's switch states and restore them inside the recompute.
            loras = [m for m in layer.modules() if isinstance(m, LoRALinear)]
            states = [m.active for m in loras]

            def fn(x):
                saved = [m.active for m in loras]
                for m, on in zip(loras, states):
                    m.active = on
                try:
                    return layer(x, **kw)
                finally:
                    for m, on in zip(loras, saved):
                        m.active = on

            return checkpoint(fn, h, use_reentrant=False)
        return layer(h, **kw)

    def _layer_kw(self, layer, masks, pos_emb, pos_ids, cache, use_cache):
        attn = layer.self_attn
        mask = masks[getattr(attn, "layer_type", None) or "full_attention"]
        return dict(attention_mask=mask, position_embeddings=pos_emb, position_ids=pos_ids,
                    cache=cache, use_cache=use_cache)

    def forward(self, input_ids, attention_mask=None, T: int = 1, position_ids=None, cache=None,
                use_cache: bool = False, return_teacher: bool = False, return_hidden: bool = False):
        """Logits (B, L, V) after T passes. return_teacher also gives the stock model's logits (no grad).
        return_hidden gives the final normed hidden states (B, L, d) instead of logits, so a loss can
        apply the LM head to the supervised positions only.

        With a cache, every pass of a core layer gets its own cache slot, at index
        n + (p - 1) * n_core + j for pass p >= 1, so passes never overwrite each other.
        """
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        cfg, inner = self.cfg, self.base.model
        if cfg.control and T != 1:
            raise ValueError("a control model runs with T = 1")
        if T < 1:
            raise ValueError("T >= 1")
        layers, n = inner.layers, len(inner.layers)
        n_core = cfg.core_end - cfg.core_start
        h = inner.embed_tokens(input_ids)  # (B, L, d)
        if position_ids is None:
            past = cache.get_seq_length() if cache is not None else 0
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, -h.shape[1]:]
            else:
                position_ids = (torch.arange(h.shape[1], device=h.device) + past).unsqueeze(0)
        mk = dict(config=self.base.config, inputs_embeds=h, attention_mask=attention_mask, cache=cache,
                  position_ids=position_ids)
        masks = {"full_attention": create_causal_mask(**mk)}
        if getattr(inner, "has_sliding_layers", False):
            masks["sliding_attention"] = create_sliding_window_causal_mask(**mk)
        pos_emb = inner.rotary_emb(h, position_ids)

        def run_layers(idx, x, grad, slot_offset=None):
            for j, i in enumerate(idx):
                layer = layers[i]
                kw = self._layer_kw(layer, masks, pos_emb, position_ids, cache, use_cache)
                if slot_offset is None:
                    x = self._run(layer, x, kw, grad)
                else:  # extra pass: give this pass its own cache slot
                    attn, old = layer.self_attn, layer.self_attn.layer_idx
                    attn.layer_idx = slot_offset + j
                    try:
                        x = self._run(layer, x, kw, grad)
                    finally:
                        attn.layer_idx = old
            return x

        prelude = range(0, cfg.core_start)
        core = range(cfg.core_start, cfg.core_end)
        coda = range(cfg.core_end, n)
        self._set(self.core_loras, cfg.control)
        self._set(self.coda_loras, cfg.control)
        # Stem: prelude and pass 0 are frozen and carry no adapter, so they need no gradient (except the control).
        with torch.set_grad_enabled(torch.is_grad_enabled() and cfg.control):
            a = run_layers(prelude, h, False)
            s = run_layers(core, a, cfg.control)
        teacher = None
        if return_teacher and not cfg.control:
            with torch.no_grad():  # the stock model's own output: coda without LoRA
                teacher = inner.norm(run_layers(coda, s, False))
                teacher = teacher if return_hidden else self.base.lm_head(teacher)
        if T > 1:
            self._set(self.core_loras, True)
            for p in range(1, T):
                entry = self.entries[min(p, len(self.entries)) - 1]  # passes beyond training reuse the last entry
                s = run_layers(core, entry(a, s), True, slot_offset=n + (p - 1) * n_core)
            self._set(self.coda_loras, True)
        y = run_layers(coda, s, True)
        y = inner.norm(y)
        logits = y if return_hidden else self.base.lm_head(y)
        self._set(self.core_loras + self.coda_loras, False)
        return (logits, teacher) if return_teacher else logits

    @torch.no_grad()
    def stock_logits(self, input_ids, attention_mask=None, return_hidden=False):
        """The frozen base model's logits, with every adapter switched off."""
        control = self.cfg.control
        self.cfg.control = False
        try:
            return self.forward(input_ids, attention_mask=attention_mask, T=1, return_hidden=return_hidden)
        finally:
            self.cfg.control = control

    # ---------- generation ----------
    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, T: int = 1, max_new_tokens: int = 256,
                 temperature: float = 0.0, top_p: float = 1.0, eos_token_id=None, generator=None):
        """Batched decoding with a KV cache. Pad on the left. Returns the new tokens (B, <= max_new_tokens)."""
        from transformers import DynamicCache

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        eos = set([eos_token_id] if isinstance(eos_token_id, int) else (eos_token_id or []))
        cache = DynamicCache()  # grows a slot for every layer index it sees
        pad = next(iter(eos)) if eos else 0
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        out, ids, mask = [], input_ids, attention_mask
        for _ in range(max_new_tokens):
            # lm_head on the last position only: the full prefill logits (B x prompt x vocab) can take gigabytes
            h = self.forward(ids, attention_mask=mask, T=T, cache=cache, use_cache=True, return_hidden=True)
            logits = self.base.lm_head(h[:, -1]).float()
            nxt = _sample(logits, temperature, top_p, generator)
            nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
            out.append(nxt)
            done |= torch.isin(nxt, torch.tensor(sorted(eos), device=nxt.device)) if eos else done
            if done.all():
                break
            ids = nxt[:, None]
            mask = torch.cat([mask, torch.ones_like(ids)], dim=1)
        return torch.stack(out, dim=1)


def _sample(logits, temperature, top_p, generator):
    if temperature <= 0:
        return logits.argmax(-1)
    probs = F.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sp, si = probs.sort(-1, descending=True)
        keep = sp.cumsum(-1) - sp < top_p  # keep tokens until the mass reaches top_p
        sp = sp * keep
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
    return torch.multinomial(probs / probs.sum(-1, keepdim=True), 1, generator=generator).squeeze(-1)
