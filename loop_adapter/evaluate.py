"""Evaluate one arm (stock, 1-pass control, or a loop with T passes) on GSM8K or MATH-500.

Arms:
    stock        --T 1, no adapter
    control      --adapter <control run> --T 1
    loop T=2/3   --adapter <loop run> --T 2 (or 3)
    more tokens  --T 1 --max-new-tokens <larger>: the compute-matched baseline
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from .adapter import LoopConfig, LoopedModel
from .grading import PROMPT_SUFFIX, check_gsm8k, check_math, gsm8k_gold


def load_bench(name: str, limit: int | None):
    from datasets import load_dataset

    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        items = [{"id": i, "question": r["question"], "gold": gsm8k_gold(r["answer"])} for i, r in enumerate(ds)]
    elif name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        items = [{"id": r["unique_id"], "question": r["problem"], "gold": r["answer"]} for r in ds]
    else:
        raise ValueError(name)
    return items[:limit] if limit else items


def build_model(model_name, adapter, dtype, device):
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, dtype)).to(device).eval()
    if adapter:
        with open(os.path.join(adapter, "loop_config.json")) as f:
            cfg = LoopConfig.from_dict(json.load(f))
        m = LoopedModel(base, cfg)
        m.load_adapter_state_dict(torch.load(os.path.join(adapter, "adapter.pt"), map_location=device))
    else:  # stock: a loop wrapper with closed gates is the stock model exactly
        n = base.config.num_hidden_layers
        m = LoopedModel(base, LoopConfig(core_start=1, core_end=n, max_passes=1))
    return m.eval()


def generate_split(m, tok, prompts, device, **kw):
    """Generate for a batch; on CUDA out-of-memory, halve the batch and retry. Each extra pass keeps its own
    KV cache, so T = 3 at 2,048 new tokens needs about half the batch that T = 1 does."""
    try:
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        return m.generate(enc["input_ids"], enc["attention_mask"], **kw).tolist()
    except torch.OutOfMemoryError:
        if len(prompts) == 1:
            raise
    # Retry outside the except block: inside it the exception's traceback keeps the failed attempt's KV cache alive.
    torch.cuda.empty_cache()
    h = len(prompts) // 2
    return generate_split(m, tok, prompts[:h], device, **kw) + generate_split(m, tok, prompts[h:], device, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="directory with adapter.pt and loop_config.json")
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--bench", choices=["gsm8k", "math500"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args(argv)

    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    m = build_model(a.model, a.adapter, a.dtype, device)
    items = load_bench(a.bench, a.limit)
    kw = {"enable_thinking": False} if "qwen3" in a.model.lower() else {}
    prompts = [tok.apply_chat_template([{"role": "user", "content": it["question"] + PROMPT_SUFFIX}],
                                       tokenize=False, add_generation_prompt=True, **kw) for it in items]
    order = sorted(range(len(items)), key=lambda i: len(prompts[i]))  # similar lengths in a batch
    check = check_gsm8k if a.bench == "gsm8k" else check_math
    eos = [t for t in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(t, int) and t >= 0]
    gen = torch.Generator(device=device).manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    results, t0 = [], time.time()
    for b in range(0, len(order), a.batch_size):
        idx = order[b:b + a.batch_size]
        new = generate_split(m, tok, [prompts[i] for i in idx], device, T=a.T, max_new_tokens=a.max_new_tokens,
                             temperature=a.temperature, eos_token_id=eos, generator=gen)
        for row, i in zip(new, idx):
            n_tok = next((k + 1 for k, t in enumerate(row) if t in eos), len(row))
            text = tok.decode(row[:n_tok], skip_special_tokens=True)
            results.append({"id": items[i]["id"], "correct": check(text, items[i]["gold"]), "tokens": n_tok,
                            "capped": n_tok >= a.max_new_tokens, "gold": items[i]["gold"], "response": text})
        done = len(results)
        print(json.dumps({"done": done, "acc": round(sum(r["correct"] for r in results) / done, 4),
                          "sec": round(time.time() - t0)}), flush=True)
    cfg = m.cfg
    n_layers = m.base.config.num_hidden_layers
    layer_apps = n_layers + (a.T - 1) * (cfg.core_end - cfg.core_start)
    acc = sum(r["correct"] for r in results) / len(results)
    mean_tok = sum(r["tokens"] for r in results) / len(results)
    summary = {"model": a.model, "adapter": a.adapter, "T": a.T, "bench": a.bench, "n": len(results),
               "accuracy": acc, "mean_tokens": mean_tok, "capped": sum(r["capped"] for r in results),
               "layer_applications_per_token": layer_apps,
               "relative_compute": mean_tok * layer_apps / n_layers,  # in stock-token units
               "max_new_tokens": a.max_new_tokens, "temperature": a.temperature, "seed": a.seed,
               "seconds": round(time.time() - t0)}
    with open(os.path.join(a.out, "results.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in results)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
