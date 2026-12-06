"""Self-distilled SFT data: the stock model's own correct solutions (rejection sampling).

Samples k solutions per training problem from the frozen base model with vLLM, keeps the
problems with at least one correct solution, and writes one correct solution per problem.
Training on the model's own answers adds no outside knowledge, so a gain from the loop
cannot come from a stronger teacher.

    python scripts/gen_traces.py --model Qwen/Qwen3-4B --out data/qwen3-4b.jsonl
"""

import argparse
import json
import random

from loop_adapter.grading import PROMPT_SUFFIX, check_gsm8k, check_math, gsm8k_gold, last_boxed

MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                 "prealgebra", "precalculus"]


def problems(max_math_level):
    from datasets import load_dataset

    out = []
    for r in load_dataset("openai/gsm8k", "main", split="train"):
        out.append({"src": "gsm8k", "question": r["question"], "gold": gsm8k_gold(r["answer"])})
    for s in MATH_SUBJECTS:
        for r in load_dataset("EleutherAI/hendrycks_math", s, split="train"):
            lvl = r["level"].replace("Level ", "")
            if lvl.isdigit() and int(lvl) <= max_math_level and last_boxed(r["solution"]):
                out.append({"src": "math", "question": r["problem"], "gold": last_boxed(r["solution"])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--max-math-level", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    rng = random.Random(a.seed)
    items = problems(a.max_math_level)
    rng.shuffle(items)
    items = items[:a.limit] if a.limit else items
    llm = LLM(a.model, gpu_memory_utilization=a.gpu_mem, seed=a.seed, max_model_len=2048)
    tok = llm.get_tokenizer()
    kw = {"enable_thinking": False} if "qwen3" in a.model.lower() else {}
    prompts = [tok.apply_chat_template([{"role": "user", "content": it["question"] + PROMPT_SUFFIX}],
                                       tokenize=False, add_generation_prompt=True, **kw) for it in items]
    sp = SamplingParams(n=a.k, temperature=a.temperature, top_p=0.95, max_tokens=a.max_tokens, seed=a.seed)
    outs = llm.generate(prompts, sp)
    kept, stats = [], {"problems": len(items), "solved": 0, "pass_rate": 0.0}
    n_ok = 0
    with open(a.out, "w") as f:
        for it, o in zip(items, outs):
            check = check_gsm8k if it["src"] == "gsm8k" else check_math
            good = [c.text for c in o.outputs if c.finish_reason == "stop" and check(c.text, it["gold"])]
            n_ok += len(good)
            if good:
                stats["solved"] += 1
                row = {"src": it["src"], "prompt": it["question"] + PROMPT_SUFFIX, "response": rng.choice(good),
                       "gold": it["gold"], "pass_k": len(good) / a.k}
                f.write(json.dumps(row) + "\n")
    stats["pass_rate"] = n_ok / (len(items) * a.k)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
