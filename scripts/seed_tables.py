"""Markdown tables for results/seeds/README.md: per-seed accuracy, mean ± sd, and paired sign tests pooled over seeds.

python scripts/seed_tables.py --seeds 0 1 2
Reads runs/<tag>-1b/eval and runs/<tag>-grpo/eval (results.jsonl + summary.json per arm).
"""
import argparse
import json
import math
import os
import statistics

BENCHES = {"gsm8k": "GSM8K", "math500": "MATH-500"}


def arms(tag):
    b, g = f"runs/{tag}-1b/eval", f"runs/{tag}-grpo/eval"
    return {  # label -> eval dir pattern; stock does not depend on the seed
        "stock": f"{b}/{{bench}}/stock-2048",
        "1b control": f"{b}/{{bench}}/control-s{{s}}",
        "1b loop T=2": f"{b}/{{bench}}/loop-T2-s{{s}}",
        "1b loop T=3": f"{b}/{{bench}}/loop-T3-s{{s}}",
        "GRPO control": f"{g}/{{bench}}/control-s{{s}}",
        "GRPO loop T=2": f"{g}/{{bench}}/loop-T2-s{{s}}",
        "GRPO loop T=3": f"{g}/{{bench}}/loop-T3-s{{s}}",
    }


def load(d):
    if not os.path.exists(f"{d}/results.jsonl"):
        return None
    return {r["id"]: r["correct"] for r in map(json.loads, open(f"{d}/results.jsonl"))}


def sign_p(plus, minus):
    n, k = plus + minus, min(plus, minus)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="Qwen3-1.7B")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    A = arms(a.tag)
    res = {(bench, lab, s): load(d.format(bench=bench, s=s))
           for bench in BENCHES for lab, d in A.items() for s in a.seeds}

    head = " | ".join(f"seed {s}" for s in a.seeds)
    print(f"| bench | arm | {head} | mean ± sd |\n|---|---|{'---|' * len(a.seeds)}---|")
    for bench, bn in BENCHES.items():
        for i, lab in enumerate(A):
            accs = [None if res[bench, lab, s] is None else statistics.mean(res[bench, lab, s].values()) for s in a.seeds]
            got = [x for x in accs if x is not None]
            cells = " | ".join("–" if x is None else f"{x:.3f}" for x in accs)
            ms = f"{statistics.mean(got):.3f} ± {statistics.stdev(got):.3f}" if len(got) > 1 else "–"
            if lab == "stock":
                cells, ms = " | ".join(f"{got[0]:.3f}" for _ in a.seeds), f"{got[0]:.3f}"
            print(f"| {bn if i == 0 else ''} | {lab} | {cells} | {ms} |")

    pairs = [("1b loop T=3", "1b control"), ("1b loop T=3", "stock"), ("GRPO loop T=3", "GRPO control"),
             ("GRPO loop T=3", "stock"), ("GRPO loop T=2", "GRPO control"), ("GRPO control", "1b control")]
    print("\n| bench | comparison | seeds | + | − | p |\n|---|---|---|---|---|---|")
    for bench, bn in BENCHES.items():
        for x, y in pairs:
            plus = minus = 0
            used = []
            for s in a.seeds:
                X, Y = res[bench, x, s], res[bench, y, s]
                if X is None or Y is None:
                    continue
                used.append(str(s))
                plus += sum(X[i] and not Y[i] for i in X)
                minus += sum(Y[i] and not X[i] for i in X)
            if used:
                print(f"| {bn} | {x} vs {y} | {','.join(used)} | {plus} | {minus} | {sign_p(plus, minus):.2g} |")


if __name__ == "__main__":
    main()
