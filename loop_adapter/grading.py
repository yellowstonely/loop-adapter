"""Answer extraction and checking for GSM8K and MATH-style problems."""

from __future__ import annotations

import re

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, with nested braces."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
        k += 1
    return None


def _num(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip()
    s = re.sub(r"\\text\{[^}]*\}", "", s).strip().rstrip(".")
    m = re.fullmatch(r"-?\d+(\.\d+)?", s)
    return float(s) if m else None


def gsm8k_gold(answer_field: str) -> str:
    return answer_field.split("####")[-1].strip().replace(",", "")


def check_gsm8k(response: str, gold: str) -> bool:
    pred = last_boxed(response)
    if pred is None:  # fall back to the last number in the text
        nums = re.findall(r"-?\d[\d,]*\.?\d*", response)
        pred = nums[-1] if nums else None
    if pred is None:
        return False
    a, b = _num(pred), _num(gold)
    return a is not None and b is not None and abs(a - b) < 1e-6


def check_math(response: str, gold: str) -> bool:
    """Uses math-verify (Hugging Face) when installed, else a string match after light normalisation."""
    pred = last_boxed(response)
    if pred is None:
        return False
    try:
        from math_verify import parse, verify

        return bool(verify(parse("$" + gold + "$"), parse("$" + pred + "$")))
    except ImportError:
        return _norm(pred) == _norm(gold)


def _norm(s: str) -> str:
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("dfrac", "frac")
    s = s.replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "").replace("\\$", "")
    return re.sub(r"\s+", "", s).rstrip(".")
