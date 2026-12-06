from loop_adapter.grading import check_gsm8k, check_math, gsm8k_gold, last_boxed


def test_last_boxed_nested():
    assert last_boxed("x \\boxed{1} then \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert last_boxed("no box") is None


def test_gsm8k():
    assert gsm8k_gold("blah\n#### 1,234") == "1234"
    assert check_gsm8k("so \\boxed{1,234}", "1234")
    assert check_gsm8k("the answer is 42.", "42")
    assert not check_gsm8k("\\boxed{41}", "42")


def test_math():
    assert check_math("\\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}")
    assert not check_math("\\boxed{3}", "\\frac{1}{2}")
