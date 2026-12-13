"""mcnemar.py — McNemar's test on the two arms' paired correctness.

The Week-1 research question: does rule-based retry change verdicts?
McNemar compares arm A vs arm B on the same claims using only the
discordant pairs (A right/B wrong vs A wrong/B right).
"""
from scipy.stats import binomtest


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact McNemar test on two paired correctness vectors."""
    assert len(a) == len(b) and len(a) > 0
    n01 = sum(1 for x, y in zip(a, b) if not x and y)   # A wrong, B right
    n10 = sum(1 for x, y in zip(a, b) if x and not y)   # A right, B wrong
    n = n01 + n10
    if n == 0:
        return {"n01": 0, "n10": 0, "p_value": 1.0}
    # scipy's binomtest defaults to a two-sided exact p-value already.
    # Doubling it again is incorrect (for 2 wins and 0 losses it would report
    # 1.0 instead of the exact McNemar value 0.5).
    p = binomtest(min(n01, n10), n, 0.5).pvalue
    return {"n01": n01, "n10": n10, "p_value": round(p, 4)}
