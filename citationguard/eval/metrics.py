"""metrics.py — accuracy, macro-F1, confusion matrix, error breakdown.

Evaluated two ways, both reported:
  strict  — 3-way match against gold (supported / partially / unsupported)
  lenient — partially counts as correct for either supported or unsupported
            gold (the interesting boundary is "did it find the problem?")
"""
import json
import math
from collections import Counter

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

LABELS = ["supported", "partially", "unsupported"]


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for a binomial accuracy estimate."""
    if total <= 0 or not 0 <= correct <= total:
        raise ValueError("correct/total must satisfy 0 <= correct <= total and total > 0")
    p = correct / total
    z2 = z * z
    denominator = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def load_results(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def lenient_correct(r: dict) -> bool:
    if r["verdict"] == r["gold"]:
        return True
    return r["verdict"] == "partially" and r["gold"] in ("supported", "unsupported")


def evaluate(results: list[dict], name: str) -> dict:
    y_gold = [r["gold"] for r in results]
    y_pred = [r["verdict"] for r in results]

    acc = sum(a == b for a, b in zip(y_pred, y_gold)) / len(results)
    accuracy_ci95 = wilson_interval(sum(a == b for a, b in zip(y_pred, y_gold)), len(results))
    acc_lenient = sum(map(lenient_correct, results)) / len(results)

    # binary "problem detection": did we flag a claim that isn't fully supported?
    def flag(v): return v in ("partially", "unsupported")
    tp = sum(flag(p) and flag(g) for p, g in zip(y_pred, y_gold))
    fp = sum(flag(p) and not flag(g) for p, g in zip(y_pred, y_gold))
    fn = sum(not flag(p) and flag(g) for p, g in zip(y_pred, y_gold))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    cm = confusion_matrix(y_gold, y_pred, labels=LABELS)
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_gold, y_pred, labels=LABELS, average="macro", zero_division=0)

    print(f"\n=== {name} ===")
    print(f"3-way accuracy        {acc:.3f}")
    print("nominal accuracy 95% Wilson CI "
          f"[{accuracy_ci95[0]:.3f}, {accuracy_ci95[1]:.3f}] "
          "(treats claim rows as independent)")
    print(f"3-way accuracy (lenient, partial counts)  {acc_lenient:.3f}")
    print(f"macro-F1 (3-way)      {macro_f1:.3f}")
    print(f"flag-detection P/R/F1 {prec:.3f} / {rec:.3f} / {f1:.3f}")
    print(f"confusion (rows=gold, cols=pred, {LABELS}):")
    for gold_label, row in zip(LABELS, cm):
        print(f"  {gold_label:<11} {row}")

    by_corr = Counter()
    for r in results:
        if r["verdict"] != r["gold"]:
            by_corr[r["corruption"] or "natural"] += 1
    if by_corr:
        print(f"errors by claim type: {dict(by_corr)}")

    return {
        "name": name, "accuracy": acc, "accuracy_lenient": acc_lenient,
        "accuracy_ci95_wilson": list(accuracy_ci95),
        "macro_f1": float(macro_f1), "flag_f1": f1,
    }
