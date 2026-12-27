"""Optional contradiction review. Neither replaces verdicts nor modifies the dashboard."""
from math import sqrt

from citationguard.verify.judge import Judge
from citationguard.verify.retrieve import tokenize

# Locked on the SciFact development experiment, before full-paper inference.
SETTINGS = dict(threshold=.60, coverage=.25, margin=0.)


class ReviewJudge(Judge):
    """Observe the very same windows evaluated by the original judge, once per claim."""

    def __init__(self, device=None):
        super().__init__(device=device, review=True)

    def _score_windows(self, claim, windows):
        self.windows = windows
        yield from super()._score_windows(claim, windows)

    def inspect(self, claim, chunks):
        result = self.best_evidence(claim, chunks)
        return result, signals(claim, self.windows)


def signals(claim, windows):
    """Balance NLI confidence with claim-term coverage, without a proper-name veto."""
    terms = {t for t in tokenize(claim) if not t.isdigit()}
    candidates = []
    for w in windows:
        shared = terms.intersection(tokenize(w["text"]))
        if len(shared) < 2:
            continue
        coverage = len(shared) / len(terms)
        candidates.append(dict(coverage=coverage, support=w["entailment"] * sqrt(coverage),
                               against=w["contradiction"] * sqrt(coverage),
                               contradiction=w["contradiction"], text=w["text"], page=w["page"]))
    return candidates


def extra(signals, threshold, coverage, margin):
    best_support = max((s["support"] for s in signals), default=0)
    eligible = (s for s in signals if s["contradiction"] >= threshold
                and s["coverage"] >= coverage and s["against"] >= best_support + margin)
    return max(eligible, key=lambda s: s["against"], default=None)


def review(judge, claim, chunks):
    result, candidates = judge.inspect(claim, chunks)
    if result["counterpassage"]:
        return result, result["counterpassage"]
    selected = extra(candidates, **SETTINGS)
    if not selected:
        return result, None
    return result, dict(evidence=selected["text"], page=selected["page"],
                        contradiction=selected["contradiction"])
