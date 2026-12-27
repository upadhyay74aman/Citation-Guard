"""Choose optional review settings on the previously evaluated SciFact sample."""
import json
from itertools import product

from citationguard.eval.benchmark import dataset, ROOT
from citationguard.eval.comparison import binary
from citationguard.eval.conflict import ReviewJudge, extra


def main():
    pairs, gold, hashes = dataset()
    judge = ReviewJudge()
    cases = []
    for i, pair in enumerate(pairs, 1):
        chunk = dict(paper=str(pair.doc_id), section="abstract", page=1,
                     text=" ".join(pair.sentences))
        result, signals = judge.inspect(pair.claim, [chunk])
        cases.append((bool(result["counterpassage"]), signals))
        if i % 50 == 0:
            print(i, flush=True)
    truth = [gold[p.key][0] == "CONTRADICT" for p in pairs]
    baseline = binary(truth, [base for base, _ in cases])
    settings = product((.60, .75, .90), (.25, .4, .5), (-.1, 0., .1, .2))
    trials = []
    for threshold, coverage, margin in settings:
        flags = [base or bool(extra(s, threshold, coverage, margin)) for base, s in cases]
        trials.append(dict(threshold=threshold, coverage=coverage, margin=margin,
                           scores=binary(truth, flags)))
    eligible = [t for t in trials if (t["scores"]["precision"] or 0) >= .70]
    if not eligible:
        raise RuntimeError("No setting met the development precision floor")
    best = max(eligible, key=lambda t: (t["scores"]["recall"], t["scores"]["precision"],
                                       t["threshold"], t["coverage"], t["margin"]))
    report = dict(hashes=hashes, baseline=baseline, selected=best, trials=trials)
    dest = ROOT / "results" / "conflict_development.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(dict(baseline=baseline, best=best)))


if __name__ == "__main__":
    main()
