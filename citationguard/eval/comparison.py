"""Paired comparisons for the optional SciFact benchmark."""
from collections import Counter

import numpy as np

SEED = 42
REPETITIONS = 5000


def binary(actual, predicted):
    """Keep undefined precision or recall visible as null."""
    tp = fp = fn = tn = 0
    for truth, guess in zip(actual, predicted, strict=True):
        if truth and guess:
            tp += 1
        elif guess:
            fp += 1
        elif truth:
            fn += 1
        else:
            tn += 1

    def ratio(n, d):
        return n / d if d else None

    pos = ratio(2 * tp, 2 * tp + fp + fn)
    neg = ratio(2 * tn, 2 * tn + fp + fn)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=pos, accuracy=ratio(tp + tn, len(actual)),
                macro_f1=(pos + neg) / 2 if None not in (pos, neg) else None)


def compare(ids, candidate, baseline):
    """Pair-weighted change with a percentile bootstrap over claim IDs."""
    if not ids or len(candidate) != len(ids) or len(baseline) != len(ids):
        raise ValueError("Expected matched observations")
    delta = np.array(candidate, dtype=int) - np.array(baseline, dtype=int)
    claims, index = np.unique(ids, return_inverse=True)
    draws = np.random.default_rng(SEED).integers(len(claims), size=(REPETITIONS, len(claims)))
    counts = np.bincount(index)[draws].sum(axis=1)
    gains = np.bincount(index, weights=delta)[draws].sum(axis=1)
    return dict(wins=int(sum(delta > 0)), losses=int(sum(delta < 0)),
                difference=float(delta.mean()), ci95=np.quantile(gains / counts, [.025, .975]).tolist())


def complete(indices, groups):
    return any(g <= set(indices) for g in groups)


def summarize(pairs, gold, nli, qwen):
    keys = [p.key for p in pairs]
    if len(set(keys)) != len(keys) or any(set(keys) != set(x) for x in (gold, nli, qwen)):
        raise ValueError("Unmatched claim and paper IDs")
    ids = [p.claim_id for p in pairs]
    labels = [gold[k][0] for k in keys]
    support = [label == "SUPPORT" for label in labels]
    conflict = [not s for s in support]
    arms, correct = {}, {}
    for arm in ("full", "hybrid", "reranked", "qwen"):
        predicted = [qwen[k]["supported"] if arm == "qwen" else nli[k][arm] == "supported"
                     for k in keys]
        arms[arm] = binary(support, predicted)
        if arm != "qwen":
            arms[arm]["partial"] = sum(nli[k][arm] == "partially" for k in keys)
        correct[arm] = [a == b for a, b in zip(support, predicted, strict=True)]

    retrieval, found = {}, {}
    for arm in ("hybrid", "reranked"):
        found[arm] = []
        first = 0
        for p in pairs:
            order = nli[p.key][arm + "_order"]
            if sorted(order) != list(range(len(p.sentences))):
                raise ValueError(f"Invalid ranking for {p.key}")
            groups = gold[p.key][1]
            first += any(order[0] in g for g in groups)
            found[arm].append(complete(order[:3], groups))
        retrieval[arm] = dict(hit1=first / len(keys), complete3=sum(found[arm]) / len(keys))

    flagged = [nli[k]["counterpassage"] for k in keys]
    warning = [nli[k]["counterpassage"] and nli[k]["full"] != "unsupported" for k in keys]
    localized = sum(nli[k]["counterpassage"] and gold[k][0] == "CONTRADICT"
                    and complete(nli[k]["covered"], gold[k][1]) for k in keys)
    return dict(claims=len(set(ids)), papers=len({p.doc_id for p in pairs}),
                pairs=len(keys), labels=dict(Counter(labels)), support_detection=arms,
                retrieval=retrieval,
                contradiction_detection=dict(counterpassage=binary(conflict, flagged),
                                             needs_review=binary(conflict, warning),
                                             complete_gold_quotes=localized),
                paired=dict(bootstrap_claim_draws=REPETITIONS, seed=SEED,
                            reranked_minus_hybrid_complete3=compare(ids, found["reranked"], found["hybrid"]),
                            reranked_minus_hybrid_accuracy=compare(ids, correct["reranked"], correct["hybrid"]),
                            qwen_minus_full_accuracy=compare(ids, correct["qwen"], correct["full"])))
