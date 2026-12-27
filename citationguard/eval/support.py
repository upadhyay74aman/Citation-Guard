"""Opt-in support decisions. All thresholds chosen on validation articles."""
from collections import defaultdict
from math import isfinite

from citationguard.eval.comparison import binary

WEIGHT = .5
GAP = .2
SINGLE_WEIGHT = .3


def margin(row, weight):
    value = row["margin"] + weight * row["qwen_margin"]
    if not isfinite(value):
        raise ValueError("Invalid model margin")
    return value


def single(row):
    return int(margin(row, SINGLE_WEIGHT) > 0)


def grouped(records, weight=WEIGHT, gap=GAP):
    """At most one support per exhaustive outcome triplet. Ties go to review."""
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[r["doc"], r["prompt"]].append(i)
    flags = [0] * len(records)
    for indices in groups.values():
        if len(indices) != 3 or {records[i]["direction"] for i in indices} != {-1, 0, 1}:
            raise ValueError("Expected exactly three distinct outcome directions per comparison")
        first, second, _ = sorted((margin(records[i], weight), i) for i in indices)[::-1]
        if first[0] > second[0] and first[0] - second[0] >= gap:
            flags[first[1]] = 1
    return flags


def decisions(records):
    return dict(tuned=[r["tuned"] for r in records], single=[single(r) for r in records],
                tuned_grouped=grouped(records, 0, 0), contrast=grouped(records))


def development():
    from citationguard.eval.ensemble import checked, labeled
    data = checked("inference")
    rows, gold = zip(*(list(labeled(data, "stack")) + list(labeled(data, "calibrate"))))
    return {k: binary(gold, v) for k, v in decisions(rows).items()}
