"""Opt-in experimental verifier. The live CitationGuard pipeline is unchanged."""
import argparse
import json
from pathlib import Path

import numpy as np

from citationguard.eval.cohorts import WORK, SIZES
from citationguard.eval.ensemble import checked, infer, labeled, load, rank, release, save
from citationguard.eval.fulltext import digest
from citationguard.verify.quantities import warnings

CUTOFF = .80
VOTES = ("hybrid", "reranked", "tuned", "qwen")
ARMS = ("original", "prior", *VOTES, "stacked", "calibrated")


def validate(records):
    groups = {}
    for row in records:
        doc = row["doc"]
        split, prompt, directions = groups.setdefault(doc, (row["split"], row["prompt"], set()))
        if (split != row["split"] or prompt != row["prompt"] or row["direction"] in directions
                or row["direction"] not in (-1, 0, 1)):
            raise ValueError("Duplicate, invalid or overlapping record")
        directions.add(row["direction"])
    if any(len(v[2]) != 3 for v in groups.values()):
        raise ValueError("Incomplete outcome group")
    from collections import Counter
    if Counter(v[0] for v in groups.values()) != {k: v for k, v in SIZES.items() if k != "train"}:
        raise ValueError("Wrong split sizes")


def features(r):
    return [r["entail"], r["contra"], r["margin"], r["qwen_margin"]]


def logistic(x, y):
    from sklearn.linear_model import LogisticRegression
    fitted = LogisticRegression(C=1., max_iter=1000).fit(x, y)
    return dict(coef=fitted.coef_[0].tolist(), intercept=float(fitted.intercept_[0]))


def linear(model, x):
    return float(np.dot(model["coef"], x) + model["intercept"])


def apply(model, r):
    from scipy.special import expit
    score = linear(model["stack"], features(r))
    p = float(expit(linear(model["platt"], [score])))
    flags = warnings(r["claim"], r["passage"])
    return dict(stacked=int(score >= 0), calibrated=int(p >= .5),
                probability=p, flags=flags, review=max(p, 1-p) < CUTOFF or bool(flags))


def fit():
    from collections import Counter
    records = checked("inference")
    validate(records)
    train = Counter(r["direction"] for r, y in labeled(checked("ranked"), "train") if y)
    prior = train.most_common(1)[0][0]
    stack, y = zip(*labeled(records, "stack"))
    cal, z = zip(*labeled(records, "calibrate"))
    model = dict(stack=logistic([features(r) for r in stack], y))
    model["platt"] = logistic([[linear(model["stack"], features(r))] for r in cal], z)
    model["sizes"] = dict(train=3*sum(train.values()), stack=len(stack), calibrate=len(cal))
    model["training_outcomes"] = dict(train)
    model["weights_sha256"] = digest((WORK / "adapter.pt").read_bytes())
    save("model", model)
    predictions = []
    for r in records:
        if r["split"] != "test":
            continue
        out = {k: r[k] for k in ("doc", "prompt", "split", "direction", *VOTES)}
        out["prior"] = int(r["direction"] == prior)
        out.update(apply(model, r))
        out["raw"] = linear(model["stack"], features(r))
        predictions.append(out)
    save("predictions", predictions)
    print("Saved predictions before scoring", digest((WORK / "predictions.json").read_bytes()))


def summarize(test, gold):
    from citationguard.eval.comparison import binary, compare
    from scipy.special import expit
    papers = [r["doc"] for r in test]
    scores = {k: binary(gold, [r[k] for r in test]) for k in ARMS}
    for arm, metrics in scores.items():
        metrics["vs_original"] = compare(papers, [r[arm] == y for r, y in zip(test, gold)],
                                          [r["original"] == y for r, y in zip(test, gold)])
        metrics["vs_prior"] = compare(papers, [r[arm] == y for r, y in zip(test, gold)],
                                      [r["prior"] == y for r, y in zip(test, gold)])
    brier = {arm: float(np.mean([(fn(r) - y)**2 for r, y in zip(test, gold)]))
             for arm, fn in (("stacked", lambda r: expit(r["raw"])),
                             ("calibrated", lambda r: r["probability"]))}
    selective = []
    for cutoff in (.5, .6, .7, CUTOFF, .9, .95):
        selected = [(y, r["calibrated"]) for r, y in zip(test, gold) if not r["flags"]
                    and max(r["probability"], 1-r["probability"]) >= cutoff]
        selective.append(dict(cutoff=cutoff, accepted=len(selected), coverage=len(selected)/len(test),
                              metrics=binary(*zip(*selected)) if selected else None))
    return dict(positive="matches annotated outcome", papers=len(set(papers)), claims=len(test),
                excluded=SIZES["test"]*3-len(test), scores=scores, brier=brier, selective=selective,
                quantity_flags=sum(bool(r["flags"]) for r in test))


def report():
    from citationguard.config import RESULTS_DIR
    from citationguard.eval.fulltext import REVISION
    from citationguard.eval.benchmark import REVISION as MINILM
    from citationguard.config import EMBED_MODEL, NLI_MODEL, ROUTER_MODEL
    from importlib.metadata import version
    import csv
    records = load("predictions")
    original = {(d, p, k): int(v == "supported") for d, p, k, v in load("baseline")}
    for r in records:
        r["original"] = original.pop((r["doc"], r["prompt"], r["direction"]))
    if original or len(records) != SIZES["test"] * 3:
        raise ValueError("Unpaired predictions")
    test, gold = zip(*labeled(records, "test"))
    result = summarize(test, gold)
    result.update(model=load("model"), dataset_revision=REVISION,
                  versions={p: version(p) for p in ("torch", "transformers", "scikit-learn",
                                                    "sentence-transformers")},
                  snapshots=dict(bge=Path(EMBED_MODEL).name, nli=Path(NLI_MODEL).name,
                                 qwen=Path(ROUTER_MODEL).name, minilm=MINILM),
                  hashes={f: digest((WORK / f).read_bytes()) for f in (
                      "manifest.json", "predictions.json", "baseline.json")})
    dest = RESULTS_DIR / "ensemble.json"
    dest.parent.mkdir(exist_ok=True)
    with (RESULTS_DIR / "ensemble_votes.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        fields = ["doc", "prompt", "direction", *ARMS, "probability", "raw"]
        writer.writerow([*fields, "flags", "gold"])
        for r, y in zip(test, gold, strict=True):
            writer.writerow([*(r[k] for k in fields), int(bool(r["flags"])), y])
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(dest)


def replay():
    """Recompute published metrics from paired votes without downloads or a GPU."""
    from citationguard.config import RESULTS_DIR
    import csv
    with (RESULTS_DIR / "ensemble_votes.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for name in (*ARMS, "flags", "gold", "direction"):
            row[name] = int(row[name])
        for name in ("probability", "raw"):
            row[name] = float(row[name])
    actual = summarize(rows, [r["gold"] for r in rows])
    expected = json.loads((RESULTS_DIR / "ensemble.json").read_bytes())
    if any(actual[k] != expected[k] for k in actual):
        raise ValueError("Published metrics differ from paired votes")
    print("Verified", actual["claims"], "predictions per arm across", actual["papers"], "papers")


def pdf(path, claim):
    import torch
    from web_app import PDF_LIMIT, parse_pdf
    from citationguard.ingest.chunk import chunk_all
    from citationguard.verify.retrieve import PaperStore
    if not 1 <= len(claim.strip()) <= 1500 or path.stat().st_size > PDF_LIMIT:
        raise ValueError("Use one claim (1 to 1500 characters) and a PDF up to 20 MiB.")
    model = load("model")
    if model["weights_sha256"] != digest((WORK / "adapter.pt").read_bytes()):
        raise ValueError("Weights changed. Repeat inference and fit.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    chunks = chunk_all({"pdf": parse_pdf(path.read_bytes())})
    if not chunks:
        raise ValueError("No text to verify")
    row = dict(claim=claim, hits=PaperStore(chunks=chunks).search(claim, "pdf"))
    rank([row], device)
    release()
    infer([row], device)
    result = apply(model, row)
    print("Experimental outcome model. Calibration may not transfer to this PDF.")
    print("Page", row["hits"][row["rank"]]["page"], row["passage"])
    print("Qwen support vote", row["qwen"], "Tuned DeBERTa support vote", row["tuned"])
    print("Estimated support", round(result["probability"], 3))
    print("Needs review" if result["review"] else
          ("Support predicted" if result["calibrated"] else "Support not established"))
    for flag in result["flags"]:
        print(flag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for command in ("fit", "report", "replay"):
        sub.add_parser(command)
    demo = sub.add_parser("pdf")
    demo.add_argument("path", type=Path)
    demo.add_argument("claim")
    args = parser.parse_args()
    if args.action == "pdf":
        import sys
        sys.stdout.reconfigure(encoding="utf8")
        pdf(args.path, args.claim)
    elif args.action == "fit":
        fit()
    elif args.action == "replay":
        replay()
    else:
        report()
