"""Compare support recall with the existing fine-tuned classifier."""
import argparse
import json
from pathlib import Path

import numpy as np

from citationguard.config import RESULTS_DIR
from citationguard.eval.cohorts import WORK
from citationguard.eval.comparison import binary
from citationguard.eval.ensemble import load, save, labeled, infer, rank, release
from citationguard.eval.fulltext import digest, hypotheses
from citationguard.eval.recall_sample import SIZE, excluded
from citationguard.eval.support import decisions, development, grouped, single

REPORT = RESULTS_DIR / "support_recall.json"
ARMS = ("tuned", "single", "tuned_grouped", "contrast")


def seal():
    records = load("recall_inference")
    prior = excluded()
    expected = {}
    for item in load("recall_sample"):
        p = item["prompt"]
        doc = p["PMCID"]
        if doc in prior:
            raise ValueError("Paper overlap")
        prior.add(doc)
        for d, text in hypotheses(p).items():
            expected[doc, p["PromptID"], d] = text
    if len(expected) != SIZE * 3:
        raise ValueError("Wrong sample size")
    votes = decisions(records)
    rows = []
    for i, r in enumerate(records):
        key = r["doc"], r["prompt"], r["direction"]
        if r["split"] != "fresh" or expected.pop(key, None) != r["claim"]:
            raise ValueError("Mismatched input")
        rows.append(dict(doc=key[0], prompt=key[1], direction=key[2], split="fresh",
                         **{arm: votes[arm][i] for arm in ARMS}))
    if expected:
        raise ValueError("Missing predictions")
    save("support_votes", rows)
    print("Prediction SHA-256", digest((WORK / "support_votes.json").read_bytes()))


def summarize(rows):
    docs, index = np.unique([r["doc"] for r in rows], return_inverse=True)
    gold = np.array([r["gold"] for r in rows], dtype=int)
    if not len(docs) or not np.all(np.bincount(index, weights=gold) == 1):
        raise ValueError("Expected one matching outcome per article")
    if not np.all(np.bincount(index) == 3):
        raise ValueError("Incomplete article")
    draws = np.random.default_rng(42).integers(len(docs), size=(5000, len(docs)))
    scores = {}
    for arm in ARMS:
        vote = np.array([r[arm] for r in rows], dtype=int)
        metrics = binary(gold, vote)
        tp = np.bincount(index, weights=gold * vote)[draws].sum(axis=1)
        positives = np.bincount(index, weights=vote)[draws].sum(axis=1)
        precision = np.divide(tp, positives, out=np.full_like(tp, np.nan), where=positives > 0)
        recall = tp / len(docs)
        if arm == "tuned":
            base_p, base_r = precision, recall
        else:
            for name, delta in (("precision", precision-base_p), ("recall", recall-base_r)):
                metrics[name + "_delta_ci95"] = (np.nanquantile(delta, [.025, .975]).tolist()
                                                if np.isfinite(delta).any() else None)
        scores[arm] = metrics
    return scores


def report():
    rows = [dict(r, gold=y) for r, y in labeled(load("support_votes"), "fresh")]
    scores = summarize(rows)
    result = dict(papers=len(rows)//3, statements=len(rows), development=development(),
                  scores=scores, fields=["doc", "prompt", "direction", "gold", *ARMS],
                  hashes={name: digest((WORK / name).read_bytes()) for name in
                          ("adapter.pt", "recall_sample.json", "support_votes.json")})
    result["votes"] = [[r[k] for k in result["fields"]] for r in rows]
    REPORT.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(scores, indent=2))


def replay():
    data = json.loads(REPORT.read_bytes())
    rows = [dict(zip(data["fields"], r, strict=True)) for r in data["votes"]]
    if summarize(rows) != data["scores"]:
        raise ValueError("Published results do not match votes")
    print("Verified", len(rows), "statements")


def pdf(args):
    import torch
    from web_app import PDF_LIMIT, parse_pdf
    from citationguard.ingest.chunk import chunk_all
    from citationguard.verify.retrieve import PaperStore
    from citationguard.verify.quantities import warnings

    if args.path.stat().st_size > PDF_LIMIT:
        raise ValueError("PDF exceeds 20 MiB")
    if args.mode == "pdf":
        claims = {0: args.claim}
    else:
        claims = hypotheses(dict(Outcome=args.outcome, Intervention=args.arm, Comparator=args.control))
    if any(not c.strip() or len(c) > 1500 for c in claims.values()):
        raise ValueError("Claims must contain 1 to 1500 characters")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    chunks = chunk_all({"source": parse_pdf(args.path.read_bytes())})
    if not chunks:
        raise ValueError("No searchable text")
    store = PaperStore(chunks=chunks)
    records = [dict(doc="source", prompt="local", direction=d, claim=c, hits=store.search(c, "source"))
               for d, c in claims.items()]
    del store
    rank(records, device)
    release()
    infer(records, device)
    votes = grouped(records) if len(records) == 3 else [single(records[0])]
    print("Experimental support screen. Inspect the evidence before relying on it.")
    for r, vote in zip(records, votes, strict=True):
        print("Support predicted" if vote else "Support unconfirmed", r["claim"])
        print("Page", r["hits"][r["rank"]]["page"], r["passage"])
        for flag in warnings(r["claim"], r["passage"]):
            print(flag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("seal", "report", "replay"):
        sub.add_parser(name)
    for name, keys in (("pdf", ["claim"]), ("outcome", ["arm", "control", "outcome"])):
        p = sub.add_parser(name)
        p.add_argument("path", type=Path)
        for key in keys:
            p.add_argument(key)
    args = parser.parse_args()
    if args.mode in ("pdf", "outcome"):
        import sys
        sys.stdout.reconfigure(encoding="utf8")
        pdf(args)
    else:
        {"seal": seal, "report": report, "replay": replay}[args.mode]()
