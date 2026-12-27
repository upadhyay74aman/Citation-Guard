"""Generate a label-free full-paper prediction file, or audit a single PDF."""
import argparse
import json
import sys
from pathlib import Path

from citationguard.eval.fulltext import ROOT, digest, hypotheses, inputs, prepare


def predict():
    from citationguard.eval.conflict import ReviewJudge, review
    from citationguard.ingest.chunk import chunk_all
    from citationguard.verify.retrieve import PaperStore

    judge = ReviewJudge()
    embedder = None
    dest = ROOT / "predictions.jsonl"
    manifest = digest((ROOT / "inputs.json").read_bytes())
    if (ROOT / "annotations_merged.csv").exists():
        print("Labels already downloaded locally. This run is a replication.")
    with dest.with_suffix(".partial").open("wb") as output:
        for i, (prompt, text) in enumerate(inputs(), 1):
            doc = prompt["PMCID"]
            chunks = chunk_all({doc: [dict(text=text, page=None, section="article")]})
            store = PaperStore(chunks=chunks, embedder=embedder)
            embedder = store.embedder
            for direction, claim in hypotheses(prompt).items():
                hits = store.search(claim, doc)
                result, candidate = review(judge, claim, hits)
                old = result["counterpassage"]
                row = dict(paper=doc, prompt=prompt["PromptID"], direction=direction,
                           inputs_sha256=manifest, claim_sha256=digest(claim.encode()),
                           baseline=bool(old), expanded=bool(candidate), verdict=result["verdict"],
                           quote_sha256=digest(candidate["evidence"].encode()) if candidate else None)
                output.write((json.dumps(row, sort_keys=True) + "\n").encode())
            output.flush()
            if i % 5 == 0:
                print(f"Completed {i} articles", flush=True)
    dest.with_suffix(".partial").replace(dest)
    print("Predictions SHA-256", digest(dest.read_bytes()))


def check_pdf(path, claim):
    from citationguard.eval.conflict import ReviewJudge, review
    from web_app import PDF_LIMIT, index_upload, _uploads, validate_payload
    from citationguard.verify.pipeline import verify_claim

    if path.stat().st_size > PDF_LIMIT:
        raise ValueError("PDF limit is 20 MiB.")
    text = validate_payload(dict(text=claim, paper="upload"))["text"]
    info = index_upload(path.read_bytes())
    key = info["id"]
    store = _uploads[key]["store"]
    judge = ReviewJudge()
    original = verify_claim(store, judge, dict(claim_id="review", paper=key, gold="unknown",
                                              corruption="", text=text), "no_retry")
    print("Original verdict", original["verdict"])
    for part in original.get("subclaims") or [{"subclaim": text}]:
        query = part["subclaim"]
        result, candidate = review(judge, query, store.search(query, key))
        print("Claim", query)
        if not candidate:
            print("No conflict flagged. Check the paper manually.")
            continue
        print("Original alert" if result["counterpassage"] else "Additional review suggested")
        print(f"Page {candidate['page']} | contradiction {candidate['contradiction']:.3f}")
        print(candidate["evidence"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("prepare")
    sub.add_parser("predict")
    pdf = sub.add_parser("pdf")
    pdf.add_argument("path", type=Path)
    pdf.add_argument("claim")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8")
    if args.mode == "prepare":
        prepare()
    elif args.mode == "predict":
        predict()
    else:
        check_pdf(args.path, args.claim)


if __name__ == "__main__":
    main()
