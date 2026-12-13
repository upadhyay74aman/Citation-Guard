"""run_week1.py — the whole Week-1 pilot in one command.

  python run_week1.py            # ingest (if needed) + both arms + eval
  python run_week1.py --rebuild  # force re-ingestion of data/papers/*.pdf

Ingest -> chunk -> embed -> verify (no-retry vs rule-retry) -> metrics
+ McNemar's test on the arms.
"""
import argparse
import json
from pathlib import Path

from citationguard.config import GOLDEN_DIR, INDEX_DIR, RESULTS_DIR


def ingest_if_needed(force: bool) -> None:
    db = INDEX_DIR / "citationguard.db"
    if db.exists() and not force:
        print("[1/3] index exists, skipping ingest (--rebuild to redo)")
        return
    print("[1/3] ingesting PDFs from data/papers/")
    from citationguard.ingest.extract import extract_all
    from citationguard.ingest.chunk import build
    from citationguard.ingest.embed_store import embed_store
    extract_all()
    build()
    embed_store()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true",
                    help="re-extract and re-embed all PDFs")
    ap.add_argument("--claims", type=Path, default=GOLDEN_DIR / "claims_all.jsonl",
                    help="JSONL claim dataset to evaluate (default: original pilot set)")
    ap.add_argument("--split", choices=("unassigned", "train", "dev", "test"),
                    help="evaluate only rows assigned to this split (default: all rows)")
    ap.add_argument("--require-adjudicated", action="store_true",
                    help="require human evidence, two blind labels, and third-person adjudication")
    args = ap.parse_args()
    claims_path = args.claims.resolve()
    if not claims_path.is_file():
        ap.error(f"claim dataset not found: {claims_path}")
    if args.require_adjudicated:
        from manage_claims import validate
        validate(claims_path, require_human=True, ready_for_eval=True,
                 validation_split=args.split)

    ingest_if_needed(args.rebuild)

    print("[2/3] verifying claims — arm A: no retry")
    from citationguard.verify.pipeline import load_claims, run
    arm_a = run("no_retry", claims_path, args.split)

    print("\n[2/3] verifying claims — arm B: rule-based retry")
    arm_b = run("rule_retry", claims_path, args.split)

    print("\n[3/3] evaluation")
    from citationguard.eval.metrics import evaluate, lenient_correct
    from citationguard.eval.mcnemar import mcnemar
    from citationguard.eval.metadata import experiment_metadata

    summary = [
        evaluate(arm_a, "Arm A — no retry"),
        evaluate(arm_b, "Arm B — rule-based retry"),
    ]

    a_ok = [r["verdict"] == r["gold"] for r in arm_a]
    b_ok = [r["verdict"] == r["gold"] for r in arm_b]
    m = mcnemar(a_ok, b_ok)
    print(f"\nMcNemar (3-way):  A wrong/B right = {m['n01']}, "
          f"A right/B wrong = {m['n10']},  p = {m['p_value']}")

    a_l = [lenient_correct(r) for r in arm_a]
    b_l = [lenient_correct(r) for r in arm_b]
    ml = mcnemar(a_l, b_l)
    print(f"McNemar (lenient): A wrong/B right = {ml['n01']}, "
          f"A right/B wrong = {ml['n10']},  p = {ml['p_value']}")

    suffix = "" if claims_path.name == "claims_all.jsonl" else f"_{claims_path.stem}"
    if args.split is not None:
        suffix += f"_{args.split}"
    summary_path = RESULTS_DIR / f"week1{suffix}_summary.json"
    selected_claims = [claim for claim in load_claims(claims_path)
                       if args.split is None or claim.get("split") == args.split]
    metadata = experiment_metadata(
        claims_path, selected_claims, args.split,
        ["hybrid_no_retry", "hybrid_rule_retry"],
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "arms": summary,
                   "mcnemar": m, "mcnemar_lenient": ml},
                  f, indent=2)
    print(f"\nwrote {summary_path}")


if __name__ == "__main__":
    main()
