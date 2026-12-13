"""Create and validate an evidence-traceable claim dataset extension.

Examples:
  python manage_claims.py add
  python manage_claims.py validate data/golden/claims_human.jsonl --human
  python manage_claims.py summary data/golden/claims_human.jsonl
  python run_week1.py --claims data/golden/claims_human.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from citationguard.config import GOLDEN_DIR, PAPERS_DIR

LABELS = {"supported", "partially", "unsupported"}
REQUIRED = {"claim_id", "paper", "text", "gold", "corruption"}
HUMAN_REQUIRED = {
    "evidence_text", "evidence_page", "evidence_section", "review_note",
    "annotator", "source", "split",
}
SECOND_REVIEW_REQUIRED = {
    "second_annotator", "second_gold", "second_evidence_text",
    "second_evidence_page", "second_evidence_section", "second_review_note",
}
ADJUDICATION_REQUIRED = {"gold_final", "adjudicator", "adjudication_note"}
DESTINATION = GOLDEN_DIR / "claims_human.jsonl"
PILOT = GOLDEN_DIR / "claims_all.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
            rows.append(row)
    return rows


def validate(path: Path, require_human: bool = False,
             ready_for_eval: bool = False,
             validation_split: str | None = None) -> list[dict]:
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"{path} contains no claims yet")
    paper_ids = {p.stem for p in PAPERS_DIR.glob("*.pdf")}
    seen = set()
    errors = []
    for index, row in enumerate(rows, 1):
        prefix = f"row {index}"
        missing = REQUIRED - row.keys()
        if missing:
            errors.append(f"{prefix}: missing fields {sorted(missing)}")
            continue
        cid = str(row["claim_id"]).strip()
        if not cid:
            errors.append(f"{prefix}: claim_id is empty")
        elif cid in seen:
            errors.append(f"{prefix}: duplicate claim_id {cid!r}")
        seen.add(cid)
        if row["paper"] not in paper_ids:
            errors.append(f"{prefix}: paper {row['paper']!r} has no matching PDF in {PAPERS_DIR}")
        if not str(row["text"]).strip():
            errors.append(f"{prefix}: claim text is empty")
        if row["gold"] not in LABELS:
            errors.append(f"{prefix}: gold must be one of {sorted(LABELS)}")
        if row.get("second_gold") is not None and row["second_gold"] not in LABELS:
            errors.append(f"{prefix}: second_gold must be one of {sorted(LABELS)}")
        if row.get("gold_final") is not None and row["gold_final"] not in LABELS:
            errors.append(f"{prefix}: gold_final must be one of {sorted(LABELS)}")
        if require_human:
            absent = [key for key in HUMAN_REQUIRED if not str(row.get(key, "")).strip()]
            if absent:
                errors.append(f"{prefix}: missing human-review metadata {sorted(absent)}")
            elif row.get("source") != "human-verified":
                errors.append(f"{prefix}: source must be 'human-verified'")
            elif row.get("split") not in {"unassigned", "train", "dev", "test"}:
                errors.append(f"{prefix}: split must be unassigned, train, dev, or test")
        check_eval_ready = ready_for_eval and (
            validation_split is None or row.get("split") == validation_split
        )
        if check_eval_ready:
            absent = sorted(
                key for key in (SECOND_REVIEW_REQUIRED | ADJUDICATION_REQUIRED)
                if not str(row.get(key, "")).strip()
            )
            if absent:
                errors.append(f"{prefix}: missing independent-review/adjudication fields {absent}")
            if row.get("source") != "human-verified":
                errors.append(f"{prefix}: evaluation-ready rows must be human-verified")
            if row.get("split") not in {"train", "dev", "test"}:
                errors.append(f"{prefix}: evaluation-ready rows need train/dev/test split")
            if str(row.get("second_annotator", "")).casefold() == str(row.get("annotator", "")).casefold():
                errors.append(f"{prefix}: first and second annotators must be different people")
            if str(row.get("adjudicator", "")).casefold() in {
                str(row.get("annotator", "")).casefold(),
                str(row.get("second_annotator", "")).casefold(),
            }:
                errors.append(f"{prefix}: adjudicator must be a third person")

    if path.resolve() != PILOT.resolve() and PILOT.exists():
        pilot_ids = {str(row.get("claim_id", "")) for row in read_jsonl(PILOT)}
        overlap = seen & pilot_ids
        if overlap:
            errors.append(f"claim IDs overlap the pilot dataset: {sorted(overlap)}")
    if errors:
        raise ValueError("\n".join(errors))
    return rows


def prompt(label: str) -> str:
    while True:
        value = input(label).strip()
        if value:
            return value
        print("This field is required to keep the claim auditable.")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def add_claim() -> None:
    papers = sorted(p.stem for p in PAPERS_DIR.glob("*.pdf"))
    if not papers:
        raise SystemExit(f"No paper PDFs found in {PAPERS_DIR}")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    existing = read_jsonl(DESTINATION) if DESTINATION.exists() else []
    pilot = read_jsonl(PILOT) if PILOT.exists() else []
    used_ids = {str(r.get("claim_id", "")) for r in existing + pilot}
    n = 1
    while f"h{n:04d}" in used_ids:
        n += 1

    print("Available paper IDs:", ", ".join(papers))
    paper = prompt("Paper ID: ")
    if paper not in papers:
        raise SystemExit(f"Unknown paper ID {paper!r}; choose one of: {', '.join(papers)}")
    text = prompt("Claim (write one checkable factual claim): ")
    print("Gold label: supported / partially / unsupported")
    gold = prompt("Gold label: ").lower()
    if gold not in LABELS:
        raise SystemExit(f"Invalid label {gold!r}; choose one of: {', '.join(sorted(LABELS))}")
    evidence_text = prompt(
        "Evidence passage (for unsupported, describe your full-paper search and why it does not support the claim): "
    )
    evidence_page = prompt("PDF page number, or 'not located' for unsupported: ")
    evidence_section = prompt("Section heading, or 'not located': ")
    review_note = prompt("Why does this evidence justify the selected label?: ")
    annotator = prompt("Annotator name/initials: ")
    split = input("Dataset split (unassigned/train/dev/test; Enter for unassigned): ").strip() or "unassigned"
    if split not in {"unassigned", "train", "dev", "test"}:
        raise SystemExit("Split must be unassigned, train, dev, or test.")

    row = {
        "claim_id": f"h{n:04d}", "paper": paper, "text": text, "gold": gold,
        "corruption": None, "source": "human-verified", "annotator": annotator,
        "evidence_text": evidence_text, "evidence_page": evidence_page,
        "evidence_section": evidence_section, "review_note": review_note,
        "split": split,
    }
    with DESTINATION.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {row['claim_id']} to {DESTINATION}")
    print("The original 80-claim pilot file was left unchanged.")


def blind_review(path: Path, claim_id: str) -> None:
    """Collect a second annotation without displaying the first label/evidence."""
    if path.resolve() == PILOT.resolve():
        raise ValueError("Keep the original 80-claim pilot unchanged; review a copy or claims_human.jsonl")
    rows = read_jsonl(path)
    matches = [row for row in rows if str(row.get("claim_id")) == claim_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one claim with ID {claim_id!r}; found {len(matches)}")
    row = matches[0]
    if row.get("second_gold"):
        raise ValueError(f"Claim {claim_id} already has a second review")

    print("Blind review: inspect the cited paper independently. The first label and evidence are hidden.")
    print(f"Paper: {row['paper']}  |  PDF: {PAPERS_DIR / (str(row['paper']) + '.pdf')}")
    print(f"Claim: {row['text']}")
    reviewer = prompt("Second annotator name/initials: ")
    if reviewer.casefold() == str(row.get("annotator", "")).casefold():
        raise ValueError("The second annotator must be a different person from the first annotator")
    print("Independent label: supported / partially / unsupported")
    label = prompt("Second label: ").lower()
    if label not in LABELS:
        raise ValueError(f"Invalid label {label!r}; choose from {sorted(LABELS)}")
    row.update({
        "second_annotator": reviewer,
        "second_gold": label,
        "second_evidence_text": prompt("Evidence passage or documented full-paper search: "),
        "second_evidence_page": prompt("PDF page number, or 'not located': "),
        "second_evidence_section": prompt("Section heading, or 'not located': "),
        "second_review_note": prompt("Why does this evidence justify the second label?: "),
    })
    write_jsonl(path, rows)
    print(f"Saved blind review for {claim_id} to {path}")


def report_agreement(path: Path) -> None:
    rows = validate(path, require_human=True)
    reviewed = [row for row in rows if row.get("second_gold") in LABELS]
    if not reviewed:
        raise ValueError("No independently reviewed claims found")
    observed = sum(row["gold"] == row["second_gold"] for row in reviewed) / len(reviewed)
    primary = Counter(row["gold"] for row in reviewed)
    second = Counter(row["second_gold"] for row in reviewed)
    expected = sum(primary[label] * second[label] for label in LABELS) / (len(reviewed) ** 2)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    confusion = {
        first: {other: sum(row["gold"] == first and row["second_gold"] == other
                           for row in reviewed) for other in LABELS}
        for first in LABELS
    }
    print(f"Independently double-labelled claims: {len(reviewed)} / {len(rows)}")
    print(f"Raw agreement: {observed:.3f}")
    print(f"Cohen's kappa: {kappa:.3f}" if kappa is not None else "Cohen's kappa: undefined (expected agreement is 1)")
    print("Confusion counts (rows=first label, columns=second label):")
    print(json.dumps(confusion, indent=2))
    if any(row["gold"] != row["second_gold"] for row in reviewed):
        print("Disagreements need a third-person adjudication before final evaluation.")


def adjudicate(path: Path, claim_id: str) -> None:
    if path.resolve() == PILOT.resolve():
        raise ValueError("Keep the original 80-claim pilot unchanged; adjudicate a separate dataset")
    rows = validate(path, require_human=True)
    matches = [row for row in rows if str(row.get("claim_id")) == claim_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one claim with ID {claim_id!r}; found {len(matches)}")
    row = matches[0]
    if row.get("second_gold") not in LABELS:
        raise ValueError(f"Claim {claim_id} needs a completed blind second review first")
    if row.get("gold_final") in LABELS:
        raise ValueError(f"Claim {claim_id} already has an adjudicated label")
    print(f"Claim: {row['text']}")
    print(f"First label/evidence: {row['gold']} — {row.get('evidence_text', '')}")
    print(f"Second label/evidence: {row['second_gold']} — {row.get('second_evidence_text', '')}")
    print("Choose the final label after reviewing both annotations and the cited PDF.")
    final_label = prompt("Adjudicated label: ").lower()
    if final_label not in LABELS:
        raise ValueError(f"Invalid label {final_label!r}; choose from {sorted(LABELS)}")
    adjudicator = prompt("Adjudicator name/initials: ")
    if adjudicator.casefold() in {
        str(row.get("annotator", "")).casefold(),
        str(row.get("second_annotator", "")).casefold(),
    }:
        raise ValueError("The adjudicator must be a third person")
    row.update({"gold_final": final_label, "adjudicator": adjudicator,
                "adjudication_note": prompt("Reason for the final label: ")})
    write_jsonl(path, rows)
    print(f"Saved adjudicated label for {claim_id} to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an auditable human-verified claim extension.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("add", help="interactively add one evidence-backed claim")
    validate_parser = subparsers.add_parser("validate", help="validate a JSONL claim dataset")
    validate_parser.add_argument("path", type=Path)
    validate_parser.add_argument("--human", action="store_true", help="require evidence and annotator metadata")
    validate_parser.add_argument("--ready-for-eval", action="store_true",
                                 help="require two independent labels and a third-person adjudicated label")
    validate_parser.add_argument("--split", choices=("unassigned", "train", "dev", "test"),
                                 help="apply --ready-for-eval only to this split")
    summary_parser = subparsers.add_parser("summary", help="show label and paper counts")
    summary_parser.add_argument("path", type=Path)
    review_parser = subparsers.add_parser("review", help="collect a blind second annotation")
    review_parser.add_argument("path", type=Path)
    review_parser.add_argument("claim_id")
    agreement_parser = subparsers.add_parser("agreement", help="report agreement between two annotators")
    agreement_parser.add_argument("path", type=Path)
    adjudicate_parser = subparsers.add_parser("adjudicate", help="resolve a reviewed claim as a third person")
    adjudicate_parser.add_argument("path", type=Path)
    adjudicate_parser.add_argument("claim_id")
    args = parser.parse_args()

    try:
        if args.command == "add":
            add_claim()
        elif args.command == "validate":
            rows = validate(args.path, args.human, args.ready_for_eval, args.split)
            print(f"Valid: {len(rows)} claims in {args.path}")
        else:
            if args.command == "summary":
                rows = validate(args.path)
                print(f"Claims: {len(rows)}")
                print("Labels:", json.dumps(dict(Counter(r.get("gold_final", r["gold"]) for r in rows)), sort_keys=True))
                print("Papers:", json.dumps(dict(Counter(r["paper"] for r in rows)), sort_keys=True))
            elif args.command == "review":
                blind_review(args.path, args.claim_id)
            elif args.command == "agreement":
                report_agreement(args.path)
            else:
                adjudicate(args.path, args.claim_id)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
