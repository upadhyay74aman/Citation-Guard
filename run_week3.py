"""Run Qwen query rewriting on a dataset/split paired with Arms A and B."""
import argparse
import json
from pathlib import Path

from citationguard.config import GOLDEN_DIR, RESULTS_DIR


def _tag(claims_path: Path, split: str | None) -> str:
    tag = "" if claims_path.name == "claims_all.jsonl" else f"_{claims_path.stem}"
    return tag + (f"_{split}" if split is not None else "")


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_arm_c(claims_path: Path, split: str | None, output_path: Path) -> list[dict]:
    from citationguard.verify.pipeline import load_claims
    from citationguard.verify.retrieve import PaperStore
    from citationguard.verify.judge import Judge
    from citationguard.verify.agent import Router, agent_verify

    claims = load_claims(claims_path)
    if split is not None:
        claims = [claim for claim in claims if claim.get("split") == split]
    if not claims:
        raise ValueError(f"No claims selected from {claims_path} (split={split!r})")

    store = PaperStore()
    missing = {claim["paper"] for claim in claims} - set(store.papers())
    if missing:
        raise KeyError(f"Claims reference papers not in the index: {sorted(missing)}")

    judge, router = Judge(), Router()
    results = []
    for i, claim in enumerate(claims, 1):
        result = agent_verify(store, judge, router, claim)
        results.append(result)
        retry = f" [{result['agent_steps']} rewrite(s)]" if result["agent_steps"] else ""
        print(f"[{i}/{len(claims)}] {claim['claim_id']} {claim['gold']:<11} "
              f"-> {result['verdict']:<11} {result['score']:.2f}{retry}")

    RESULTS_DIR.mkdir(exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Wrote {output_path}")
    return results


def align_to_reference(reference: list[dict], candidate: list[dict], arm_name: str) -> list[dict]:
    """Check paired rows and return candidate rows in reference order."""
    def index(rows: list[dict]) -> dict[str, dict]:
        indexed = {row["claim_id"]: row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"Duplicate claim IDs in {arm_name} results")
        return indexed

    ref_by_id, other_by_id = index(reference), index(candidate)
    if ref_by_id.keys() != other_by_id.keys():
        raise ValueError(f"{arm_name} does not contain the same claim IDs as Arm A")
    aligned = []
    for row in reference:
        other = other_by_id[row["claim_id"]]
        for field in ("gold", "paper", "claim"):
            if other.get(field) != row.get(field):
                raise ValueError(
                    f"{arm_name} has mismatched {field} for claim {row['claim_id']}"
                )
        aligned.append(other)
    return aligned


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen query rewriting paired with Arms A and B."
    )
    parser.add_argument("--claims", type=Path, default=GOLDEN_DIR / "claims_all.jsonl")
    parser.add_argument("--split", choices=("unassigned", "train", "dev", "test"))
    parser.add_argument("--require-adjudicated", action="store_true",
                        help="require human evidence, two blind labels, and third-person adjudication")
    args = parser.parse_args()
    claims_path = args.claims.resolve()
    if not claims_path.is_file():
        parser.error(f"claim dataset not found: {claims_path}")
    if args.require_adjudicated:
        from manage_claims import validate
        validate(claims_path, require_human=True, ready_for_eval=True,
                 validation_split=args.split)

    tag = _tag(claims_path, args.split)
    arm_a_path = RESULTS_DIR / f"week1{tag}_no_retry.jsonl"
    arm_b_path = RESULTS_DIR / f"week1{tag}_rule_retry.jsonl"
    for path in (arm_a_path, arm_b_path):
        if not path.is_file():
            parser.error(
                f"Missing {path.name}; run run_week1.py with the same --claims and --split first."
            )

    print("[1/2] Arm C — Qwen query rewrite + DeBERTa judge")
    arm_c_path = RESULTS_DIR / f"week3{tag}_agent.jsonl"
    arm_c = run_arm_c(claims_path, args.split, arm_c_path)

    print("\n[2/2] paired three-arm comparison")
    from citationguard.eval.metrics import evaluate
    from citationguard.eval.mcnemar import mcnemar
    from citationguard.eval.metadata import experiment_metadata

    arm_a = load(arm_a_path)
    arm_b = align_to_reference(arm_a, load(arm_b_path), "Arm B")
    arm_c = align_to_reference(arm_a, arm_c, "Arm C")
    summary = [
        evaluate(arm_a, "Arm A — no retry"),
        evaluate(arm_b, "Arm B — rule retry"),
        evaluate(arm_c, "Arm C — Qwen query rewrite"),
    ]

    def correct(rows: list[dict]) -> list[bool]:
        return [row["verdict"] == row["gold"] for row in rows]

    pairs = [("A_vs_B", arm_a, arm_b), ("A_vs_C", arm_a, arm_c),
             ("B_vs_C", arm_b, arm_c)]
    tests = {}
    for name, left, right in pairs:
        test = mcnemar(correct(left), correct(right))
        tests[name] = test
        print(f"McNemar {name}: discordant={test['n01']} vs {test['n10']}, "
              f"exact p={test['p_value']}")

    from citationguard.verify.pipeline import load_claims
    claims = [row for row in load_claims(claims_path)
              if args.split is None or row.get("split") == args.split]
    metadata = experiment_metadata(
        claims_path, claims, args.split,
        ["hybrid_no_retry", "hybrid_rule_retry", "hybrid_qwen_rewrite"],
    )
    summary_path = RESULTS_DIR / f"week3{tag}_summary.json"
    summary_path.write_text(json.dumps({
        "metadata": metadata, "arms": summary, "mcnemar": tests,
    }, indent=2), encoding="utf-8")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
