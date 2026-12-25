"""pipeline.py — verify claims under two arms of the Week-1 ablation.

Arm A (no-retry):   one hybrid retrieval pass, judge the top-k chunks, done.
Arm B (rule-retry): if the best entailment lands in the Partially band,
                    re-query with the claim's content words only and judge
                    the new chunks too — the verdict can only improve.

The retry rule is deliberately dumb: no LLM rewrites the query, just
stopword-stripping. Week-1 asks whether even this helps.

Compound claims ("X is A and Y is B") are decomposed first
(citationguard.verify.decompose): each subclaim gets its own retrieval +
judgement, and the verdicts merge weakest-link — a conjunction is only
as supported as its least-supported conjunct. Claims the conservative
splitter cannot certify come through as a single subclaim, so Arm A
behaviour on them is byte-for-byte what it was before.
"""
import json

from citationguard.config import (
    TH_SUPPORTED, TH_PARTIAL, TOP_K, GOLDEN_DIR, RESULTS_DIR,
)
from citationguard.verify.retrieve import PaperStore, tokenize
from citationguard.verify.judge import Judge
from citationguard.verify.decompose import decompose
from citationguard.verify.drift import analyze_drift


def _evidence_for(store: PaperStore, judge: Judge, text: str, paper: str,
                  arm: str) -> dict:
    """One retrieval + judgement pass over `text`, with the Arm-B retry."""
    first_hits = store.search(text, paper)
    first = judge.best_evidence(text, first_hits)
    record = dict(first)

    if arm == "rule_retry" and TH_PARTIAL <= first["score"] < TH_SUPPORTED:
        # re-query with content words only, judge any new evidence, keep the best
        retry_query = " ".join(tokenize(text))
        already = {c["text"] for c in first_hits}
        extra = [c for c in store.search(retry_query, paper, k=2 * TOP_K)
                 if c["text"] not in already]
        if extra:
            merged = judge.best_evidence(text, extra)
            if merged["score"] > record["score"]:
                record.update(merged)
        record["retried"] = True
        record["score_before_retry"] = first["score"]
    else:
        record["retried"] = False
    record["drift_signals"] = analyze_drift(text, record["evidence_text"])
    return record


def verify_claim(store: PaperStore, judge: Judge, claim: dict, arm: str) -> dict:
    result = {
        "claim_id": claim["claim_id"],
        "paper": claim["paper"],
        "gold": claim["gold"],
        "corruption": claim["corruption"],
        "claim": claim["text"],
    }
    subclaims = decompose(claim["text"])
    if len(subclaims) == 1:
        # Not compound (or the splitter was not sure): original behaviour.
        result.update(_evidence_for(store, judge, claim["text"],
                                    claim["paper"], arm))
        return result

    # Compound claim: verify each subclaim against its own best evidence.
    details, evidences = [], []
    for sc in subclaims:
        ev = _evidence_for(store, judge, sc["subclaim"], claim["paper"], arm)
        evidences.append(ev)
        details.append({
            "subclaim": sc["subclaim"],
            "fragment": sc["fragment"],
            "verdict": ev["verdict"],
            "score": ev["score"],
            "evidence_page": ev["evidence_page"],
            "evidence_section": ev["evidence_section"],
            "drift_signals": ev.get("drift_signals", {}),
            "evidence_text": ev["evidence_text"],
            "contradiction": ev.get("contradiction"),
            "counterpassage": ev.get("counterpassage"),
        })

    # Weakest-link merge: supported > partially > unsupported, take the min.
    # The weakest subclaim's evidence becomes the primary evidence fields.
    weakest = min(range(len(evidences)), key=lambda i: evidences[i]["score"])
    w = evidences[weakest]
    result.update({
        "score": w["score"],
        "contradiction": w.get("contradiction"),
        "verdict": w["verdict"],
        "evidence_page": w["evidence_page"],
        "evidence_section": w["evidence_section"],
        "evidence_text": w["evidence_text"],
        "drift_signals": w.get("drift_signals", {}),
        "retried": any(e["retried"] for e in evidences),
        "subclaims": details,
    })
    return result


def load_claims(path=GOLDEN_DIR / "claims_all.jsonl") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        claims = [json.loads(l) for l in f if l.strip()]
    # Keep both raw annotations for audit, but score against the adjudicated
    # label when the human-reviewed dataset has one.
    for claim in claims:
        if claim.get("gold_final") in {"supported", "partially", "unsupported"}:
            claim["gold_primary"] = claim["gold"]
            claim["gold"] = claim["gold_final"]
    return claims


def run(arm: str, claims_path=GOLDEN_DIR / "claims_all.jsonl",
        split: str | None = None) -> list[dict]:
    store = PaperStore()
    judge = Judge()
    claims = load_claims(claims_path)
    if split is not None:
        claims = [claim for claim in claims if claim.get("split") == split]
    if not claims:
        raise ValueError(f"No claims selected from {claims_path} (split={split!r})")
    missing = {c["paper"] for c in claims} - set(store.papers())
    if missing:
        raise KeyError(f"Claims reference papers not in index: {missing}")

    results = []
    for i, claim in enumerate(claims, 1):
        r = verify_claim(store, judge, claim, arm)
        results.append(r)
        flag = " *" if r.get("retried") else ""
        print(f"  [{i:>2}/{len(claims)}] {r['claim_id']} {r['gold']:<11} "
              f"-> {r['verdict']:<11} {r['score']:.2f}{flag}")

    RESULTS_DIR.mkdir(exist_ok=True)
    dataset_tag = "" if claims_path.name == "claims_all.jsonl" else f"_{claims_path.stem}"
    if split is not None:
        dataset_tag += f"_{split}"
    out = RESULTS_DIR / f"week1{dataset_tag}_{arm}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {out}")
    return results


if __name__ == "__main__":
    import sys
    run(sys.argv[1] if len(sys.argv) > 1 else "no_retry")
