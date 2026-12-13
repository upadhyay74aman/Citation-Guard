"""Compare a direct Qwen judge with the DeBERTa judge on the same evidence.

Usage:
    python run_llm_baseline.py --limit 5
    python run_llm_baseline.py
"""
import argparse
import json

from citationguard.config import GOLDEN_DIR, RESULTS_DIR
from citationguard.verify.llm_judge import LLMJudge
from citationguard.verify.pipeline import load_claims
from citationguard.verify.retrieve import PaperStore
from citationguard.verify.judge import Judge
from citationguard.eval.metrics import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0,
                        help="run only the first N claims for a smoke test")
    args = parser.parse_args()
    claims = load_claims(GOLDEN_DIR / "claims_all.jsonl")
    if args.limit:
        claims = claims[:args.limit]

    store, nli, llm = PaperStore(), Judge(), LLMJudge()
    results = []
    for i, claim in enumerate(claims, 1):
        hits = store.search(claim["text"], claim["paper"])
        nli_result = nli.best_evidence(claim["text"], hits)
        llm_result = llm.judge(claim["text"], hits)
        result = {**claim, "verdict": llm_result["verdict"],
                  "llm_reason": llm_result.get("reason", ""),
                  "llm_evidence_index": llm_result.get("evidence_index", 0),
                  "nli_verdict": nli_result["verdict"],
                  "nli_score": nli_result["score"]}
        results.append(result)
        print(f"[{i}/{len(claims)}] {claim['claim_id']} gold={claim['gold']} "
              f"LLM={result['verdict']} NLI={result['nli_verdict']}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "llm_judge_baseline.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"\nLLM judge metrics: {evaluate(results, 'Qwen direct judge')}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
