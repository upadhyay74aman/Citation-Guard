"""Paste a paragraph, extract claims with Qwen, and verify each claim.

Usage:
    python ask_paragraph.py "RAG may reduce hallucinations and uses retrieval." rag
"""
import sys

from citationguard.verify.claim_extractor import ClaimExtractor
from citationguard.verify.judge import Judge
from citationguard.verify.pipeline import verify_claim
from citationguard.verify.retrieve import PaperStore


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 3:
        print("Usage: python ask_paragraph.py \"paragraph\" paper")
        print("Papers: bm25, colbert, dpr, rag, specter")
        raise SystemExit(2)

    paragraph, paper = sys.argv[1], sys.argv[2]
    extractor = ClaimExtractor()
    extracted = extractor.extract(paragraph)
    if not extracted:
        print("No checkable claims were extracted.")
        return

    print(f"Extracted {len(extracted)} claim(s) with Qwen:\n")
    store, judge = PaperStore(), Judge()
    for i, item in enumerate(extracted, 1):
        claim = {
            "claim_id": f"interactive-{i}", "paper": paper,
            "gold": "unknown", "corruption": "", "text": item["claim"],
        }
        result = verify_claim(store, judge, claim, "no_retry")
        print(f"[{i}] {item['claim']}")
        print(f"    type={item['type']} hedges={item['hedges']}")
        print(f"    verdict={result['verdict'].upper()} score={result['score']:.2f}")
        print(f"    evidence=p.{result['evidence_page']} §{result['evidence_section']}")
        print(f"    {result['evidence_text'][:320]}...\n")


if __name__ == "__main__":
    main()
