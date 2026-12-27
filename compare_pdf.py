"""Inspect an optional cross-encoder reranking of one PDF's hybrid candidates."""
import argparse
import sys
from pathlib import Path

from citationguard.eval.benchmark import Pair, rerank
from web_app import PDF_LIMIT, parse_pdf


def compare_pdf(path, claim):
    if path.stat().st_size > PDF_LIMIT:
        raise ValueError("PDF limit is 20 MiB.")
    if not 1 <= len(claim.strip()) <= 1500:
        raise ValueError("Expected one claim of 1 to 1500 characters.")
    pages = parse_pdf(path.read_bytes())
    from citationguard.ingest.chunk import chunk_all
    from citationguard.verify.judge import Judge
    from citationguard.verify.retrieve import PaperStore, tokenize

    chunks = chunk_all({"source": pages})
    if not any(tokenize(c["text"]) for c in chunks):
        raise ValueError("No searchable English text found.")
    hits = PaperStore(chunks=chunks).search(claim, "source")
    judge = Judge(review=True)
    pair = Pair(1, 1, claim, tuple(c["text"] for c in hits))
    order = list(range(len(hits)))
    cross = rerank([pair], {pair.key: order}, judge.device)[pair.key]
    for name, ranking in (("Hybrid", order), ("MiniLM", cross)):
        candidates = [hits[i] for i in ranking[:3]]
        result = judge.best_evidence(claim, candidates)
        print(f"\n{name} | original ranks {[i+1 for i in ranking[:3]]}")
        print(f"Pages {[c['page'] for c in candidates]} | model verdict {result['verdict']}")
        print(f"Selected p. {result['evidence_page']} | {result['evidence_text']}")
        counter = result.get("counterpassage")
        if counter:
            print(f"Possible conflict p. {counter['page']} | {counter['evidence']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("claim")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        compare_pdf(args.pdf, args.claim)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
