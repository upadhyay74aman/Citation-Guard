"""demo_milestone1.py — the Milestone-1 viva demo.

Scope of this demo (and ONLY this):
  PDF (pre-ingested) -> chunks -> bge-small embeddings -> cosine similarity
  -> top-10 evidence chunks -> DeBERTa NLI (premise=evidence, hypothesis=claim)
  -> entailment / neutral / contradiction -> thresholded verdict.

No BM25, no rank fusion, no retry loops, no agentic components.

Usage:
    .venv/Scripts/python -X utf8 demo_milestone1.py
Then type:   <your claim> | <paper stem, e.g. rag>
             (empty line lists available papers; quit to exit)
"""
import numpy as np

from citationguard.config import QUERY_PREFIX, TH_SUPPORTED, TH_PARTIAL, TOP_K
from citationguard.verify.retrieve import PaperStore
from citationguard.verify.judge import Judge


def dense_search(store: PaperStore, query: str, paper: str) -> list[dict]:
    """Milestone-1 retrieval: cosine similarity only, one paper."""
    idx = store.by_paper[paper]
    qv = store.embedder.encode([QUERY_PREFIX + query],
                               normalize_embeddings=True)[0]
    scores = store.vecs[idx] @ qv          # cosine == dot on unit vectors
    order = np.argsort(-scores)[:TOP_K]
    return [{**store.chunks[idx[j]], "score": float(scores[j])}
            for j in order]


def verdict_from_entailment(e: float) -> str:
    """Milestone-1 verdict rule: entailment probability + two thresholds."""
    if e >= TH_SUPPORTED:
        return "supported"
    if e >= TH_PARTIAL:
        return "partially supported"
    return "unsupported"


def main():
    store = PaperStore()
    judge = Judge()
    print("CitationGuard — Milestone 1 demo (dense retrieval + NLI verdict)")
    print(f"papers: {', '.join(store.papers())}")
    print("format: <claim> | <paper>    (quit to exit)\n")

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.lower() in ("quit", "exit", "q"):
            break
        if "|" not in line:
            print("  use: <claim> | <paper>\n")
            continue
        claim, paper = (s.strip() for s in line.rsplit("|", 1))
        if paper not in store.by_paper:
            print(f"  unknown paper '{paper}'. available: "
                  f"{', '.join(store.papers())}\n")
            continue

        hits = dense_search(store, claim, paper)
        print(f"\n  top {len(hits)} chunks by cosine similarity "
              f"(paper: {paper}):")
        best_e, best = 0.0, None
        for c in hits:
            e, x = judge.score_pair(claim, c["text"])
            neutral = max(0.0, 1.0 - e - x)
            print(f"    p.{c['page']:<3} {c['section']:<22} "
                  f"cos={c['score']:.3f}  "
                  f"entail={e:.2f} neutral={neutral:.2f} contra={x:.2f}")
            if e > best_e:
                best_e, best = e, (c, e, x)

        c, e, x = best
        print(f"\n  best evidence (p.{c['page']}, {c['section']}):")
        print(f"    \"{c['text'][:180]}...\"\n")
        print(f"  NLI scores for best chunk:  entail={e:.2f}  "
              f"neutral={max(0.0, 1 - e - x):.2f}  contra={x:.2f}")
        print(f"  VERDICT: {verdict_from_entailment(e).upper()}  "
              f"(entailment {e:.2f} vs thresholds 0.60 / 0.35)\n")


if __name__ == "__main__":
    main()
