"""ask.py — interactive claim console (pure RAG, no training).

Type a claim, optionally name the paper to search (or press Enter to
search all five). Prints the top-k retrieved evidence chunks with
entailment scores, then the verdict. Ctrl+C or 'quit' to exit.

  python ask.py
  python ask.py "ColBERT uses a MaxSim operator" colbert
"""
import sys

from citationguard.config import ROOT, TOP_K
from citationguard.eval.trainable import feature_row
from citationguard.verify.drift import analyze_drift
from citationguard.verify.retrieve import PaperStore
from citationguard.verify.judge import Judge


def ask(store: PaperStore, judge: Judge, claim: str, paper: str | None) -> None:
    papers = [paper] if paper else store.papers()
    print(f"\nclaim: {claim}")
    print(f"searching: {', '.join(papers)} (top {TOP_K} per paper)\n")

    all_hits = []
    for p in papers:
        hits = store.search(claim, p)
        all_hits.extend(hits)
        for c in hits:
            e, x = judge.score_pair(claim, c["text"])
            print(f"  [{p}] p.{c['page']:>2} §{c['section']:<6} "
                  f"entail={e:.2f} contra={x:.2f}  {c['text'][:75]}...")

    best = judge.best_evidence(claim, all_hits)
    drift = analyze_drift(claim, best["evidence_text"])
    print(f"\nVERDICT: {best['verdict'].upper()}  "
          f"(entailment {best['score']:.2f}, paired contradiction "
          f"{best['contradiction']:.2f} · p.{best['evidence_page']}, "
          f"§{best['evidence_section']})")
    print(f"evidence: \"{best['evidence_text']}\"\n")

    model_path = ROOT / "models" / "claim_verifier.joblib"
    if model_path.exists():
        from joblib import load

        saved = load(model_path)
        row = {"claim": claim, "paper": best.get("paper") or papers[0],
               **best, "drift_signals": drift}
        features = [feature_row(row)]
        predicted = saved["model"].predict(features)[0]
        probs = saved["model"].predict_proba(features)[0]
        confidence = max(probs)
        print(f"EXPERIMENTAL LEARNED DECISION: {str(predicted).upper()} "
              f"(top class probability {confidence:.2f}; "
              f"C={saved['C']:.3g}, trained on "
              f"{saved['deployment_fit_rows']} labelled claims)\n")


def main() -> None:
    # Windows PowerShell may default to CP1252; evidence sections can contain
    # Unicode symbols. Keep the interactive demo reliable across terminals.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = sys.argv[1:]
    store = PaperStore()
    judge = Judge()
    print(f"CitationGuard console — papers: {', '.join(store.papers())}")
    print("Type a claim. Format: <claim> | <paper>   (paper optional)\n")

    if args:
        ask(store, judge, args[0], args[1] if len(args) > 1 else None)
        return

    while True:
        try:
            line = input("claim> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break
        if not line or line.lower() in ("quit", "exit", "q"):
            break
        claim, _, paper = (s.strip() for s in line.partition("|"))
        try:
            ask(store, judge, claim, paper or None)
        except KeyError as e:
            print(f"  {e}")


if __name__ == "__main__":
    main()
