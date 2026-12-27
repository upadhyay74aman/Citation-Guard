"""Run the optional paired abstract benchmark without loading the pilot index."""
import argparse
import gc
import json
from pathlib import Path

from citationguard.config import (
    RESULTS_DIR, TOP_K, RRF_K, QUERY_PREFIX, EMBED_MODEL, NLI_MODEL, ROUTER_MODEL,
    TH_SUPPORTED, TH_PARTIAL, TH_CONTRADICT,
)
from citationguard.eval import benchmark as bench
from citationguard.eval.comparison import summarize


def write_results(pairs, gold, hashes, nli, qwen, device, smoke=False):
    import torch
    import transformers

    report = summarize(pairs, gold, nli, qwen)
    report.update(
        dataset="SciFact train, explicit labels only, excluding claims and papers from dev",
        scope="abstracts only", smoke=smoke, hashes=hashes,
        settings=dict(top_k=TOP_K, budget=3, rrf_k=RRF_K, query_prefix=QUERY_PREFIX,
                      supported=TH_SUPPORTED, partial=TH_PARTIAL, contradiction_gate=TH_CONTRADICT,
                      reranker=bench.RERANKER, reranker_revision=bench.REVISION,
                      snapshots={name: Path(repo).name if Path(repo).is_dir() else repo
                                 for name, repo in (("bge", EMBED_MODEL), ("deberta", NLI_MODEL),
                                                    ("qwen", ROUTER_MODEL))},
                      device=device, torch=str(torch.__version__), transformers=transformers.__version__))
    local = bench.ROOT / "results"
    local.mkdir(parents=True, exist_ok=True)
    folder = local if smoke else RESULTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    prefix = "research_smoke" if smoke else "research_benchmark"
    with (local / (prefix + ".jsonl")).open("w", encoding="utf8") as f:
        for p in pairs:
            row = dict(claim_id=p.claim_id, doc_id=p.doc_id, gold=gold[p.key][0],
                       nli=nli[p.key], qwen=qwen[p.key])
            f.write(json.dumps(row) + "\n")
    path = folder / (prefix + ".json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"Saved {path}")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="Run eight pairs and write only to the ignored data directory.")
    args = parser.parse_args()
    pairs, gold, hashes = bench.dataset()
    if args.smoke:
        pairs = pairs[:8]
        gold = {p.key: gold[p.key] for p in pairs}

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing {len(pairs)} pairs on {device}. Starting Qwen", flush=True)
    qwen = bench.qwen_only(pairs, device)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    print("Ranking abstract sentences with BM25 and BGE", flush=True)
    ranks = bench.hybrid(pairs, device)
    print("Reranking with MiniLM", flush=True)
    cross = bench.rerank(pairs, ranks, device)
    print("Checking evidence with DeBERTa", flush=True)
    nli = bench.verify(pairs, {"hybrid": ranks, "reranked": cross}, device)
    write_results(pairs, gold, hashes, nli, qwen, device, smoke=args.smoke)


if __name__ == "__main__":
    main()
