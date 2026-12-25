"""Compare ranked evidence sentences within each cited SciFact dev abstract."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from citationguard.config import EMBED_MODEL, QUERY_PREFIX, RESULTS_DIR, RRF_K
from citationguard.verify.retrieve import SentenceTransformer, fuse_ranks, tokenize
from run_scifact_external import DATA_DIR, paper_label, read_jsonl, sha256

SEED = 42
REPS = 5000


def metrics(order, rationales):
    # Multiple rationales are alternatives. Each individual set is conjunctive.
    ranks = {int(index): position for position, index in enumerate(order, 1)}
    relevant = set.union(*rationales)
    first = min(ranks[i] for i in relevant)
    complete = min(max(ranks[i] for i in group) for group in rationales)
    return dict(hit1=int(first == 1), hit3=int(first <= 3),
                recall3=sum(ranks[i] <= 3 for i in relevant) / len(relevant),
                complete3=int(complete <= 3), mrr=1 / first)


def paired(rows, baseline):
    # Resample whole claims, retaining the pair-weighted denominator.
    ids, groups = np.unique([r['id'] for r in rows], return_inverse=True)
    delta = np.array([r['rrf']['complete3'] - r[baseline]['complete3'] for r in rows])
    draws = np.random.default_rng(SEED).integers(len(ids), size=(REPS, len(ids)))
    sums = np.bincount(groups, weights=delta)
    sizes = np.bincount(groups)
    samples = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return dict(delta=float(delta.mean()), wins=int(sum(delta > 0)),
                losses=int(sum(delta < 0)), ci95=np.quantile(samples, [.025, .975]).tolist())


def main():
    dev, corpus = DATA_DIR / 'claims_dev.jsonl', DATA_DIR / 'corpus.jsonl'
    claims = read_jsonl(dev)
    docs = {str(d['doc_id']): d['abstract'] for d in read_jsonl(corpus)}
    pairs = [(c, str(d)) for c in claims for d in c['cited_doc_ids']]
    eligible = [(c, d) for c, d in pairs if c['evidence'].get(d)]
    if not eligible:
        raise ValueError('No annotated cited pairs')
    candidates = {d: docs[d] for _, d in pairs}
    offsets, sentences = {}, []
    for d, abstract in candidates.items():
        offsets[d] = np.arange(len(sentences), len(sentences) + len(abstract))
        sentences.extend(abstract)
    model = SentenceTransformer(EMBED_MODEL)
    vectors = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
    queries = model.encode([QUERY_PREFIX + c['claim'] for c, _ in eligible],
                           normalize_embeddings=True, show_progress_bar=False)
    bm25 = BM25Okapi([tokenize(s) for s in sentences])
    rows = []
    for (claim, doc), q in zip(eligible, queries):
        idx = offsets[doc]
        dense = np.argsort(-(vectors[idx] @ q), kind='stable')
        lex = np.argsort(-bm25.get_scores(tokenize(claim['claim']))[idx], kind='stable')
        orders = dict(source=range(len(idx)), bm25=lex, bge=dense,
                      rrf=[i for i, _ in fuse_ranks(dense, lex)])
        gold = [set(x['sentences']) for x in claim['evidence'][doc]]
        if any(not g or not g <= set(range(len(idx))) for g in gold):
            raise ValueError(f"Invalid rationale for {claim['id']} in {doc}")
        rows.append(dict(id=claim['id'], paper=doc, n=len(idx), label=paper_label(claim, doc),
                         **{k: metrics(order, gold) for k, order in orders.items()}))

    def summarize(group):
        return {name: {key: float(np.mean([r[name][key] for r in group]))
                       for key in rows[0][name]} for name in ('source', 'bm25', 'bge', 'rrf')}

    longer = [r for r in rows if r['n'] > 3]
    report = dict(split='SciFact dev, cited abstract sentences only',
                  pairs=len(rows), excluded_no_annotation=len(pairs)-len(rows),
                  claims=len({r['id'] for r in rows}), papers=len({r['paper'] for r in rows}),
                  labels=Counter(r['label'] for r in rows), candidates=len(sentences),
                  pool_papers=len(candidates), model='BAAI/bge-small-en-v1.5',
                  snapshot=Path(EMBED_MODEL).name if Path(EMBED_MODEL).is_dir() else None,
                  query_prefix=QUERY_PREFIX, rrf_k=RRF_K, device=str(model.device),
                  hashes={p.name: sha256(p) for p in (dev, corpus)},
                  overall=summarize(rows), longer_pairs=len(longer),
                  longer_than_three=summarize(longer) if longer else None,
                  bootstrap=dict(unit='claim', seed=SEED, replicates=REPS),
                  rrf_minus_complete3={k: paired(rows, k) for k in ('bm25', 'bge')})
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / 'retrieval_summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    (RESULTS_DIR / 'retrieval_pairs.jsonl').write_text(
        ''.join(json.dumps(row)+'\n' for row in rows), encoding='utf8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
