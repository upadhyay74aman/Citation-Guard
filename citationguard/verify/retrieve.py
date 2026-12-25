"""retrieve.py — hybrid retrieval restricted to the cited paper.

Dense (bge cosine) and lexical (BM25) searches run over the *same paper's*
chunks only — a claim attributed to paper X can never borrow evidence
from paper Y. Rankings are fused with reciprocal-rank fusion.
"""
import re
import sqlite3

import numpy as np

from citationguard.config import (
    INDEX_DIR, EMBED_MODEL, QUERY_PREFIX, TOP_K, RRF_K,
)
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DB_PATH = INDEX_DIR / "citationguard.db"
_TOKEN = re.compile(r"[a-z0-9]+")

# Tiny stopword list: enough for BM25 and retry queries without a dependency.
STOPWORDS = set("""a an the and or of to in on for with without by from as is are was
were be been being this that these those it its their we our you your they them
he she his her not no can could would should may might will shall do does did
have has had than then so such very more most also both each other some any
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def fuse_ranks(dense_rank, lex_rank):
    """Return candidate offsets and scores, breaking fusion ties by source order."""
    fused = dict.fromkeys(range(len(dense_rank)), 0.0)
    for ranking in (dense_rank, lex_rank):
        for rank, j in enumerate(ranking, 1):
            fused[j] += 1.0 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda pair: -pair[1])


class PaperStore:
    """Loads the SQLite index once; answers hybrid queries per paper."""

    def __init__(self, *, embedder=None, chunks=None):
        self.embedder = embedder if embedder is not None else SentenceTransformer(EMBED_MODEL)
        if chunks is not None:
            self.chunks = [dict(c, id=i, vec=None) for i, c in enumerate(chunks, 1)]
            self.vecs = self.embedder.encode(
                [c["text"] for c in chunks], batch_size=32,
                normalize_embeddings=True, show_progress_bar=False)
        else:
            self._load_index()
        self.ids = [r["id"] for r in self.chunks]
        self.by_paper: dict[str, list[int]] = {}
        for i, c in enumerate(self.chunks):
            self.by_paper.setdefault(c["paper"], []).append(i)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def _load_index(self):
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT c.id, c.paper, c.page, c.section, c.text, e.vec "
            "FROM chunks c JOIN embeddings e ON e.chunk_id = c.id ORDER BY c.id"
        ).fetchall()
        conn.close()
        if not rows:
            raise RuntimeError("Index is empty — run ingest first.")

        self.chunks = [dict(r, vec=None) for r in rows]
        self.vecs = np.stack([
            np.frombuffer(r["vec"], dtype=np.float32) for r in rows
        ])

    def papers(self) -> list[str]:
        return sorted(self.by_paper)

    def search(self, query: str, paper: str, k: int = TOP_K) -> list[dict]:
        """RRF-fused dense+BM25 retrieval over one paper's chunks."""
        idx = self.by_paper.get(paper)
        if not idx:
            raise KeyError(
                f"Paper '{paper}' not in index. Available: {self.papers()}")

        # dense ranking (cosine == dot on normalized vectors)
        qv = self.embedder.encode(
            [QUERY_PREFIX + query], normalize_embeddings=True)[0]
        dense_scores = self.vecs[idx] @ qv
        dense_rank = np.argsort(-dense_scores)

        # lexical ranking
        bm25_scores = self.bm25.get_scores(tokenize(query))
        lex_rank = np.argsort(-bm25_scores[idx])

        # reciprocal-rank fusion
        top = fuse_ranks(dense_rank, lex_rank)[:k]
        return [
            {**self.chunks[idx[j]], "score": round(score, 5)}
            for j, score in top
        ]
