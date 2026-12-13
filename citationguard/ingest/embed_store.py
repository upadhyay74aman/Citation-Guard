"""embed_store.py — embed chunks and persist everything to SQLite.

Chunks live in a `chunks` table; bge embeddings live as float32 BLOBs in
`embeddings`. Evidence is always served verbatim from this store — the
pipeline never generates or paraphrases evidence.
"""
import json
import sqlite3

import numpy as np

from citationguard.config import INDEX_DIR, EMBED_MODEL
from sentence_transformers import SentenceTransformer

DB_PATH = INDEX_DIR / "citationguard.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    paper TEXT NOT NULL,
    page INTEGER NOT NULL,
    section TEXT NOT NULL,
    text TEXT NOT NULL,
    n_tokens INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id),
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL
);
"""


def embed_store() -> None:
    with open(INDEX_DIR / "chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)

    model = SentenceTransformer(EMBED_MODEL)  # passages get no query prefix
    texts = [c["text"] for c in chunks]
    vecs = model.encode(texts, batch_size=32, normalize_embeddings=True,
                        show_progress_bar=True)
    vecs = np.asarray(vecs, dtype=np.float32)

    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    conn.execute("DELETE FROM chunks")
    conn.execute("DELETE FROM embeddings")
    for c, v in zip(chunks, vecs):
        cur = conn.execute(
            "INSERT INTO chunks (paper, page, section, text, n_tokens) "
            "VALUES (?, ?, ?, ?, ?)",
            (c["paper"], c["page"], c["section"], c["text"], c["n_tokens"]),
        )
        conn.execute(
            "INSERT INTO embeddings (chunk_id, dim, vec) VALUES (?, ?, ?)",
            (cur.lastrowid, v.shape[0], v.tobytes()),
        )
    conn.commit()
    conn.close()
    print(f"  {len(chunks)} chunks embedded ({vecs.shape[1]}-d) -> {DB_PATH.name}")


if __name__ == "__main__":
    embed_store()
