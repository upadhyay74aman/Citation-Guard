"""chunk.py — page records -> overlapping evidence chunks.

Chunks are ~CHUNK_TOKENS whitespace tokens with CHUNK_OVERLAP carried
between consecutive chunks of the same (paper, section, page). Every
chunk keeps its page and section so verdicts can cite
"p. 4, §3.1" — the evidence must be traceable to the source.
"""
import json

from citationguard.config import (
    CHUNK_TOKENS, CHUNK_OVERLAP, MIN_CHUNK_TOKENS, INDEX_DIR,
)


def chunk_page(page: dict) -> list[dict]:
    words = page["text"].split()
    n = len(words)
    if n <= MIN_CHUNK_TOKENS:
        return [dict(page, text=page["text"], n_tokens=n)] if n else []

    overlap = max(1, int(CHUNK_TOKENS * CHUNK_OVERLAP))
    chunks, start = [], 0
    while start < n:
        end = min(start + CHUNK_TOKENS, n)
        chunk = {
            "page": page["page"],
            "section": page["section"],
            "text": " ".join(words[start:end]),
            "n_tokens": end - start,
        }
        chunks.append(chunk)
        if end == n:
            break
        start = end - overlap
    return chunks


def chunk_all(pages_by_paper: dict[str, list[dict]]) -> list[dict]:
    chunks = []
    for paper, pages in pages_by_paper.items():
        for page in pages:
            chunks.extend(dict(c, paper=paper) for c in chunk_page(page))
    return chunks


def build() -> list[dict]:
    with open(INDEX_DIR / "pages.json", encoding="utf-8") as f:
        pages_by_paper = json.load(f)
    chunks = chunk_all(pages_by_paper)
    with open(INDEX_DIR / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    print(f"  {len(chunks)} chunks from {len(pages_by_paper)} papers")
    return chunks


if __name__ == "__main__":
    build()
