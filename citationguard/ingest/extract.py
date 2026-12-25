"""extract.py — PDF -> page records (column-aware, unicode-clean).

Each PDF in data/papers/ becomes a list of {page, section, text} records,
where `section` is the last numbered heading seen in reading order
(e.g. "3.1", "abstract") — a cheap but effective section signal.

Pipeline (fixes the pilot-run retrieval misses):
1. Block-level extraction (page.get_text("blocks")) instead of raw
   "text" mode, so reading order is under our control.
2. Column detection per page: pages with >= 2 fully-left and >= 2
   fully-right blocks (relative to the page midline) are read
   column-by-column, top-to-bottom. Full-width blocks (title, figures,
   footnotes) segment the page vertically: each segment reads left
   column, then right column. Single-column pages fall back to a plain
   top-to-bottom sort.
3. Unicode cleanup BEFORE anything is written: NFKC (fixes the "ﬁ"
   ligature), sensible ASCII replacements for math/typographic chars,
   and diacritic folding ("Spärck" -> "Sparck") so keyword search hits.
   Line-break hyphenation is joined ("ef- ficient" -> "efficient").
4. Running headers/footers: short lines in the top/bottom margin whose
   digit-masked text repeats on >= 3 pages are stripped, as is obvious
   front-matter chrome (DOI line, arXiv stamp, journal banner).
5. Contents pages (e.g. the bm25 monograph's front matter) are dropped,
   and the title + abstract form their own clean record with section
   "abstract", placed before the remaining content of that page.

Output contract (unchanged): extract_all() writes data/index/pages.json
as {paper_stem: [{"page": int, "section": str, "text": str}, ...]}.
"""
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf as fitz

from citationguard.config import PAPERS_DIR, INDEX_DIR

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------
HEADING = re.compile(r"^\s*(\d+(?:\.\d+){0,2})\s+[A-Z]")
LONE_SECTION_NO = re.compile(r"\d+(?:\.\d+){0,2}")

ABSTRACT_MARKER = re.compile(r"^\s*abstract\s*[:.]?\s*$", re.IGNORECASE)
ABSTRACT_STOP = re.compile(
    r"^(acm reference|permission to|ccs concepts|categories and subject|"
    r"keywords?\s*[:\-–]|references)\b",
    re.IGNORECASE,
)

# Journal / preprint chrome that carries no evidence.
FRONT_JUNK = re.compile(
    r"(^arxiv:\s*\d{4}\.\d{4,}"
    r"|doi\s*:\s*10\."
    r"|https?://(dx\.)?doi\.org"
    r"|^foundations and trends"
    r"|^downloaded from"
    r"|^proceedings of the)",
    re.IGNORECASE,
)

# "1 Introduction 334" / "4.2 The Unified Model 372 ..." (contents entries).
CONTENTS_LINE = re.compile(r"^\d+(?:\.\d+)*\s+\S.*\s\d+$")

# ---------------------------------------------------------------------------
# Unicode cleanup
# ---------------------------------------------------------------------------
_CHAR_MAP = {
    # typographic dashes and quotes
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
    "―": "-", "−": "-",
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "…": "...",
    # math / symbols
    "×": "x", "≤": "<=", "≥": ">=", "≠": "!=",
    "≈": "~=", "→": "->", "↔": "<->", "⇒": "=>",
    "⋅": ".", "·": ".",
    " ": " ",   # no-break space (NFKC also handles it; belt and braces)
    "­": "",    # soft hyphen
}


def clean_text(s: str) -> str:
    """NFKC-normalize, map math/typographic chars to ASCII, fold accents.

    'Eﬀicient' -> 'Efficient', 'Spärck Jones' -> 'Sparck Jones',
    'Rocktäschel' -> 'Rocktaschel' — so keyword search matches.
    """
    s = unicodedata.normalize("NFKC", s)          # ligatures, fullwidth, ...
    for src, dst in _CHAR_MAP.items():
        s = s.replace(src, dst)
    s = unicodedata.normalize("NFKD", s)          # split base + combining marks
    s = "".join(c for c in s
                if not unicodedata.category(c).startswith("M"))  # drop marks
    return unicodedata.normalize("NFC", s)


def _dehyphenate_join(parts: list[str]) -> str:
    """Join text fragments, merging words hyphen-split at a line break.

    Only merges when the continuation starts with a lowercase letter (the
    usual sign of an automatic line-break hyphen rather than a compound).
    """
    lines = [l for p in parts for l in p.split("\n")]
    out = ""
    for line in lines:
        p = line.strip()
        if not p:
            continue
        if out.endswith("-") and p[:1].islower():
            out = out[:-1] + p
        elif out:
            out = out + " " + p
        else:
            out = p
    return out


def _first_line(text: str) -> str:
    return text.split("\n", 1)[0].strip()


def _block_text(raw: str) -> str:
    """Cleaned block text with line breaks preserved (heading detection
    works line-by-line, like the original extractor)."""
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    out_lines = []
    for l in lines:
        if out_lines and out_lines[-1].endswith("-") and l[:1].islower():
            out_lines[-1] = out_lines[-1][:-1] + l
        else:
            out_lines.append(l)
    return "\n".join(out_lines)


# ---------------------------------------------------------------------------
# Page -> ordered blocks
# ---------------------------------------------------------------------------
def _page_blocks(page) -> list[dict]:
    """Clean text blocks of one page, minus chrome and vertical margin text."""
    width = page.rect.width
    blocks = []
    for b in page.get_text("blocks"):
        x0, y0, x1, y1, raw, _no, btype = b[:7]
        if btype != 0:  # image block
            continue
        text = clean_text(_block_text(raw))
        if not text:
            continue
        # Rotated margin text (the arXiv side stamp): tall, narrow, long.
        if (x1 - x0) < 0.12 * width and (y1 - y0) > 2 * (x1 - x0) and len(text) > 15:
            continue
        if FRONT_JUNK.search(text):
            continue
        blocks.append({"bbox": (x0, y0, x1, y1), "text": text})
    return blocks


def _is_margin_line(block: dict, page_height: float) -> bool:
    """Candidate running header / page-number footer line."""
    x0, y0, x1, y1 = block["bbox"]
    text = block["text"]
    if y1 < 60.0:  # running-head band at the top of the page
        return True
    # page-number footer: near the bottom, short, essentially digit-only
    return (y0 > 0.80 * page_height and len(text) <= 15
            and not re.search(r"[a-z]{3}", text))


def _order_blocks(blocks: list[dict], width: float) -> list[dict]:
    """Reading order: column-aware for 2-column pages, else top-to-bottom."""
    mid = width / 2.0
    left = [b for b in blocks if b["bbox"][2] <= mid - 5]
    right = [b for b in blocks if b["bbox"][0] >= mid + 5]
    spanning = [b for b in blocks
                if b["bbox"][2] > mid - 5 and b["bbox"][0] < mid + 5]

    two_col = (len(left) >= 2 and len(right) >= 2
               and len(spanning) < len(left) + len(right))
    if not two_col:
        return sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))

    # Full-width blocks (title, figures, footnotes) split the page into
    # vertical segments; within each segment read left column, then right.
    spanning.sort(key=lambda b: b["bbox"][1])
    sentinel = {"bbox": (0, width * 2, 0, width * 2), "text": ""}
    ordered, seg_top = [], 0.0
    for s in spanning + [sentinel]:
        seg_bottom = s["bbox"][1]
        for col in (left, right):
            col_seg = [b for b in col if seg_top <= b["bbox"][1] < seg_bottom]
            col_seg.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
            ordered.extend(col_seg)
        ordered.append(s)
        seg_top = s["bbox"][3]
    return [b for b in ordered if b["text"]]


def _merge_lone_headings(texts: list[str]) -> list[str]:
    """Merge '2' + 'Development of the Basic Model' style split headings."""
    out, i = [], 0
    while i < len(texts):
        t = texts[i].strip()
        if LONE_SECTION_NO.fullmatch(t) and i + 1 < len(texts):
            nxt = _first_line(texts[i + 1])
            if nxt and nxt[0].isupper() and len(nxt) < 80:
                out.append(f"{t} {texts[i + 1].strip()}")
                i += 2
                continue
        out.append(t)
        i += 1
    return out


# ---------------------------------------------------------------------------
# Running headers / footers
# ---------------------------------------------------------------------------
def _strip_repeated_headers(pages: list[list[dict]], heights: list[float]) -> None:
    """Drop margin lines whose digit-masked text repeats on >= 3 pages."""
    counts: Counter = Counter()
    for blocks, height in zip(pages, heights):
        seen = set()
        for b in blocks:
            if _is_margin_line(b, height):
                key = re.sub(r"\d+", "#", b["text"])
                if key not in seen:
                    seen.add(key)
                    counts[key] += 1
    repeated = {k for k, n in counts.items() if n >= 3}
    if not repeated:
        return
    for blocks, height in zip(pages, heights):
        blocks[:] = [b for b in blocks
                     if not (_is_margin_line(b, height)
                             and re.sub(r"\d+", "#", b["text"]) in repeated)]


# ---------------------------------------------------------------------------
# Front matter: contents pages + title/abstract record
# ---------------------------------------------------------------------------
def _has_abstract_marker(blocks: list[dict]) -> bool:
    return any(ABSTRACT_MARKER.match(_first_line(b["text"])) for b in blocks)


def _is_contents_page(blocks: list[dict], in_contents: bool) -> bool:
    """A page carrying a standalone 'Contents' title, or a continuation of
    one while most of its lines are contents entries."""
    if any(b["text"].strip().lower() == "contents" for b in blocks):
        return True
    if not in_contents or _has_abstract_marker(blocks):
        return False
    lines = [l for b in blocks for l in b["text"].splitlines() if l.strip()]
    if not lines:
        return False
    hits = sum(1 for l in lines if CONTENTS_LINE.match(l.strip()))
    return hits / len(lines) > 0.5


def _split_title_abstract(ordered: list[dict]) -> tuple[list[dict], list[dict]]:
    """Pull the title + abstract blocks (in reading order) out of page 1.

    Returns (front_record_blocks, remaining_blocks). If no abstract marker
    is found, returns ([], ordered).
    """
    marker_idx = next((i for i, b in enumerate(ordered)
                       if ABSTRACT_MARKER.match(_first_line(b["text"]))), None)
    if marker_idx is None:
        return [], ordered
    end = len(ordered)
    for i in range(marker_idx + 1, len(ordered)):
        first_line = _first_line(ordered[i]["text"])
        if HEADING.match(first_line) or ABSTRACT_STOP.match(first_line):
            end = i
            break
    return ordered[:end], ordered[end:]


# ---------------------------------------------------------------------------
# Paper-level extraction
# ---------------------------------------------------------------------------
def _section_marks(blocks, text, previous):
    """Track headings inside an uploaded page without splitting retrieval chunks."""
    marks = [(0, previous)]
    start = 0
    for block in blocks:
        title = " ".join(block.split())
        if len(title) > 90 or title.endswith("."):
            continue
        match = re.match(r"^(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+[A-Z][a-zA-Z]", title)
        if match:
            section = match[1]
        elif title.lower() in {"references", "bibliography", "appendix"}:
            section = title.lower()
        else:
            continue
        position = text.find(title, start)
        if position >= 0:
            marks.append((position, section))
            start = position + len(title)
    return marks


def extract_paper(pdf_path: Path | bytes) -> list[dict]:
    doc = (fitz.open(stream=pdf_path, filetype="pdf")
           if isinstance(pdf_path, bytes) else fitz.open(pdf_path))
    try:
        if isinstance(pdf_path, bytes):
            if not doc.is_pdf or doc.needs_pass:
                raise ValueError("Please provide an unlocked PDF.")
            if len(doc) > 200:
                raise ValueError("Use a PDF with at most 200 pages.")
        raw_pages = [_page_blocks(p) for p in doc]
        heights = [p.rect.height for p in doc]
        widths = [p.rect.width for p in doc]
        _strip_repeated_headers(raw_pages, heights)

        records: list[dict] = []
        section = "front"
        upload_section = None
        in_contents = False
        abstract_done = False

        for i, blocks in enumerate(raw_pages):
            if _is_contents_page(blocks, in_contents):
                in_contents = True
                continue
            in_contents = False

            ordered = _order_blocks(blocks, widths[i])
            texts = _merge_lone_headings([b["text"] for b in ordered])

            # Title + abstract become their own clean first record.
            if not abstract_done and _has_abstract_marker(ordered):
                front, rest = _split_title_abstract(ordered)
                front_text = " ".join(
                    _dehyphenate_join([b["text"] for b in front]).split())
                if front_text:
                    records.append({"page": i + 1, "section": "abstract",
                                    "text": front_text})
                ordered = rest
                texts = _merge_lone_headings([b["text"] for b in ordered])
                abstract_done = True

            # advance section marker on numbered headings in reading order
            for t in texts:
                for line in t.splitlines():
                    if len(line) <= 90 and (m := HEADING.match(line)):
                        section = m.group(1)

            text = " ".join(_dehyphenate_join(texts).split())
            if text:
                records.append({"page": i + 1, "section": section, "text": text})
                if isinstance(pdf_path, bytes):
                    marks = _section_marks(texts, text, upload_section)
                    records[-1]["marks"] = marks
                    upload_section = marks[-1][1]
        return records
    finally:
        doc.close()


def extract_all() -> dict[str, list[dict]]:
    pdfs = sorted(PAPERS_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found in {PAPERS_DIR}. "
                 "Download the five papers (see README) and drop them there.")
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for pdf in pdfs:
        pages = extract_paper(pdf)
        out[pdf.stem] = pages
        print(f"  {pdf.name}: {len(pages)} pages, "
              f"{sum(len(p['text'].split()) for p in pages)} tokens")
    with open(INDEX_DIR / "pages.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    return out


if __name__ == "__main__":
    extract_all()
