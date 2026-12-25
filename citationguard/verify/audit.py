"""Review cues for the dashboard. Never used as input to the judge."""
import re
from decimal import Decimal

CITE = re.compile(r"\[(\d{1,4}(?:\s*(?:,|[-–])\s*\d{1,4})*)\]")
VALUE = re.compile(
    r"(?<![\w.])(?:(?P<stat>p|r|F1|AUC|accuracy|precision|recall)\s*"
    r"(?P<op><=|>=|=|<|>|≤|≥)\s*)?"
    r"(?P<num>[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[.]\d+)"
    r"(?:\s*(?P<unit>%|percent(?:age)?\s+points?\b|percent\b|ms\b|kg\b|mg\b|s\b))?"
    r"(?!\w)", re.I)


def quantities(text):
    for match in VALUE.finditer(CITE.sub(" ", text)):
        value = Decimal(match["num"].replace(",", "").replace("−", "-"))
        unit = (match["unit"] or "").lower()
        unit = "%" if unit == "percent" else "pp" if "point" in unit else unit
        op = (match["op"] or "").replace("≤", "<=").replace("≥", ">=")
        yield match[0], (value, unit, (match["stat"] or "").lower(), op)


def numeric_review(claim, evidence):
    found = list(quantities(evidence))
    missing = [raw for raw, key in quantities(claim)
               if not any(key[:2] == candidate[:2] and
                          (not key[2] or key[2:] == candidate[2:])
                          for _, candidate in found)]
    return {"unmatched": missing, "passage_values": [raw for raw, _ in found][:15]}


def counterpassage(claim, windows):
    """Find a topical contradiction for inspection without changing the NLI verdict."""
    from citationguard.verify.retrieve import tokenize
    terms = {t for t in tokenize(claim) if not t.isdigit()}
    # A result for another named task can share most of the vocabulary.
    # Require explicit named qualifiers beyond the start of the sentence.
    names = {m[0].lower() for m in re.finditer(r"\b[A-Z][A-Za-z0-9]+\b", claim.strip())
             if m.start() > 0}
    names &= terms
    matches = []
    for w in windows:
        if w["contradiction"] < 0.9:
            continue
        shared = terms.intersection(tokenize(w["text"]))
        if len(shared) < 2 or len(shared) * 3 < len(terms) * 2 or not names <= shared:
            continue
        matches.append((len(shared), w))
    if not matches:
        return None
    _, chosen = max(matches, key=lambda v: (v[0], v[1]["contradiction"], -len(v[1]["text"])))
    return {"claim": claim, "page": chosen["page"], "section": chosen["section"],
            "evidence": chosen["text"], "contradiction": round(chosen["contradiction"], 4),
            "entailment": round(chosen["entailment"], 4)}


def passage_section(pages, number, quote):
    """Locate the heading nearest the end of the selected sentence window."""
    for page in pages:
        if page["page"] != number:
            continue
        pos = page["text"].find(quote)
        if pos < 0:
            continue
        if "marks" not in page:
            return page["section"]
        for offset, section in reversed(page["marks"]):
            if offset < pos + len(quote):
                return section
    return None


def manuscript_candidates(pages):
    """Keep source sentences editable and expand grouped numbered references."""
    rows = []
    for page in pages:
        body = re.split(r"\b(?:References|Bibliography)\s+\[\d+\]", page["text"], 1, flags=re.I)
        for sentence in re.split(r"(?<=[.!?])\s+", body[0]):
            claim = re.sub(r"\s+([.,!?])", r"\1", CITE.sub("", sentence)).strip()
            if not re.search(r"\w", claim):
                continue
            refs = {}
            for group in CITE.findall(sentence):
                for part in group.split(","):
                    bounds = list(map(int, re.split("[-–]", part)))
                    if not 0 <= bounds[-1] - bounds[0] <= 50:
                        raise ValueError("Check the citation range and try a shorter excerpt.")
                    for ref in range(bounds[0], bounds[-1]+1):
                        refs[ref] = None
            for ref in refs:
                if len(rows) == 250:
                    raise ValueError("More than 250 checks. Paste a shorter excerpt.")
                rows.append(dict(ref=ref, text=claim, original=sentence, page=page["page"]))
        if len(body) > 1:
            break
    bibliography = re.split(r"\b(?:References|Bibliography)\s+(?=\[\d+\])",
                            " ".join(p["text"] for p in pages), 1, flags=re.I)
    if len(bibliography) == 2:
        entries = re.split(r"\[(\d{1,4})\]", bibliography[1])
        refs = {int(n): text.strip()[:450] for n, text in zip(entries[1::2], entries[2::2])}
        for row in rows:
            row["reference"] = refs.get(row["ref"], "")
    return rows
