"""decompose.py — conservative rule-based compound-claim splitting.

Why this exists
---------------
A compound claim ("RAG's retriever is based on DPR and its generator is
BART-large") states two facts that usually live in *different* passages
of the cited paper. No single retrieved chunk entails the whole
conjunction, so the NLI judge scores the claim low even though both
halves are individually supported (pilot error c014: 0.25 UNSUPPORTED).

decompose() splits such claims into standalone subclaims so the pipeline
can verify each fact against its own best evidence and merge the
verdicts weakest-link.

Design rule: CONSERVATIVE ABOVE ALL
-----------------------------------
A wrong split can turn a supported claim into two unanswerable fragments
("BM25 uses term frequency" + "document length normalization"), which is
strictly worse than leaving the compound claim whole. Every rule below
fails CLOSED: if any guard fails, the claim comes back unsplit as a
single-element list.

What gets split
---------------
1. Coordinating patterns between independent clauses: "A ; B",
   "A, while B", "A, whereas B", "A as well as B", "A and B".
   Plain " and " only — NOT the serial ", and ", which in claims almost
   always coordinates noun phrases inside a list or an appositive.
   Every side must look like an independent predication: >= 3 words,
   first word is subject-ish (not a relative pronoun, coordinator, or a
   verb — "builds on X" is a VP continuation with an elided subject),
   and the side contains a finite verb (copulas/auxiliaries count; bare
   past participles like "trained" do not, so "a model trained on NQ"
   reads as an NP, not a clause).
2. "both X and Y" with parallel modifiers sharing a head noun
   ("uses both sparse and dense retrieval methods"): the right item is
   taken as the same number of words as the left item, and both are
   glued onto the shared prefix/suffix.
3. "Both X and Y <predicate>" in subject position, when the shared
   predicate starts with a plural verb we can safely singularize
   (are/is, were/was, have/has, do/does) and neither conjunct is plural.
4. A trailing list "prefix A, B, and C" whose items are simple NPs
   sharing the claim's subject+verb ("RAG is evaluated on Natural
   Questions, TriviaQA, and WebQuestions"). The prefix must end in a
   preposition or verb ("evaluated on") — that is what marks the first
   item's boundary — and nothing may be discarded between the prefix
   and the items (appositives like "SciDocs, a suite of tasks
   including ..." make the rule bail out).

What deliberately does NOT split (exercised in the __main__ block)
------------------------------------------------------------------
- "BM25 uses term frequency and document length normalization": the
  right side is an object NP sharing the verb "uses"; its head noun
  ("normalization") is not restated on the left, so the split would
  produce the unanswerable fragment "document length normalization".
  Leave whole.
- VP coordination with an elided subject: "SPECTER takes X as input and
  builds on SciBERT" — the right side starts with a verb, so it is not
  an independent clause and we cannot reliably reconstruct its subject.
  Leave whole.
- Serial ", and " (Oxford comma) outside the list rule: c012's
  "RAG-Sequence, which ..., and RAG-Token, which ..." stays whole
  because the coordinated "items" contain relative clauses (verbs).
- Appositive lists ("on SciDocs, a suite of tasks including A, B, and
  C"): items containing "including/such as/namely/like" are rejected,
  and the unpeeled appositive segment between prefix and items makes
  the whole rule bail out. The claim stays whole.
- Plural main verbs we cannot safely singularize ("Both X and Y
  use ..."), and plural conjuncts ("Both the encoders and the decoders
  are ..." -> "*the encoders is") — grammar would break, so no split.
"""
from __future__ import annotations

import re

__all__ = ["decompose"]

MAX_SUBCLAIMS = 4   # never emit more subclaims than this
MIN_WORDS = 3       # an independent clause / prefix needs at least this
MAX_ITEM_WORDS = 6  # list/both items longer than this are not simple NPs

_WORD = re.compile(r"[a-z]+(?:-[a-z]+)*")

# Copulas and auxiliaries — always finite when they head a predicate.
COPULAS = {
    "is", "are", "was", "were", "be", "been", "being", "am",
    "has", "have", "had",
    "can", "could", "may", "might", "will", "would", "shall", "should",
    "must", "do", "does", "did",
}

# Common academic/reporting verbs, present-tense and irregular-past forms.
# Bare "-ed" forms are treated as participial (non-finite) unless a copula
# precedes them, so "a model trained on NQ" is an NP, not a clause.
CONTENT_VERBS = {
    "achieve", "achieves", "adapt", "adapts", "add", "adds", "allow",
    "allows", "answer", "answers", "apply", "applies", "argue", "argues",
    "assign", "assigns", "attend", "attends", "augment", "augments",
    "beat", "beats", "become", "becomes", "build", "builds", "cite",
    "cites", "combine", "combines", "compare", "compares", "compute",
    "computes", "conclude", "concludes", "condition", "conditions",
    "consist", "consists", "contain", "contains", "contrast", "contrasts",
    "contribute", "contributes", "control", "controls", "convert",
    "converts", "cover", "covers", "create", "creates", "decode",
    "decodes", "define", "defines", "demonstrate", "demonstrates",
    "detect", "detects", "differ", "differs", "discuss", "discusses",
    "distinguish", "distinguishes", "embed", "embeds", "employ",
    "employs", "enable", "enables", "encode", "encodes", "evaluate",
    "evaluates", "exceed", "exceeds", "extend", "extends", "fine-tune",
    "fine-tunes", "focus", "focuses", "formulate", "formulates",
    "generate", "generates", "handle", "handles", "improve", "improves",
    "include", "includes", "incorporate", "incorporates", "increase",
    "increases", "introduce", "introduces", "involve", "involves",
    "keep", "keeps", "learn", "learns", "leverage", "leverages",
    "maintain", "maintains", "make", "makes", "mark", "marks", "match",
    "matches", "maximize", "maximizes", "measure", "measures", "minimize",
    "minimizes", "mitigate", "mitigates", "observe",
    "observes", "obtain", "obtains", "operate", "operates", "outperform",
    "outperforms", "perform", "performs", "pretrain", "pretrains",
    "prevent", "prevents", "preserve", "preserves", "process",
    "processes", "produce", "produces", "present", "presents", "prove",
    "proves", "propose", "proposes", "provide", "provides", "publish",
    "publishes", "rank", "ranks", "rate", "rates", "reach", "reaches",
    "read", "reads", "recommend", "recommends", "reduce", "reduces",
    "rely", "relies", "replace", "replaces", "report", "reports",
    "represent", "represents", "require", "requires", "restrict",
    "restricts", "result", "results", "retrieve", "retrieves", "reveal",
    "reveals", "run", "runs", "saturate", "saturates", "scale", "scales",
    "score", "scores", "search", "searches", "select", "selects", "serve",
    "serves", "share", "shares", "show", "shows", "situate", "situates",
    "split", "splits", "store", "stores", "study", "studies", "strengthen",
    "strengthens", "summarize", "summarizes", "supersede", "supersedes",
    "support", "supports", "take", "takes", "target", "targets", "train",
    "trains", "transfer", "transfers", "transform", "transforms",
    "translate", "translates", "treat", "treats", "tune", "tunes",
    "update", "updates", "use", "uses", "using", "validate", "validates",
    "verify", "verifies", "weight", "weights", "yield", "yields",
}
VERBS = COPULAS | CONTENT_VERBS

DETS = {"a", "an", "the", "this", "that", "these", "those", "its",
        "their", "his", "her", "our", "one", "each", "every", "no",
        "some", "any", "both"}

# A side starting with one of these is a dependent/continuation fragment.
DEPENDENT_STARTERS = {
    "which", "who", "whose", "whom", "where", "when", "that", "and",
    "or", "but", "nor", "while", "whereas", "although", "though",
    "because", "so", "such", "also", "then", "thus", "therefore",
    "however", "moreover", "as", "including", "given", "compared",
}

# Words that mark list members of an appositive, not objects of the verb.
DISALLOWED_IN_ITEMS = {"including", "such", "namely", "like", "i.e",
                       "e.g", "vs", "versus"}

# A list prefix must end in one of these (plus any verb) — it is what
# marks the boundary between the shared predicate and the first item.
PREPS = {"on", "in", "of", "at", "by", "with", "without", "from", "to",
         "for", "into", "onto", "over", "under", "between", "against",
         "across", "per", "via", "upon", "within", "among", "amid",
         "toward", "towards", "through", "throughout", "using"}

# Clause-level separators, strongest first. Note the last one: plain
# " and " only — a comma directly before "and" (the serial/Oxford comma)
# is left to the trailing-list rule, which demands NP-only items.
CLAUSE_SEPS = [
    re.compile(r"\s*;\s*"),               # A ; B
    re.compile(r",\s+while\s+"),          # A, while B
    re.compile(r",\s+whereas\s+"),        # A, whereas B
    re.compile(r"\s+as\s+well\s+as\s+"),  # A as well as B
    re.compile(r"(?<!,)\s+and\s+"),       # A and B  (NOT ", and")
]

_BOTH_RE = re.compile(
    r"^(?P<pre>.*?)\bboth\b\s+(?P<x>[^,;]+?)\s+and\s+(?P<rest>.+)$",
    re.IGNORECASE,
)
_LIST_AND = re.compile(r",\s+and\s+")


def _tok_words(text: str) -> list[str]:
    """One word per whitespace token, punctuation stripped ('RAG's'->'rag')."""
    out = []
    for tok in text.split():
        m = _WORD.search(tok.lower())
        out.append(m.group(0) if m else "")
    return out


def _finite_verb_positions(text: str, allow_final: bool = False) -> list[int]:
    """Indices of tokens that look like FINITE verbs.

    - copulas/auxiliaries count (unless in determiner position);
    - content verbs in determiner position ("a trained model") do not
      count — that is an attributive participle;
    - bare "-ed" content verbs do not count — past participles
      ("a model trained on NQ", "negatives retrieved by BM25"). Their
      clauses carry a copula anyway ("is based on", "was proposed");
    - by default a verb in FINAL position does not count either: a
      clause's last word is usually its object, so "Sparck Jones
      probabilistic model" / "RAG-Token generation models" are NPs
      whose noun/verb homograph ("model(s)") must not read as a
      predicate. Shared *prefixes* ("... the paper compares |") may
      legitimately end in their verb, so they pass allow_final=True.
    """
    ws = _tok_words(text)
    hits = []
    for i, w in enumerate(ws):
        prev = ws[i - 1] if i else None
        if not allow_final and i == len(ws) - 1:
            continue
        if w in COPULAS:
            if prev in DETS:
                continue
            hits.append(i)
        elif w in CONTENT_VERBS:
            nxt = ws[i + 1] if i + 1 < len(ws) else None
            if prev in DETS and nxt is not None and nxt not in VERBS:
                continue  # "a trained model" — attributive participle
            if w.endswith("ed"):
                continue  # bare past participle
            hits.append(i)
    return hits


def _has_finite_verb(text: str, allow_final: bool = False) -> bool:
    return bool(_finite_verb_positions(text, allow_final))


def _is_independent(side: str) -> bool:
    """Does this side look like a standalone predication?"""
    toks = side.split()
    if len(toks) < MIN_WORDS:
        return False
    w = _tok_words(side)
    if not w or not w[0]:
        return False
    # Must start with a subject-ish word: not a relative pronoun,
    # coordinator, or a verb ("builds on X" = VP with elided subject),
    # and not a lone parameter/symbol ("b, should be set ...").
    if w[0] in DEPENDENT_STARTERS or w[0] in VERBS:
        return False
    if len(w[0]) == 1 and w[0] not in ("a", "i"):
        return False
    # A side that mentions appositive members ("..., including k1")
    # coordinates inside a noun list, not between clauses.
    if any(t in DISALLOWED_IN_ITEMS for t in w):
        return False
    return _has_finite_verb(side)


def _np_like(s: str) -> bool:
    """Is this a simple noun phrase usable as a list item / conjunct?"""
    if ";" in s or ":" in s or " and " in s or " or " in s:
        return False
    toks = s.split()
    if not toks or len(toks) > MAX_ITEM_WORDS:
        return False
    if not any(re.search(r"[a-zA-Z]", t) for t in toks):
        return False  # pure numbers/symbols
    w = _tok_words(s)
    if not w[0] or w[0] in DEPENDENT_STARTERS:
        return False
    if any(t in VERBS for t in w):
        return False
    if any(t in DISALLOWED_IN_ITEMS for t in w):
        return False
    return True


def _prefix_tail_ok(pre: str) -> bool:
    """A shared prefix must end in a preposition, verb, or colon.

    This is what marks the boundary before the first coordinated item:
    "evaluated on | Natural Questions" is fine, "evaluated on Natural |
    Questions" is not (it cuts a proper noun in half).
    """
    toks = pre.split()
    if not toks:
        return False
    if toks[-1].endswith(":"):
        return True
    m = _WORD.search(toks[-1].lower())
    last = m.group(0) if m else ""
    return last in PREPS or last in VERBS


def _pluralish(np: str) -> bool:
    """Crude plural test for the 'Both X and Y are ...' agreement fix."""
    w = np.split()[-1].lower()
    return w.endswith("s") and not w.endswith(("ss", "us", "is"))


def _clause_split(body: str) -> list[str]:
    """Split on the first coordinating pattern whose parts are all clauses."""
    for sep in CLAUSE_SEPS:
        parts = [p.strip() for p in sep.split(body) if p.strip()]
        if 1 < len(parts) <= MAX_SUBCLAIMS and all(map(_is_independent, parts)):
            return parts
    return [body]


def _split_both(body: str) -> list[tuple[str, str]] | None:
    """Handle 'both X and Y' (parallel modifiers or shared subject)."""
    if len(re.findall(r"\bboth\b", body, re.IGNORECASE)) != 1:
        return None
    m = _BOTH_RE.match(body)
    if not m:
        return None
    pre, x, rest = (g.strip() for g in m.groups())
    if not _np_like(x):
        return None

    if _has_finite_verb(pre, allow_final=True):
        # "... uses both X and Y <post>": X and Y are parallel modifiers
        # of a shared head; take the same number of words from the right.
        if not _prefix_tail_ok(pre):
            return None
        xw, rw = x.split(), rest.split()
        k = len(xw)
        if len(rw) < k:
            return None
        y, post = " ".join(rw[:k]), " ".join(rw[k:])
        if not _np_like(y):
            return None
        if k == 1 and _tok_words(y)[0] in DETS:
            return None  # "both DPR and a generator" -> y would be "a"
        if post and (" and " in post or " or " in post
                     or any(t in VERBS or t in DISALLOWED_IN_ITEMS
                            for t in _tok_words(post))):
            return None
        s1 = " ".join(t for t in (pre, x, post) if t)
        s2 = " ".join(t for t in (pre, y, post) if t)
        return [(s1, x), (s2, y)]

    # "Both X and Y <predicate>": subject position, shared predicate.
    vpos = _finite_verb_positions(rest)
    if not vpos or vpos[0] == 0:
        return None
    rw = rest.split()
    y = " ".join(rw[:vpos[0]])
    if not _np_like(y):
        return None
    singular = {"are": "is", "were": "was", "have": "has", "do": "does"}
    lead = _tok_words(rw[vpos[0]])[0]
    post_toks = rw[vpos[0]:]
    if lead in singular:
        if _pluralish(x) or _pluralish(y):
            return None  # "Both the encoders and ... are" -> "*is"
        post_toks = [singular[lead]] + post_toks[1:]
    elif lead not in ("is", "was", "has", "does", "can", "could", "may",
                      "might", "will", "would", "shall", "should", "must"):
        return None  # plural verb we cannot safely singularize
    post = " ".join(post_toks)
    lead_in = (pre + " ") if pre else ""

    def cap(s: str) -> str:
        return s[0].upper() + s[1:] if s else s

    return [(cap(lead_in + f"{x} {post}"), x),
            (cap(lead_in + f"{y} {post}"), y)]


def _split_list(body: str) -> list[tuple[str, str]] | None:
    """Handle a trailing 'prefix A, B, and C' list of simple NPs."""
    matches = list(_LIST_AND.finditer(body))
    if not matches:
        return None
    m = matches[-1]
    last = body[m.end():].strip()
    if not _np_like(last):
        return None
    head = body[:m.start()].rstrip()
    segs = [s.strip() for s in re.split(r",\s+", head) if s.strip()]
    items = [last]
    while len(segs) > 1 and _np_like(segs[-1]):
        items.insert(0, segs.pop())
    # Exactly one segment must remain: the prefix with the first item
    # glued on. Anything else (e.g. an appositive "SciDocs, a suite of
    # tasks including ...") means text would be silently discarded
    # between the prefix and the items — bail out.
    if len(segs) != 1 or len(items) < 2:
        return None
    tw = segs[0].split()
    if len(tw) <= MIN_WORDS:
        return None
    first_item = prefix = None
    for k in range(1, min(MAX_ITEM_WORDS, len(tw) - MIN_WORDS) + 1):
        cand = " ".join(tw[-k:])
        pre = " ".join(tw[:-k])
        if not _np_like(cand):
            continue
        if len(pre.split()) < MIN_WORDS or not _has_finite_verb(pre, allow_final=True):
            continue
        if not _prefix_tail_ok(pre):
            continue
        first_item, prefix = cand, pre
        break
    if first_item is None:
        return None
    items.insert(0, first_item)
    if len(items) > MAX_SUBCLAIMS:
        return None
    return [(f"{prefix} {it}", it) for it in items]


def _decompose_body(body: str) -> list[tuple[str, str]]:
    """Split a period-free claim body into (subclaim, fragment) pairs."""
    parts = _clause_split(body)
    if len(parts) > 1:
        out: list[tuple[str, str]] = []
        for p in parts:
            out.extend(_decompose_body(p))  # e.g. "A; B and C"
        if 1 < len(out) <= MAX_SUBCLAIMS:
            return out
        return [(body, body)]
    for splitter in (_split_both, _split_list):
        result = splitter(body)
        if result:
            return result
    return [(body, body)]


def decompose(claim: str) -> list[dict]:
    """Split a compound claim into subclaims; conservative when unsure.

    Returns a list of {"subclaim": str, "fragment": str} dicts — the
    subclaim is a standalone sentence, the fragment is the raw text of
    the coordinated piece it came from. A non-compound claim (or any
    claim the guards cannot certify) comes back as a single element
    whose subclaim is the claim itself.

    >>> decompose("RAG's retriever is based on DPR and its generator is BART-large.")
    [{'subclaim': "RAG's retriever is based on DPR.", 'fragment': "RAG's retriever is based on DPR"}, {'subclaim': 'its generator is BART-large.', 'fragment': 'its generator is BART-large'}]
    >>> decompose("BM25 uses term frequency and document length normalization")
    [{'subclaim': 'BM25 uses term frequency and document length normalization', 'fragment': 'BM25 uses term frequency and document length normalization'}]
    """
    text = re.sub(r"\s+", " ", claim.strip())
    if not text:
        return [{"subclaim": claim, "fragment": claim}]
    had_period = text.endswith(".")
    body = text[:-1].rstrip() if had_period else text
    subs = []
    for subclaim, fragment in _decompose_body(body):
        if had_period and not subclaim.endswith("."):
            subclaim += "."
        subs.append({"subclaim": subclaim, "fragment": fragment})
    return subs


if __name__ == "__main__":
    # (claim, expected number of subclaims)
    cases = [
        # The pilot error that motivated this module: two independent
        # clauses joined by a plain " and " -> must split into 2.
        ("RAG's retriever is based on DPR and its generator is BART-large.", 2),
        # NOT split: the right side is an object NP sharing the verb
        # "uses"; "normalization" is not a restated/shared head noun, so
        # the second fragment would be unanswerable. See module docstring.
        ("BM25 uses term frequency and document length normalization", 1),
        # NOT split: serial ", and" coordinating two appositive NPs with
        # relative clauses ("which uses...", "which can attend...") — the
        # coordinated items contain verbs, so they are not simple NPs.
        ("The paper studies two variants: RAG-Sequence, which uses the "
         "same retrieved documents for the entire generation, and "
         "RAG-Token, which can attend to different documents at each "
         "decoding step.", 1),
        # 3-item list sharing the claim's subject+verb -> 3 subclaims.
        ("The paper evaluates open-domain QA performance on Natural "
         "Questions, TriviaQA, and WebQuestions.", 3),
        # "both X and Y", parallel modifiers of a shared head noun -> 2.
        ("The retriever uses both sparse and dense retrieval methods.", 2),
        # "Both X and Y <predicate>", subject position -> 2 (are -> is).
        ("Both the retriever and the generator are trained jointly.", 2),
        # Semicolon between independent clauses -> 2.
        ("The retriever is DPR-based; the generator is BART-large.", 2),
        # ", whereas" between independent clauses -> 2.
        ("DPR relies on sparse scores, whereas RAG conditions generation "
         "on retrieval.", 2),
        # Adjectival "both ... and ..." -> 2.
        ("The model is both simple and effective.", 2),
        # NOT split: appositive list — items belong to "a suite of tasks",
        # not to the verb; the rule must bail out and keep the claim whole.
        ("SPECTER is evaluated on SciDocs, a suite of tasks including "
         "classification, citation prediction, and co-view "
         "recommendation.", 1),
        # NOT split: VP coordination, right side starts with a verb and
        # has no subject of its own.
        ("SPECTER takes the title and abstract of a paper as input and "
         "builds on the SciBERT language model.", 1),
        # NOT split: nothing compound here at all.
        ("The attention mechanism is effective.", 1),
    ]
    failures = 0
    for claim, expected in cases:
        subs = decompose(claim)
        ok = len(subs) == expected
        failures += 0 if ok else 1
        print(f"[{'OK ' if ok else 'FAIL'}] {len(subs)} subclaim(s): {claim}")
        for s in subs:
            print(f"         - {s['subclaim']}")
    print(f"\n{len(cases) - failures}/{len(cases)} cases passed")
    raise SystemExit(1 if failures else 0)
