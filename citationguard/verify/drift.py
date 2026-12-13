"""Lightweight, auditable citation-drift signals.

This module never changes the NLI verdict. It surfaces measurable differences
between a review claim and its retrieved evidence for the user and evaluation.
"""
import re

NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
HEDGE_LEVELS = [
    ("may", 1), ("might", 1), ("can", 1), ("could", 1),
    ("often", 2), ("typically", 2), ("generally", 2),
    ("does", 3), ("improves", 3), ("shows", 3),
    ("always", 4), ("never", 4), ("proves", 4),
]
SCOPE_WORDS = {"all", "every", "always", "never", "general", "overall", "any"}


def _numbers(text: str) -> list[str]:
    return NUMBER_RE.findall(text)


def _hedges(text: str) -> list[tuple[str, int]]:
    lowered = text.lower()
    return [(word, level) for word, level in HEDGE_LEVELS
            if re.search(rf"\b{re.escape(word)}\b", lowered)]


def analyze_drift(claim: str, evidence: str) -> dict:
    """Return explainable drift *signals*, not a replacement verdict."""
    flags: list[str] = []
    claim_numbers, evidence_numbers = _numbers(claim), _numbers(evidence)
    if claim_numbers and not evidence_numbers:
        flags.append("claim_contains_number_not_seen_in_evidence")
    elif claim_numbers and any(number not in evidence_numbers for number in claim_numbers):
        flags.append("number_mismatch")

    claim_hedges, evidence_hedges = _hedges(claim), _hedges(evidence)
    claim_level = max((level for _, level in claim_hedges), default=0)
    evidence_level = min((level for _, level in evidence_hedges), default=claim_level)
    if claim_level > evidence_level and claim_level >= 3:
        flags.append("possible_hedge_strengthening")

    claim_scope = sorted(SCOPE_WORDS.intersection(claim.lower().split()))
    evidence_scope = sorted(SCOPE_WORDS.intersection(evidence.lower().split()))
    if claim_scope and not evidence_scope:
        flags.append("possible_scope_expansion")

    return {
        "flags": flags,
        "risk_score": round(min(1.0, 0.25 * len(flags)), 2),
        "claim_numbers": claim_numbers,
        "evidence_numbers": evidence_numbers,
        "claim_hedges": [word for word, _ in claim_hedges],
        "evidence_hedges": [word for word, _ in evidence_hedges],
        "claim_scope_words": claim_scope,
        "evidence_scope_words": evidence_scope,
    }
