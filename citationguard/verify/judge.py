"""judge.py — the NLI judge. It owns the label.

DeBERTa-v3 trained on MNLI + FEVER + ANLI. The premise is the evidence
chunk, the hypothesis is the claim. No LLM decides verdicts; the output
is the entailment probability of the cited paper's own text.

Verdict rule: score short evidence windows, select the strongest entailment,
and pair its contradiction probability with that same evidence. This avoids
letting an unrelated passage elsewhere in the paper override the selected
evidence. The contradiction gate remains intentionally conservative.
"""
import torch
import re

from citationguard.config import (
    NLI_MODEL, TH_SUPPORTED, TH_PARTIAL, TH_CONTRADICT,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def verdict_from_score(score: float, contra: float = 0.0) -> str:
    """Entailment `score` (E) gated by the strongest contradiction `contra` (C)."""
    if contra >= TH_CONTRADICT:
        # something in the paper actively contradicts the claim: a spurious
        # entailment elsewhere can at best make it "partially", never "supported"
        return "partially" if score >= TH_SUPPORTED else "unsupported"
    if score >= TH_SUPPORTED:
        return "supported"
    if score >= TH_PARTIAL:
        return "partially"
    return "unsupported"


class Judge:
    def __init__(self, device: str | None = None, *, review=False):
        self.review = review
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            NLI_MODEL).to(self.device).eval()
        label_names = [v.lower() for v in self.model.config.id2label.values()]
        self.entail_idx = label_names.index("entailment")
        self.contra_idx = label_names.index("contradiction")

    @torch.inference_mode()
    def score(self, claim: str, evidence: str) -> float:
        """P(entailment) that `evidence` (premise) supports `claim` (hypothesis)."""
        return self.score_pair(claim, evidence)[0]

    @torch.inference_mode()
    def score_pair(self, claim: str, evidence: str) -> tuple[float, float]:
        """(P(entailment), P(contradiction)) for one evidence chunk."""
        enc = self.tokenizer(
            evidence, claim,
            truncation=True, max_length=512,
            return_tensors="pt",
        ).to(self.device)
        probs = self.model(**enc).logits.softmax(dim=-1)[0]
        return float(probs[self.entail_idx]), float(probs[self.contra_idx])

    @torch.inference_mode()
    def _score_windows(self, claim, windows):
        if not self.review or self.device != "cuda":
            for window in windows:
                yield self.score_pair(claim, window["text"])
            return
        # Bound padding overhead on long passages. Preserve input order for ties.
        for i in range(0, len(windows), 8):
            texts = [w["text"] for w in windows[i:i + 8]]
            enc = self.tokenizer(texts, [claim] * len(texts), padding=True,
                                 truncation=True, max_length=512, return_tensors="pt").to(self.device)
            probs = self.model(**enc).logits.softmax(dim=-1)
            yield from probs[:, [self.entail_idx, self.contra_idx]].tolist()

    def best_evidence(self, claim: str, chunks: list[dict]) -> dict:
        """Judge each retrieved chunk; the paper's verdict is its best evidence.

        E and C come from the same selected evidence sentence/window. A
        contradiction from an unrelated passage must not override the evidence
        that actually won.
        """
        scored = []
        for c in chunks:
            # A 300-token chunk can contain several unrelated examples or
            # tables. Score short adjacent sentence windows so an accidental
            # topical match cannot win merely because it contains more text.
            sentences = [s.strip() for s in re.split(
                r"(?<=[.!?])\s+", c["text"]) if s.strip()]
            candidates = sentences or [c["text"]]
            candidates += [" ".join(sentences[i:i + 2])
                           for i in range(max(0, len(sentences) - 1))]
            for evidence in candidates:
                scored.append({**c, "text": evidence})
        for window, (e, x) in zip(scored, self._score_windows(claim, scored), strict=True):
            window.update(entailment=e, contradiction=x)
        best = max(scored, key=lambda c: c["entailment"])
        # Keep entailment and contradiction paired. Max-pooling contradiction
        # independently can downgrade a supported claim because an unrelated
        # example elsewhere in the paper contradicts the claim.
        contra = best["contradiction"] if scored else 0.0
        result = {
            "score": round(best["entailment"], 4),
            "contradiction": round(contra, 4),
            "verdict": verdict_from_score(best["entailment"], contra),
            "paper": best.get("paper"),
            "evidence_page": best["page"],
            "evidence_section": best["section"],
            "evidence_text": best["text"],
        }
        if self.review:
            from citationguard.verify.audit import counterpassage
            result["counterpassage"] = counterpassage(claim, scored)
        return result
