"""Qwen-based structured claim extraction for the user-facing workflow."""
import json
import re

import torch

from citationguard.config import ROUTER_MODEL
from citationguard.verify.audit import quantities
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT = """Extract factual, checkable claims from this literature-review paragraph.
Return ONLY a JSON array. Each item must contain exactly:
  {{\"claim\": string, \"type\": \"factual|comparative|numeric|method\", \"hedges\": [string]}}
Rules:
- Read every sentence in order. Include every factual statement, including training settings and numerical results.
- Copy simple factual sentences verbatim. Preserve all numbers, units and model names.
- Split compound sentences into atomic claims.
- Preserve words such as may, can, often, generally, and consistently.
- Do not invent facts or citations.
- Ignore opinions, questions, and purely descriptive filler.
- Return [] if there are no checkable claims.

PARAGRAPH:
{paragraph}
"""


def parse_claims(generated: str) -> list[dict]:
    """Validate and normalize the extractor's JSON without trusting its text."""
    match = re.search(r"\[.*\]", generated, flags=re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    clean = []
    for item in items[:10]:
        if not isinstance(item, dict) or not isinstance(item.get("claim"), str):
            continue
        claim = re.sub(r"\s+", " ", item["claim"]).strip()
        if claim:
            clean.append({
                "claim": claim,
                "type": item.get("type", "factual"),
                "hedges": [h for h in item["hedges"] if isinstance(h, str)]
                          if isinstance(item.get("hedges"), list) else [],
            })
    return clean


class ClaimExtractor:
    def __init__(self, device: str | None = None, *, shared_router=None):
        if shared_router is not None:
            self.device = shared_router.device
            self.tokenizer = shared_router.tokenizer
            self.model = shared_router.model
            return
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(ROUTER_MODEL)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            ROUTER_MODEL, dtype=dtype).to(self.device).eval()

    def extract(self, paragraph: str) -> list[dict]:
        """Recheck up to two sentences whose numbers the first pass omitted."""
        claims = self._generate(paragraph)
        sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
        if len(sentences) < 2:
            return claims

        def values(text):
            return {key[:2] for _, key in quantities(text)}

        covered = values(" ".join(item["claim"] for item in claims))
        attempts = 0
        for sentence in sentences:
            if len(claims) >= 10 or attempts >= 2:
                break
            missing = values(sentence) - covered
            if not missing or sentence.endswith("?"):
                continue
            attempts += 1
            for item in self._generate(sentence):
                found = values(item["claim"])
                if found & (missing - covered) and len(claims) < 10:
                    claims.append(item)
                    covered.update(found)
        return claims

    @torch.inference_mode()
    def _generate(self, paragraph: str) -> list[dict]:
        prompt = PROMPT.format(paragraph=paragraph[:6000])
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
        encoded = self.tokenizer(text, return_tensors="pt",
                                 truncation=True, max_length=4096).to(self.device)
        output = self.model.generate(
            **encoded, max_new_tokens=512, do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id)
        generated = self.tokenizer.decode(
            output[0][encoded["input_ids"].shape[1]:],
            skip_special_tokens=True).strip()
        return parse_claims(generated)
