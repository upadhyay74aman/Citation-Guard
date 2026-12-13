"""Qwen-based structured claim extraction for the user-facing workflow."""
import json
import re

import torch

from citationguard.config import ROUTER_MODEL
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT = """Extract factual, checkable claims from this literature-review paragraph.
Return ONLY a JSON array. Each item must contain exactly:
  {{\"claim\": string, \"type\": \"factual|comparative|numeric|method\", \"hedges\": [string]}}
Rules:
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
                "hedges": item.get("hedges", []),
            })
    return clean


class ClaimExtractor:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(ROUTER_MODEL)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            ROUTER_MODEL, dtype=dtype).to(self.device).eval()

    @torch.inference_mode()
    def extract(self, paragraph: str) -> list[dict]:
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
