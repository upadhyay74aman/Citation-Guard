"""Direct LLM judge baseline for comparison with the DeBERTa judge.

This is deliberately a baseline, not the production verdict path. It receives
the same top retrieved passages as Arm A and must choose a label. Comparing it
with DeBERTa isolates the value of a free-form LLM judge.
"""
import json
import re

import torch
from citationguard.config import ROUTER_MODEL
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT = """You are a cautious scientific fact checker.
Decide whether the CLAIM is supported by the EVIDENCE passages.
Use exactly one label: supported, partially, or unsupported.
Return ONLY JSON in this format:
{{"verdict":"supported|partially|unsupported","evidence_index":0,"reason":"short reason"}}
Do not use outside knowledge. If evidence is weak or only supports part of
the claim, choose partially or unsupported.

CLAIM:
{claim}

EVIDENCE:
{evidence}
"""


class LLMJudge:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(ROUTER_MODEL)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            ROUTER_MODEL, dtype=dtype).to(self.device).eval()

    @torch.inference_mode()
    def judge(self, claim: str, chunks: list[dict]) -> dict:
        evidence = "\n\n".join(
            f"[{i}] p.{c['page']} §{c['section']}: {c['text']}"
            for i, c in enumerate(chunks))
        prompt = PROMPT.format(claim=claim, evidence=evidence[:14000])
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
        encoded = self.tokenizer(text, return_tensors="pt",
                                 truncation=True, max_length=4096).to(self.device)
        output = self.model.generate(
            **encoded, max_new_tokens=160, do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id)
        generated = self.tokenizer.decode(
            output[0][encoded["input_ids"].shape[1]:],
            skip_special_tokens=True).strip()
        match = re.search(r"\{.*\}", generated, flags=re.DOTALL)
        if not match:
            return {"verdict": "unsupported", "evidence_index": 0,
                    "reason": "invalid JSON from LLM"}
        try:
            result = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"verdict": "unsupported", "evidence_index": 0,
                    "reason": "invalid JSON from LLM"}
        if result.get("verdict") not in {"supported", "partially", "unsupported"}:
            result["verdict"] = "unsupported"
        result["evidence_index"] = int(result.get("evidence_index", 0))
        return result
