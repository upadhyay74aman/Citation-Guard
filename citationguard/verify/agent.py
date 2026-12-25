"""agent.py — the Week-3 agentic retry loop (Arm C).

Division of labour (ROADMAP invariant preserved):
  - The LLM (Qwen2.5-1.5B-Instruct) ROUTES only: it reads the claim, the
    weak evidence, and decides how to rewrite the search query. It never
    sees the verdict logic and never produces a label.
  - The NLI judge still owns the label. All the agent can do is change
    WHAT evidence gets judged.

Loop:
  1. initial retrieval + judge (same as Arm A)
  2. while verdict < supported and steps < MAX_STEPS:
       a. router reads (claim, best evidence so far, verdict band)
          and emits a rewritten search query
       b. re-retrieve with the rewritten query, judge new chunks
       c. keep the best evidence across all passes; stop early if supported
  3. final verdict from the best evidence found.

Traces are recorded per claim (queries tried, scores per pass) so the
write-up can show WHAT the agent did differently.
"""
import re

import torch

from citationguard.config import ROUTER_MODEL, MAX_AGENT_STEPS
from citationguard.verify.judge import Judge
from citationguard.verify.decompose import decompose
from citationguard.verify.drift import analyze_drift
from transformers import AutoModelForCausalLM, AutoTokenizer

ROUTER_PROMPT = """You are helping a fact-checker search an academic paper.

The CLAIM below needs to be checked against one specific paper. The search
so far found only WEAK EVIDENCE. Your job: write ONE new search query
(10-25 words, plain keywords a search engine would match) that will find
the passage in the paper that this claim is really about.

Think about what is missing: the right technical terms, the right section
(method, results, appendix), the exact numbers or model names. Do not
repeat the weak evidence's wording.

CLAIM: {claim}

WEAK EVIDENCE (from the paper, not good enough):
{evidence}

Reply with ONLY the search query, nothing else."""

QUERY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ,.'\-()%/+]*$")


class Router:
    """Qwen2.5-1.5B-Instruct — query rewriter. Routing only, no labels."""

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(ROUTER_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(
            ROUTER_MODEL,
            # T4-compatible precision. CPU fallback uses float32.
            dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device).eval()

    @torch.inference_mode()
    def rewrite_query(self, claim: str, weak_evidence: str) -> str:
        prompt = ROUTER_PROMPT.format(
            claim=claim, evidence=weak_evidence[:600])
        msgs = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(text, return_tensors="pt",
                             truncation=True, max_length=2048).to(self.device)
        out = self.model.generate(
            **enc, max_new_tokens=48, do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id)
        gen = self.tokenizer.decode(
            out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        # take the first line that looks like a query, quote-stripped
        for line in gen.splitlines():
            q = line.strip().strip('"').strip("'")
            if 3 <= len(q.split()) <= 30 and QUERY_RE.match(q):
                return q
        return claim  # router failed: degrade to the original claim


def _agent_verify_atomic(store, judge: Judge, router: Router,
                         claim: dict, text: str) -> dict:
    """Verify one atomic claim with the agentic retry loop."""
    hits = store.search(text, claim["paper"])
    best = judge.best_evidence(text, hits)
    seen = {c["text"] for c in hits}
    trace = [{"step": 0, "query": text[:80],
              "score": best["score"], "verdict": best["verdict"]}]

    steps = 0
    # Retry only while uncertain. Never search past a clean unsupported result.
    while best["verdict"] == "partially" and steps < MAX_AGENT_STEPS:
        steps += 1
        query = router.rewrite_query(text, best["evidence_text"])
        new_hits = [c for c in store.search(query, claim["paper"], k=20)
                    if c["text"] not in seen]
        if not new_hits:
            trace.append({"step": steps, "query": query,
                          "score": best["score"], "verdict": best["verdict"],
                          "note": "no new chunks"})
            break
        seen.update(c["text"] for c in new_hits)
        candidate = judge.best_evidence(text, new_hits)
        counter = max((x["counterpassage"] for x in (best, candidate)
                       if x.get("counterpassage")),
                      key=lambda c: c["contradiction"], default=None)
        if candidate["score"] > best["score"]:
            best = candidate
        if counter:
            best["counterpassage"] = counter
        trace.append({"step": steps, "query": query,
                      "score": best["score"], "verdict": best["verdict"]})

    return {**best, "agent_steps": steps, "trace": trace,
            "drift_signals": analyze_drift(text, best["evidence_text"])}


def agent_verify(store, judge: Judge, router: Router, claim: dict) -> dict:
    """Arm C with the same decomposition and weakest-link merge as Arms A/B."""
    result = {
        "claim_id": claim["claim_id"], "paper": claim["paper"],
        "gold": claim["gold"], "corruption": claim["corruption"],
        "claim": claim["text"],
    }
    subclaims = decompose(claim["text"])
    atomic = [_agent_verify_atomic(store, judge, router, claim,
                                   part["subclaim"])
              for part in subclaims]

    if len(atomic) == 1:
        result.update(atomic[0])
        return result

    weakest = min(range(len(atomic)), key=lambda i: atomic[i]["score"])
    primary = atomic[weakest]
    result.update({key: primary[key] for key in (
        "score", "contradiction", "verdict", "evidence_page",
        "evidence_section", "evidence_text")})
    result["drift_signals"] = primary["drift_signals"]
    result["agent_steps"] = sum(item["agent_steps"] for item in atomic)
    result["trace"] = [
        {"subclaim": subclaims[i]["subclaim"], **step}
        for i, item in enumerate(atomic)
        for step in item["trace"]
    ]
    result["subclaims"] = [
        {"subclaim": subclaims[i]["subclaim"],
         "fragment": subclaims[i]["fragment"],
         "verdict": item["verdict"], "score": item["score"],
         "evidence_page": item["evidence_page"],
         "evidence_section": item["evidence_section"],
         "agent_steps": item["agent_steps"],
         "evidence_text": item["evidence_text"],
         "contradiction": item.get("contradiction"),
         "counterpassage": item.get("counterpassage"),
         "drift_signals": item["drift_signals"]}
        for i, item in enumerate(atomic)
    ]
    return result
