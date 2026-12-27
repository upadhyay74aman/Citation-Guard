"""Research-only SciFact experiment. No runtime hooks into the dashboard."""
import hashlib
import json
from dataclasses import dataclass

from citationguard.config import DATA_DIR, ROUTER_MODEL

ROOT = DATA_DIR / "external" / "scifact"
FILES = ("claims_train.jsonl", "claims_dev.jsonl", "corpus.jsonl")
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
PROMPT = """Decide whether the abstract supports the claim. Use only the supplied abstract.
Answer Yes if the abstract supports the full claim. Answer No if it contradicts the claim or does not establish it.
Abstract:
{abstract}

Claim:
{claim}

Answer with just Yes or No."""


@dataclass(frozen=True)
class Pair:
    claim_id: int
    doc_id: int
    claim: str
    sentences: tuple[str, ...]

    @property
    def key(self):
        return f"{self.claim_id}/{self.doc_id}"


def select_pairs(train, dev, docs):
    """Separate annotations from model inputs. Drop whole claims on paper overlap."""
    excluded = {int(d) for c in dev for d in c["cited_doc_ids"]}
    known = {" ".join(c["claim"].lower().split()) for c in dev}
    pairs, annotations = [], {}
    for c in train:
        cited = set(map(int, c["cited_doc_ids"]))
        if cited & excluded or " ".join(c["claim"].lower().split()) in known:
            continue
        for d, evidence in c["evidence"].items():
            if not evidence:
                continue
            if int(d) not in cited:
                raise ValueError("Annotation outside cited papers")
            sentences = tuple(docs[int(d)])
            pair = Pair(c["id"], int(d), c["claim"], sentences)
            labels = {e["label"] for e in evidence}
            groups = [set(e["sentences"]) for e in evidence]
            if (pair.key in annotations or labels not in ({"SUPPORT"}, {"CONTRADICT"})
                    or any(not g or not g <= set(range(len(sentences))) for g in groups)):
                raise ValueError(f"Invalid annotation for {pair.key}")
            annotations[pair.key] = (labels.pop(), groups)
            pairs.append(pair)
    if not pairs:
        raise ValueError("No eligible pairs")
    return pairs, annotations


def dataset():
    hashes, records = {}, []
    for name in FILES:
        path = ROOT / "data" / name
        if not path.exists():
            raise FileNotFoundError(f"Missing {name}. See SCIFACT_EVALUATION.md for setup.")
        raw = path.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        records.append([json.loads(line) for line in raw.splitlines() if line.strip()])
    train, dev, corpus = records
    pairs, gold = select_pairs(train, dev, {d["doc_id"]: d["abstract"] for d in corpus})
    return pairs, gold, hashes


def qwen_only(pairs, device):
    """Closed binary decoding. No retrieval, demonstrations, labels or NLI scores."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(ROUTER_MODEL, padding_side="left")
    ids = [tok.encode(s, add_special_tokens=False) for s in ("Yes", "No")]
    if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
        raise ValueError("Expected distinct single-token answers")
    model = AutoModelForCausalLM.from_pretrained(
        ROUTER_MODEL, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()
    prompts = {}
    for pair in pairs:
        content = PROMPT.format(claim=pair.claim, abstract=" ".join(pair.sentences))
        prompts[pair.key] = tok.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    ordered = sorted(prompts, key=lambda k: len(prompts[k]))
    results = {}
    with torch.inference_mode():
        for i in range(0, len(ordered), 4):
            keys = ordered[i:i+4]
            batch = tok([prompts[k] for k in keys], add_special_tokens=False,
                        padding=True, return_tensors="pt").to(device)
            if batch.input_ids.shape[1] > model.config.max_position_embeddings:
                raise ValueError("Abstract too long for Qwen")
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1]
            scores = logits[:, [ids[0][0], ids[1][0]]].float()
            if not torch.isfinite(scores).all():
                raise ValueError("Invalid Qwen logits")
            for key, (yes, no) in zip(keys, scores.tolist(), strict=True):
                results[key] = {"supported": yes > no, "yes_minus_no": yes - no}
            if i % 40 == 0:
                print(f"Qwen {len(results)}/{len(pairs)}", flush=True)
    return results


def hybrid(pairs, device):
    """Rank within each abstract using the sentence study's BM25 pool and RRF."""
    import numpy as np
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from citationguard.config import EMBED_MODEL, QUERY_PREFIX
    from citationguard.verify.retrieve import fuse_ranks, tokenize

    pool, offsets = [], {}
    for pair in pairs:
        if pair.doc_id not in offsets:
            offsets[pair.doc_id] = slice(len(pool), len(pool) + len(pair.sentences))
            pool.extend(pair.sentences)
    model = SentenceTransformer(EMBED_MODEL, device=device)
    embeddings = model.encode(pool, normalize_embeddings=True, show_progress_bar=False)
    queries = model.encode([QUERY_PREFIX + p.claim for p in pairs],
                           normalize_embeddings=True, show_progress_bar=False)
    bm25 = BM25Okapi([tokenize(s) for s in pool])
    ranks = {}
    for pair, query in zip(pairs, queries, strict=True):
        subset = offsets[pair.doc_id]
        dense = np.argsort(-(embeddings[subset] @ query), kind="stable")
        lex = np.argsort(-bm25.get_scores(tokenize(pair.claim))[subset], kind="stable")
        ranks[pair.key] = [int(i) for i, _ in fuse_ranks(dense, lex)]
    return ranks


def reorder(order, scores):
    """Only the scored prefix can move. Keep original order for tied scores."""
    prefix = sorted(zip(order[:len(scores)], scores, strict=True), key=lambda t: -t[1])
    return [idx for idx, _ in prefix] + order[len(scores):]


def rerank(pairs, ranks, device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from citationguard.config import TOP_K

    tok = AutoTokenizer.from_pretrained(RERANKER, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        RERANKER, revision=REVISION).to(device).eval()
    candidates = [(p, i) for p in pairs for i in ranks[p.key][:TOP_K]]
    scores = {p.key: [] for p in pairs}
    with torch.inference_mode():
        for i in range(0, len(candidates), 32):
            batch = candidates[i:i+32]
            enc = tok([p.claim for p, _ in batch], [p.sentences[j] for p, j in batch],
                      max_length=512, padding=True, truncation=True, return_tensors="pt")
            logits = model(**enc.to(device)).logits
            if logits.shape != (len(batch), 1) or not torch.isfinite(logits).all():
                raise ValueError("Expected a finite relevance score per candidate")
            for (pair, _), value in zip(batch, logits[:, 0].tolist(), strict=True):
                scores[pair.key].append(value)
    return {k: reorder(order, scores[k]) for k, order in ranks.items()}


def verify(pairs, rankings, device):
    """Use the unchanged dashboard Judge for the full abstract and each top three."""
    from citationguard.verify.judge import Judge

    judge = Judge(device=device, review=True)
    output = {}
    for i, p in enumerate(pairs, 1):
        def judge_texts(texts):
            chunks = [dict(paper=str(p.doc_id), section="abstract", page=1, text=s)
                      for s in texts]
            return judge.best_evidence(p.claim, chunks)

        full = judge_texts([" ".join(p.sentences)])
        conflict = full["counterpassage"]
        quote = conflict["evidence"] if conflict else ""
        row = {"full": full["verdict"], "counterpassage": bool(conflict),
               "covered": [j for j, s in enumerate(p.sentences) if s.strip() and s.strip() in quote]}
        cache = {}
        for name, orders in rankings.items():
            indices = tuple(orders[p.key][:3])
            if indices not in cache:
                cache[indices] = judge_texts([p.sentences[j] for j in indices])["verdict"]
            row[name] = cache[indices]
            row[name + "_order"] = orders[p.key]
        output[p.key] = row
        if i % 40 == 0:
            print(f"DeBERTa {i}/{len(pairs)}", flush=True)
    return output
