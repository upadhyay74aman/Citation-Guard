"""Optional binary verification experiments. No imports from the default UI."""
import gc
import json
import random

from citationguard.eval.cohorts import WORK, samples, validate_manifest
from citationguard.eval.fulltext import hypotheses
from citationguard.eval.benchmark import Pair, rerank, qwen_only


def save(name, obj):
    path = WORK / (name + ".json")
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def load(name):
    return json.loads((WORK / (name + ".json")).read_bytes())


def checked(name):
    """Reject stale intermediate rows from a different sample or split."""
    manifest = load("manifest")
    validate_manifest(manifest)
    expected = {(item["split"], p["PMCID"], p["PromptID"], d): claim
                for item in manifest if name == "ranked" or item["split"] != "train"
                for p in [item["prompt"]] for d, claim in hypotheses(p).items()}
    records = load(name)
    for r in records:
        key = r["split"], r["doc"], r["prompt"], r["direction"]
        if expected.pop(key, None) != r["claim"]:
            raise ValueError("Unexpected claim or split. Repeat retrieval and prediction.")
    if expected:
        raise ValueError("Missing predictions or input records")
    return records


def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def rank(records, device):
    pairs = [Pair(i, 0, r["claim"], tuple(h["text"] for h in r["hits"]))
             for i, r in enumerate(records)]
    orders = rerank(pairs, {p.key: list(range(len(p.sentences))) for p in pairs}, device)
    for p, r in zip(pairs, records, strict=True):
        r["rank"] = orders[p.key][0]
        r["passage"] = p.sentences[r["rank"]]


def retrieve(device):
    records = [dict(r, hits=store.search(r["claim"], r["doc"])) for r, store in samples()]
    print("Hybrid retrieval complete", len(records))
    release()
    rank(records, device)
    save("ranked", records)


def labeled(records, split):
    from score_fulltext_review import outcomes
    from citationguard.eval.fulltext import rows, download
    subset = [r for r in records if r["split"] == split]
    keys = {(r["doc"], r["prompt"]) for r in subset}
    labels = outcomes(row for row in rows(download("annotations_merged.csv"))
                      if (row["PMCID"], row["PromptID"]) in keys)
    for r in subset:
        codes = labels[r["doc"], r["prompt"]]
        if len(codes) == 1:
            yield r, int(r["direction"] in codes)


def encode(judge, batch):
    return judge.tokenizer([r["passage"] for r in batch], [r["claim"] for r in batch],
                           padding=True, max_length=512, truncation="only_first",
                           return_tensors="pt").to(judge.device)


def train(device):
    """Fine-tune the last encoder block, pooler and head on outcome agreement."""
    import torch
    from citationguard.verify.judge import Judge
    torch.manual_seed(42)
    rng = random.Random(42)
    data = list(labeled(checked("ranked"), "train"))
    judge = Judge(device=device)
    model = judge.model.float()
    model.deberta.requires_grad_(False)
    model.deberta.encoder.layer[-1].requires_grad_(True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    print("Trainable", sum(p.numel() for p in params), "examples", len(data))
    opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=.01)
    for epoch in range(3):
        rng.shuffle(data)
        loss_sum = 0
        for start in range(0, len(data), 4):
            batch, targets = zip(*data[start:start+4])
            opt.zero_grad(set_to_none=True)
            scores = model(**encode(judge, batch)).logits[:, [judge.contra_idx, judge.entail_idx]]
            loss = torch.nn.functional.cross_entropy(scores, torch.tensor(targets, device=device),
                                                    weight=torch.tensor([1., 2.], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            loss_sum += loss.item() * len(batch)
        print("Epoch", epoch + 1, "weighted batch loss", loss_sum / len(data))
    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
               WORK / "adapter.pt")


def infer(records, device):
    import torch
    from citationguard.verify.judge import Judge, verdict_from_score
    judge = Judge(device=device)
    with torch.inference_mode():
        for arm in ("hybrid", "reranked", "tuned"):
            if arm == "tuned":
                judge.model.float()
                state = torch.load(WORK / "adapter.pt", map_location="cpu", weights_only=True)
                if judge.model.load_state_dict(state, strict=False).unexpected_keys:
                    raise ValueError("Incompatible checkpoint")
            for start in range(0, len(records), 8):
                batch = records[start:start+8]
                texts = ([dict(r, passage=r["hits"][0]["text"]) for r in batch]
                         if arm == "hybrid" else batch)
                logits = judge.model(**encode(judge, texts)).logits
                for r, values in zip(batch, logits.tolist(), strict=True):
                    if arm == "tuned":
                        r["margin"] = values[judge.entail_idx] - values[judge.contra_idx]
                        r[arm] = int(r["margin"] > 0)
                    else:
                        probs = torch.tensor(values).softmax(-1)
                        e, c = float(probs[judge.entail_idx]), float(probs[judge.contra_idx])
                        r[arm] = int(verdict_from_score(e, c) == "supported")
                        if arm == "reranked":
                            r.update(entail=e, contra=c)
    del judge
    release()
    pairs = [Pair(i, 0, r["claim"], (r["passage"],)) for i, r in enumerate(records)]
    answers = qwen_only(pairs, device)
    for p, r in zip(pairs, records, strict=True):
        r["qwen_margin"] = answers[p.key]["yes_minus_no"]
        r["qwen"] = int(answers[p.key]["supported"])


def predict(device):
    records = [r for r in checked("ranked") if r["split"] != "train"]
    infer(records, device)
    save("inference", records)


if __name__ == "__main__":
    import argparse
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["retrieve", "train", "predict"])
    stage = parser.parse_args().stage
    action = {"retrieve": retrieve, "train": train, "predict": predict}[stage]
    action("cuda" if torch.cuda.is_available() else "cpu")
