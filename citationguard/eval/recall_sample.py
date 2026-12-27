"""Fresh full articles for the mutually exclusive outcome experiment."""
import json
from concurrent.futures import ThreadPoolExecutor

from citationguard.config import RESULTS_DIR
from citationguard.eval.ensemble import load, save, rank, infer, release
from citationguard.eval.fulltext import (
    ROOT, choose, digest, download, hypotheses, normalize, prior_titles, rows,
)

SIZE = 75


def excluded():
    old = json.loads((RESULTS_DIR / "fulltext_blind_lock.json").read_bytes())
    return {p[0] for p in old["predictions"]} | {m["prompt"]["PMCID"] for m in load("manifest")}


def prepare():
    ids = {s: set(download(f"splits/{s}_article_ids.txt").read_text(
        encoding="utf-8-sig").split()) for s in ("train", "validation", "test")}
    seen = excluded()
    candidates = choose(rows(download("prompts_merged.csv")), ids["test"],
                        seen | ids["train"] | ids["validation"])
    titles = prior_titles()
    for doc in sorted(seen):
        path = download(f"txt_files/PMC{doc}.txt")
        titles.add(normalize(path.read_text(encoding="utf8").splitlines()[0][6:]))
    sample = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(candidates), 12):
            batch = candidates[start:start+12]
            paths = pool.map(download, [f"txt_files/PMC{p['PMCID']}.txt" for p in batch])
            for p, path in zip(batch, paths):
                if not path:
                    continue
                text = path.read_text(encoding="utf8")
                if not text.startswith("TITLE:") or len(text.split()) < 1000:
                    continue
                title = normalize(text.splitlines()[0][6:])
                if not title or title in titles:
                    continue
                titles.add(title)
                sample.append(dict(prompt=p, sha256=digest(path.read_bytes())))
                if len(sample) == SIZE:
                    save("recall_sample", sample)
                    return
            print("Articles", len(sample))
    raise ValueError("Insufficient fresh papers")


def retrieve():
    from citationguard.ingest.chunk import chunk_all
    from citationguard.verify.retrieve import PaperStore
    embedder = None
    seen = excluded()
    records = []
    for item in load("recall_sample"):
        prompt = item["prompt"]
        doc = prompt["PMCID"]
        if not doc.isdigit() or doc in seen:
            raise ValueError("Duplicate or previously used article")
        seen.add(doc)
        raw = (ROOT / "txt_files" / f"PMC{doc}.txt").read_bytes()
        if digest(raw) != item["sha256"]:
            raise ValueError("Changed paper")
        pages = [dict(text=raw.decode("utf8"), page=None, section="article")]
        store = PaperStore(chunks=chunk_all({doc: pages}), embedder=embedder)
        embedder = store.embedder
        for d, claim in hypotheses(prompt).items():
            records.append(dict(doc=doc, prompt=prompt["PromptID"], direction=d,
                                split="fresh", claim=claim, hits=store.search(claim, doc)))
    return records


def predict():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = retrieve()
    print("Retrieved", len(records))
    release()
    rank(records, device)
    save("recall_ranked", records)
    print("Reranked")
    release()
    infer(records, device)
    save("recall_inference", records)


if __name__ == "__main__":
    prepare()
    predict()
