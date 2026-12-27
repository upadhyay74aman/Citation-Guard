"""Paper-disjoint Evidence Inference cohorts for the optional verifier."""
import json
from concurrent.futures import ThreadPoolExecutor

from citationguard.eval.fulltext import (
    ROOT, choose, digest, download, hypotheses, normalize, prior_titles, rows,
)
from citationguard.config import RESULTS_DIR

WORK = ROOT / "ensemble"
SIZES = {"train": 120, "stack": 50, "calibrate": 30, "test": 50}


def prepare():
    WORK.mkdir(exist_ok=True, parents=True)
    ids = {s: set(download(f"splits/{s}_article_ids.txt").read_text(
        encoding="utf-8-sig").split()) for s in ("train", "validation", "test")}
    previous = json.loads((RESULTS_DIR / "fulltext_blind_lock.json").read_bytes())
    seen = {p[0] for p in previous["predictions"]}
    titles = prior_titles()
    prompts = list(rows(download("prompts_merged.csv")))
    manifest = []
    for split, size in SIZES.items():
        source = split if split in ids else "validation"
        exclude = seen.union(*(v for k, v in ids.items() if k != source))
        candidates = choose(prompts, ids[source], exclude)
        count = 0
        with ThreadPoolExecutor(max_workers=5) as pool:
            for i in range(0, len(candidates), 12):
                group = candidates[i:i+12]
                paths = pool.map(download, [f"txt_files/PMC{p['PMCID']}.txt" for p in group])
                for p, path in zip(group, paths):
                    if not path:
                        continue
                    text = path.read_text(encoding="utf8")
                    if not text.startswith("TITLE:") or len(text.split()) < 1000:
                        continue
                    title = normalize(text.splitlines()[0][6:])
                    if not title or title in titles:
                        continue
                    titles.add(title)
                    seen.add(p["PMCID"])
                    manifest.append(dict(split=split, prompt=p, sha256=digest(path.read_bytes())))
                    count += 1
                    if count == size:
                        break
                print(split, count)
                if count == size:
                    break
        if count != size:
            raise ValueError("Insufficient eligible papers")
    (WORK / "manifest.json").write_bytes(json.dumps(manifest, sort_keys=True).encode())


def validate_manifest(manifest):
    from collections import Counter
    if Counter(x["split"] for x in manifest) != SIZES:
        raise ValueError("Unexpected paper counts")
    previous = json.loads((RESULTS_DIR / "fulltext_blind_lock.json").read_bytes())
    seen = {p[0] for p in previous["predictions"]}
    hashes = set()
    for item in manifest:
        doc = item["prompt"]["PMCID"]
        if not doc.isdigit() or doc in seen or item["sha256"] in hashes:
            raise ValueError("Invalid, duplicate or previously tested article")
        seen.add(doc)
        hashes.add(item["sha256"])


def samples(split=None):
    from citationguard.ingest.chunk import chunk_all
    from citationguard.verify.retrieve import PaperStore

    embedder = None
    manifest = json.loads((WORK / "manifest.json").read_bytes())
    validate_manifest(manifest)
    for item in manifest:
        if split and item["split"] != split:
            continue
        prompt = item["prompt"]
        doc = prompt["PMCID"]
        raw = (ROOT / "txt_files" / f"PMC{doc}.txt").read_bytes()
        if digest(raw) != item["sha256"]:
            raise ValueError("Article changed")
        pages = [dict(text=raw.decode("utf8"), page=None, section="article")]
        store = PaperStore(chunks=chunk_all({doc: pages}), embedder=embedder)
        embedder = store.embedder
        for direction, claim in hypotheses(prompt).items():
            yield dict(split=item["split"], doc=doc, prompt=prompt["PromptID"],
                       direction=direction, claim=claim), store


if __name__ == "__main__":
    prepare()
