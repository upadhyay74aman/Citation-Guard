"""Blind inputs for the optional Evidence Inference full-text check."""
import csv
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

from citationguard.config import DATA_DIR

ROOT = DATA_DIR / "external" / "evidence_inference"
REVISION = "a661e8c14f973398380c8865cf2f27a535aaaf6d"
URL = f"https://raw.githubusercontent.com/jayded/evidence-inference/{REVISION}/annotations/"
N_PAPERS = 100


def digest(data):
    return hashlib.sha256(data).hexdigest()


def download(relative):
    import requests
    path = ROOT / relative
    if path.is_file():
        return path
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(4):
        try:
            response = requests.get(URL + relative, timeout=45)
            if relative.startswith("txt_files/") and (response.status_code == 404 or
                                                      (response.ok and not response.content)):
                return None
            response.raise_for_status()
            if not response.content:
                raise ValueError("Empty source file")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(response.content)
            tmp.replace(path)
            return path
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def choose(prompts, test, other):
    """One prompt per held-out paper. Neither labels nor evidence influence sampling."""
    by_doc = {}
    for row in prompts:
        doc = row["PMCID"].strip()
        if doc not in test or doc in other or not doc.isdigit():
            continue
        fields = [row[k].strip() for k in ("Outcome", "Intervention", "Comparator")]
        if not all(fields) or fields[1].casefold() == fields[2].casefold():
            continue
        if doc not in by_doc or int(row["PromptID"]) < int(by_doc[doc]["PromptID"]):
            by_doc[doc] = row
    return sorted(by_doc.values(), key=lambda r: digest(("cg-v1/" + r["PMCID"]).encode()))


def hypotheses(prompt):
    outcome, arm, control = (" ".join(prompt[k].split())
                             for k in ("Outcome", "Intervention", "Comparator"))
    return {1: f"Compared with {control}, {arm} significantly increased {outcome}.",
            -1: f"Compared with {control}, {arm} significantly decreased {outcome}.",
            0: f"There was no statistically significant difference in {outcome} between {arm} and {control}."}


def normalize(text):
    return " ".join(re.findall("[a-z0-9]+", text.lower()))


def prior_titles():
    # Conservative exclusion even for SciFact papers never scored by CitationGuard.
    corpus = DATA_DIR / "external" / "scifact" / "data" / "corpus.jsonl"
    with corpus.open(encoding="utf8") as stream:
        return {normalize(json.loads(line)["title"]) for line in stream if line.strip()}


def prepare():
    ids = {s: set(download(f"splits/{s}_article_ids.txt").read_text(
        encoding="utf-8-sig").split()) for s in ("train", "validation", "test")}
    prompts = choose(rows(download("prompts_merged.csv")), ids["test"],
                     ids["train"] | ids["validation"])
    titles = prior_titles()
    selected = []
    for start in range(0, len(prompts), 20):
        group = prompts[start:start+20]
        with ThreadPoolExecutor(max_workers=4) as workers:
            files = list(workers.map(download, [
                f"txt_files/PMC{row['PMCID']}.txt" for row in group]))
        for prompt, path in zip(group, files, strict=True):
            if path is None:
                continue
            content = path.read_text(encoding="utf8")
            if len(content.split()) < 1000 or not content.startswith("TITLE:"):
                continue
            title = normalize(content.splitlines()[0].removeprefix("TITLE:"))
            if not title or title in titles:
                continue
            titles.add(title)
            selected.append({"prompt": prompt, "sha256": digest(path.read_bytes())})
            if len(selected) == N_PAPERS:
                (ROOT / "inputs.json").write_bytes(json.dumps(selected, sort_keys=True).encode())
                return
    raise ValueError("Too few eligible full papers")


def inputs():
    manifest = json.loads((ROOT / "inputs.json").read_bytes())
    if len(manifest) != N_PAPERS or len({m["prompt"]["PMCID"] for m in manifest}) != N_PAPERS:
        raise ValueError("Missing or duplicated papers")
    for item in manifest:
        prompt = item["prompt"]
        doc = prompt["PMCID"]
        if not doc.isdigit():
            raise ValueError("Invalid paper ID")
        raw = (ROOT / "txt_files" / f"PMC{doc}.txt").read_bytes()
        if digest(raw) != item["sha256"]:
            raise ValueError("Changed article")
        yield prompt, raw.decode("utf8")
