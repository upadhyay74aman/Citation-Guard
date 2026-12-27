"""Lock predictions before fetching any outcome labels. Score the lock separately."""
import argparse
import json
from collections import Counter, defaultdict

from citationguard.config import RESULTS_DIR
from citationguard.eval.comparison import binary, compare
from citationguard.eval.fulltext import ROOT, REVISION, N_PAPERS, digest, download, hypotheses, inputs, rows

LOCK = RESULTS_DIR / "fulltext_blind_lock.json"
REPORT = RESULTS_DIR / "fulltext_review.json"
GOLD = "annotations_merged.csv"


def validated_predictions():
    manifest = digest((ROOT / "inputs.json").read_bytes())
    expected = {(p["PMCID"], p["PromptID"], direction): digest(text.encode())
                for p, _ in inputs() for direction, text in hypotheses(p).items()}
    raw = (ROOT / "predictions.jsonl").read_bytes()
    packed = []
    for line in raw.splitlines():
        row = json.loads(line)
        key = row["paper"], row["prompt"], row["direction"]
        if (row["inputs_sha256"] != manifest or key not in expected
                or expected.pop(key) != row["claim_sha256"]):
            raise ValueError("Input mismatch, unknown hypothesis or duplicate prediction")
        a, b = row["baseline"], row["expanded"]
        if not isinstance(a, bool) or not isinstance(b, bool) or (a and not b):
            raise ValueError("Invalid nested flags")
        packed.append([*key, int(a), int(b)])
    if expected or len(packed) != N_PAPERS * 3:
        raise ValueError("Incomplete predictions")
    return dict(dataset_revision=REVISION, inputs_sha256=manifest,
                predictions_sha256=digest(raw),
                fields=["paper", "prompt", "direction", "baseline", "expanded"],
                predictions=packed)


def seal():
    if (ROOT / GOLD).exists() or LOCK.exists():
        raise ValueError("Already unblinded or sealed. Use replicate for a new run.")
    data = validated_predictions()
    from pathlib import Path
    from citationguard.config import EMBED_MODEL, NLI_MODEL
    data["models"] = {name: Path(path).name if Path(path).is_dir() else path
                      for name, path in (("bge", EMBED_MODEL), ("deberta", NLI_MODEL))}
    RESULTS_DIR.mkdir(exist_ok=True)
    LOCK.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf8")
    print("Locked", len(data["predictions"]), "predictions", data["predictions_sha256"])


def outcomes(annotations):
    """Require unanimity across valid outcome codes. Duplicate votes add no weight."""
    labels = defaultdict(set)
    for row in annotations:
        if row["Valid Label"].strip().lower() not in ("1", "1.0", "true"):
            continue
        value = row["Label Code"].strip()
        if value in ("-1", "0", "1", "-1.0", "0.0", "1.0"):
            labels[row["PMCID"].strip(), row["PromptID"].strip()].add(int(float(value)))
    return labels


def score(predictions, labels):
    grouped = defaultdict(dict)
    for doc, prompt, direction, a, b in predictions:
        group = grouped[doc, prompt]
        if direction in group or a not in (0, 1) or b not in (0, 1) or a > b:
            raise ValueError("Duplicate direction or invalid flags")
        group[direction] = (a, b)
    if len(grouped) != len({d for d, _ in grouped}):
        raise ValueError("Multiple prompts for a paper")
    skipped, distribution = Counter(), Counter()
    actual, baseline, expanded, papers = [], [], [], []
    for key, group in grouped.items():
        if set(group) != {-1, 0, 1}:
            raise ValueError("Missing outcome direction")
        codes = labels.get(key, set())
        if len(codes) != 1:
            skipped["disagreement" if codes else "no_valid_code"] += 1
            continue
        outcome = next(iter(codes))
        distribution[str(outcome)] += 1
        for direction, (old, new) in group.items():
            papers.append(key[0])
            actual.append(direction != outcome)
            baseline.append(old)
            expanded.append(new)
    if not actual:
        raise ValueError("No unambiguous labels matched the predictions")

    def metrics(flags):
        result = binary(actual, flags)
        result["false_positive_rate"] = result["fp"] / (result["fp"] + result["tn"])
        return result

    def change(positive):
        ids = [i for i, match in enumerate(actual) if match == positive]
        return compare([papers[i] for i in ids], [expanded[i] for i in ids],
                       [baseline[i] for i in ids])

    return dict(papers_sampled=len(grouped), excluded_papers=dict(skipped),
                papers_scored=len(set(papers)), claims_scored=len(actual),
                outcome_codes=dict(distribution), baseline=metrics(baseline),
                expanded=metrics(expanded), recall_change=change(True),
                false_positive_rate_change=change(False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["seal", "score", "replicate"])
    mode = parser.parse_args().mode
    if mode == "seal":
        seal()
        return
    frozen = json.loads(LOCK.read_text(encoding="utf8"))
    if frozen["dataset_revision"] != REVISION or len(frozen["predictions"]) != 3 * N_PAPERS:
        raise ValueError("Unexpected lock version or sample size")
    data = validated_predictions() if mode == "replicate" else frozen
    if data["inputs_sha256"] != frozen["inputs_sha256"]:
        raise ValueError("Replication sample differs from the locked sample")
    annotation_path = download(GOLD)
    report = score(data["predictions"], outcomes(rows(annotation_path)))
    report.update(annotations_sha256=digest(annotation_path.read_bytes()),
                  predictions_sha256=data["predictions_sha256"])
    if mode == "replicate":
        report["matches_locked_flags"] = data["predictions"] == frozen["predictions"]
    target = REPORT if mode == "score" else ROOT / "replication.json"
    target.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
