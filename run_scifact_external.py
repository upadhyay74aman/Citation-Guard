"""External SciFact evaluation of CitationGuard's frozen DeBERTa judge.

This is intentionally an abstract-only transfer evaluation. SciFact provides
expert-labelled claim/cited-paper pairs and evidence abstracts; this script
does not evaluate PDF ingestion, hybrid retrieval, Qwen retries, or the learned
Logistic Regression layer.

Download/extract the official SciFact data archive, then run:
    python run_scifact_external.py
"""
from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from collections import Counter, defaultdict
from pathlib import Path

from citationguard.config import HF_CACHE, RESULTS_DIR, TH_CONTRADICT, TH_PARTIAL, TH_SUPPORTED
from citationguard.verify.judge import Judge
import torch

DATA_DIR = Path(__file__).resolve().parent / "data" / "external" / "scifact" / "data"
SOURCE_URL = "https://github.com/allenai/scifact"
ARCHIVE = DATA_DIR.parent / "data.tar.gz"
NLI_REPO = "MoritzLaurer/deberta-v3-base-mnli-fever-anli"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def paper_label(claim: dict, doc_id: str) -> str:
    rationales = claim.get("evidence", {}).get(doc_id, [])
    labels = {item["label"] for item in rationales}
    if labels == {"SUPPORT"}:
        return "SUPPORT"
    if labels == {"CONTRADICT"}:
        return "CONTRADICT"
    if not labels:
        return "NO_EVIDENCE"
    raise ValueError(f"SciFact claim {claim['id']} has conflicting labels for paper {doc_id}: {labels}")


def binary_metrics(rows: list[dict]) -> dict:
    gold = ["supported" if row["gold_source"] == "SUPPORT" else "not_supported" for row in rows]
    pred = ["supported" if row["verdict"] == "supported" else "not_supported" for row in rows]
    labels = ("supported", "not_supported")
    per_class = {}
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, pred))
        fp = sum(g != label and p == label for g, p in zip(gold, pred))
        fn = sum(g == label and p != label for g, p in zip(gold, pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": gold.count(label)}
    return {
        "accuracy": sum(g == p for g, p in zip(gold, pred)) / len(rows),
        "macro_f1": sum(per_class[label]["f1"] for label in labels) / len(labels),
        "per_class": per_class,
        "confusion_matrix": {
            actual: {guess: sum(g == actual and p == guess for g, p in zip(gold, pred))
                     for guess in labels}
            for actual in labels
        },
    }


def claim_cluster_accuracy_interval(rows: list[dict], repetitions: int = 2000,
                                    seed: int = 42) -> list[float]:
    """Percentile bootstrap interval resampling original claim IDs as clusters."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["claim_id"]].append(row)
    claim_ids = list(grouped)
    rng = random.Random(seed)
    values = []
    for _ in range(repetitions):
        sampled = [rng.choice(claim_ids) for _ in claim_ids]
        selected = [row for claim_id in sampled for row in grouped[claim_id]]
        values.append(sum(
            (row["gold_source"] == "SUPPORT") == (row["verdict"] == "supported")
            for row in selected
        ) / len(selected))
    values.sort()
    return [values[int(0.025 * repetitions)], values[min(repetitions - 1, int(0.975 * repetitions))]]


def main() -> None:
    claims_path, corpus_path = DATA_DIR / "claims_dev.jsonl", DATA_DIR / "corpus.jsonl"
    if not claims_path.is_file() or not corpus_path.is_file():
        raise SystemExit(
            f"SciFact data is missing. Download the official archive from {SOURCE_URL} "
            f"and extract its data/ directory into {DATA_DIR.parent}."
        )

    claims = read_jsonl(claims_path)
    corpus = {str(row["doc_id"]): row for row in read_jsonl(corpus_path)}
    pairs = []
    for claim in claims:
        for cited_doc in claim.get("cited_doc_ids", []):
            doc_id = str(cited_doc)
            if doc_id not in corpus:
                raise ValueError(f"Cited document {doc_id} is absent from the SciFact corpus")
            abstract_sentences = corpus[doc_id].get("abstract", [])
            abstract = " ".join(sentence.strip() for sentence in abstract_sentences if sentence.strip())
            if not abstract:
                raise ValueError(f"SciFact document {doc_id} has no abstract")
            pairs.append({
                "claim_id": str(claim["id"]),
                "claim": claim["claim"],
                "paper_id": doc_id,
                "paper_title": corpus[doc_id].get("title", ""),
                "gold_source": paper_label(claim, doc_id),
                "abstract": abstract,
            })

    counts = Counter(row["gold_source"] for row in pairs)
    print(f"SciFact development: {len(claims)} claims, {len(pairs)} cited-paper pairs")
    print(f"Source-label counts: {dict(sorted(counts.items()))}")
    print("Loading the frozen DeBERTa judge; no threshold tuning or model training.")
    judge = Judge()
    results = []
    for i, pair in enumerate(pairs, 1):
        judged = judge.best_evidence(pair["claim"], [{
            "paper": pair["paper_id"], "page": 1, "section": "abstract",
            "text": pair["abstract"],
        }])
        results.append({
            **{key: pair[key] for key in ("claim_id", "claim", "paper_id", "paper_title", "gold_source")},
            "gold_binary": "supported" if pair["gold_source"] == "SUPPORT" else "not_supported",
            "verdict": judged["verdict"],
            "predicted_binary": "supported" if judged["verdict"] == "supported" else "not_supported",
            "entailment_score": judged["score"],
            "contradiction_score": judged["contradiction"],
            "selected_abstract_evidence": judged["evidence_text"],
        })
        if i % 25 == 0 or i == len(pairs):
            print(f"  [{i}/{len(pairs)}] evaluated")

    unique_claims = len({row["claim_id"] for row in results})
    unique_papers = len({row["paper_id"] for row in results})
    metrics = binary_metrics(results)
    subgroup = {}
    for label in ("SUPPORT", "CONTRADICT", "NO_EVIDENCE"):
        group = [row for row in results if row["gold_source"] == label]
        subgroup[label] = {
            "n": len(group),
            "accuracy": (sum(row["predicted_binary"] == ("supported" if label == "SUPPORT" else "not_supported")
                             for row in group) / len(group)) if group else None,
            "partial_rate": (sum(row["verdict"] == "partially" for row in group) / len(group)) if group else None,
        }

    output_dir = DATA_DIR.parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "scifact_dev_direct_nli.jsonl"
    with predictions_path.open("w", encoding="utf-8") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "benchmark": "SciFact claims_dev, exploded into cited-claim/paper pairs",
        "run_date_utc": datetime.now(timezone.utc).date().isoformat(),
        "source": SOURCE_URL,
        "data_split": "public labelled development set; used without training or threshold tuning",
        "evidence_format": "abstract text only; not full PDFs",
        "scope": "Frozen DeBERTa verification with the cited abstract supplied; does not evaluate BM25/BGE retrieval, Qwen retries, or Logistic Regression.",
        "mapping": {
            "SUPPORT": "supported",
            "CONTRADICT": "not_supported",
            "no evidence annotation for this cited paper": "not_supported",
            "system partially verdict": "not_supported for binary metrics; also reported as partial rate",
        },
        "counts": {
            "claims": len(claims), "claim_paper_pairs": len(results),
            "unique_claims": unique_claims, "unique_cited_papers": unique_papers,
            "source_labels": dict(sorted(counts.items())),
        },
        "settings": {
            "nli_model": NLI_REPO,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "cached_model_revision": (
                (HF_CACHE / "hub" / "models--MoritzLaurer--deberta-v3-base-mnli-fever-anli" / "refs" / "main").read_text(encoding="utf-8").strip()
                if (HF_CACHE / "hub" / "models--MoritzLaurer--deberta-v3-base-mnli-fever-anli" / "refs" / "main").is_file()
                else None
            ),
            "thresholds": {"supported": TH_SUPPORTED, "partial": TH_PARTIAL, "contradiction_gate": TH_CONTRADICT},
            "dataset_archive_sha256": sha256(ARCHIVE) if ARCHIVE.is_file() else None,
        },
        "binary_metrics": metrics,
        "accuracy_95pct_claim_cluster_bootstrap_ci": claim_cluster_accuracy_interval(results),
        "bootstrap": {"replicates": 2000, "seed": 42, "cluster_unit": "original SciFact claim ID"},
        "source_label_subgroups": subgroup,
        "caveats": [
            "The SciFact development labels are public and have been used in prior research; this is an external benchmark transfer check, not a blind test set.",
            "Claims and cited-paper pairs are derived from biomedical citation contexts, unlike the project's NLP-focused PDF pilot.",
            "Multiple cited-paper pairs can share a claim; the confidence interval resamples by claim ID, but shared source papers can still induce dependence.",
            "SciFact has no partially-supported gold class; binary metrics therefore assess full support versus not fully supported.",
            "The abstract is supplied directly, so this measures NLI verdict transfer rather than end-to-end retrieval or agentic retry.",
        ],
    }
    summary_path = output_dir / "scifact_dev_direct_nli_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tracked_summary = RESULTS_DIR / "scifact_external_summary.json"
    tracked_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "pairs": len(results), "unique_claims": unique_claims,
        "unique_papers": unique_papers, "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "claim_cluster_bootstrap_ci": summary["accuracy_95pct_claim_cluster_bootstrap_ci"],
        "subgroups": subgroup, "summary": str(tracked_summary),
    }, indent=2))


if __name__ == "__main__":
    main()
