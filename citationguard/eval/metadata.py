"""Reproducibility metadata for a CitationGuard evaluation run."""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from citationguard.config import (
    CHUNK_OVERLAP, CHUNK_TOKENS, HF_CACHE, INDEX_DIR, MAX_AGENT_STEPS, RRF_K,
    TH_CONTRADICT, TH_PARTIAL, TH_SUPPORTED, TOP_K, PAPERS_DIR,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_revision(repo_id: str) -> str | None:
    owner, name = repo_id.split("/", 1)
    ref_file = HF_CACHE / "hub" / f"models--{owner}--{name}" / "refs" / "main"
    return ref_file.read_text(encoding="utf-8").strip() if ref_file.is_file() else None


def experiment_metadata(claims_path: Path, claims: list[dict], split: str | None,
                         arms: list[str]) -> dict:
    """Capture data identity and fixed settings without local absolute paths."""
    papers = sorted({str(row["paper"]) for row in claims})
    return {
        "dataset": {
            "file": claims_path.name,
            "sha256": _sha256(claims_path),
            "split": split or "all",
            "n_claims": len(claims),
            "label_counts": dict(sorted(Counter(row["gold"] for row in claims).items())),
            "papers": papers,
        },
        "paper_pdf_sha256": {
            paper: _sha256(PAPERS_DIR / f"{paper}.pdf")
            for paper in papers if (PAPERS_DIR / f"{paper}.pdf").is_file()
        },
        "index_database_sha256": (
            _sha256(INDEX_DIR / "citationguard.db")
            if (INDEX_DIR / "citationguard.db").is_file() else None
        ),
        "arms": arms,
        "models": {
            "dense_retrieval": "BAAI/bge-small-en-v1.5",
            "nli_judge": "MoritzLaurer/deberta-v3-base-mnli-fever-anli",
            "query_rewriter": "Qwen/Qwen2.5-1.5B-Instruct",
            "query_rewriter_role": "query rewrite only; it does not assign verdicts",
        },
        "model_revisions": {
            repo: _model_revision(repo) for repo in (
                "BAAI/bge-small-en-v1.5",
                "MoritzLaurer/deberta-v3-base-mnli-fever-anli",
                "Qwen/Qwen2.5-1.5B-Instruct",
            )
        },
        "retrieval": {
            "chunk_tokens_target": CHUNK_TOKENS,
            "chunk_overlap_fraction": CHUNK_OVERLAP,
            "rrf_k": RRF_K,
            "top_k": TOP_K,
        },
        "decision": {
            "entailment_supported_threshold": TH_SUPPORTED,
            "entailment_partial_threshold": TH_PARTIAL,
            "contradiction_gate": TH_CONTRADICT,
            "thresholds_are_calibrated_probabilities": False,
        },
        "uncertainty": {
            "accuracy_interval": "95% Wilson, nominal row-wise interval",
            "assumption": "claims treated as independent; claims are clustered by paper, so this is not cluster-adjusted",
        },
        "agent": {"maximum_query_rewrites": MAX_AGENT_STEPS},
        "note": "Record settings before inspecting held-out test results; do not tune on that split.",
    }
