"""Train and evaluate a lightweight claim-verdict classifier.

The base retriever and DeBERTa model remain frozen. This module learns the
final three-way decision from their scores and auditable evidence features.
Cross-validated metrics are the research estimate; the final artifact is fit
on all labelled examples for interactive use only.
"""
from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)


def feature_row(record: dict) -> dict[str, float | str]:
    """Convert one verification result to stable, label-free features."""
    claim = record.get("claim", record.get("text", ""))
    evidence = record.get("evidence_text", "")
    claim_tokens = TOKEN_RE.findall(claim)
    evidence_tokens = TOKEN_RE.findall(evidence)
    drift = record.get("drift_signals") or {}
    flags = set(drift.get("flags", []))
    subclaims = record.get("subclaims") or []
    has_contradiction = "contradiction" in record
    return {
        "paper": str(record.get("paper", "unknown")),
        "rule_verdict": str(record.get("verdict", "unknown")),
        "nli_entailment": float(record.get("score", 0.0)),
        "nli_contradiction": float(record.get("contradiction", 0.0)),
        "has_contradiction_score": float(has_contradiction),
        "claim_token_count": float(len(claim_tokens)),
        "evidence_token_count": float(len(evidence_tokens)),
        "evidence_claim_length_ratio": float(len(evidence_tokens) / max(1, len(claim_tokens))),
        "drift_risk": float(drift.get("risk_score", 0.0)),
        "drift_number": float("number_mismatch" in flags or "claim_contains_number_not_seen_in_evidence" in flags),
        "drift_hedge": float("possible_hedge_strengthening" in flags),
        "drift_scope": float("possible_scope_expansion" in flags),
        "retried": float(bool(record.get("retried", False))),
        "subclaim_count": float(max(1, len(subclaims))),
    }


def make_estimator():
    """Pipeline and small regularization grid used in nested CV."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        DictVectorizer(sparse=False),
        StandardScaler(),
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        ),
    )


def nested_oof(records: list[dict], folds: int = 5, seed: int = 42):
    """Return nested-CV predictions, selecting C only inside each train fold."""
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    x = [feature_row(r) for r in records]
    y = [r["gold"] for r in records]
    outer = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    predictions: list[str | None] = [None] * len(records)
    chosen_c: list[float] = []
    for train_idx, test_idx in outer.split(x, y):
        train_y = [y[i] for i in train_idx]
        min_class_count = min(train_y.count(label) for label in set(train_y))
        inner_folds = min(3, min_class_count)
        inner = StratifiedKFold(n_splits=inner_folds, shuffle=True,
                                random_state=seed)
        search = GridSearchCV(
            make_estimator(),
            {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
            scoring="f1_macro",
            cv=inner,
            refit=True,
            n_jobs=1,
        )
        search.fit([x[i] for i in train_idx], train_y)
        fold_predictions = search.predict([x[i] for i in test_idx])
        for i, pred in zip(test_idx, fold_predictions):
            predictions[i] = str(pred)
        chosen_c.append(float(search.best_params_["logisticregression__C"]))
    return [str(p) for p in predictions], chosen_c


def fit_final(records: list[dict]):
    """Tune C on all labelled rows and fit the model for local inference."""
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    x = [feature_row(r) for r in records]
    y = [r["gold"] for r in records]
    min_class_count = min(y.count(label) for label in set(y))
    cv = StratifiedKFold(n_splits=min(5, min_class_count), shuffle=True,
                         random_state=42)
    search = GridSearchCV(
        make_estimator(),
        {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
        scoring="f1_macro",
        cv=cv,
        refit=True,
        n_jobs=1,
    )
    search.fit(x, y)
    return search.best_estimator_, float(search.best_params_["logisticregression__C"])
