"""Nested-CV evaluation and full-data fit for CitationGuard's decision layer.

Usage: python train_verifier.py
Reads cached Arm-A outputs in results/week1_no_retry.jsonl, writes an
out-of-fold report, and saves a local model for ask.py.
"""
import json

from citationguard.config import RESULTS_DIR, ROOT
from citationguard.eval.trainable import feature_row, fit_final, nested_oof

LABELS = ["supported", "partially", "unsupported"]
SOURCE = RESULTS_DIR / "week1_no_retry.jsonl"
MODEL_PATH = ROOT / "models" / "claim_verifier.joblib"


def main() -> None:
    from joblib import dump
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score)
    from citationguard.eval.mcnemar import mcnemar

    with SOURCE.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if len(records) < 30:
        raise RuntimeError(f"Expected a useful labelled set; found {len(records)} rows.")
    if any(not r.get("gold") or "score" not in r for r in records):
        raise ValueError("Cached results must contain gold labels and NLI scores.")

    y = [r["gold"] for r in records]
    oof, selected_cs = nested_oof(records)
    base = [r["verdict"] for r in records]

    summary = {
        "dataset": str(SOURCE.relative_to(ROOT)),
        "n": len(records),
        "label_counts": {label: y.count(label) for label in LABELS},
        "evaluation": "5-fold stratified nested cross-validation; C selected in inner folds",
        "feature_names": list(feature_row(records[0]).keys()),
        "base_rule": {
            "accuracy": float(accuracy_score(y, base)),
            "macro_f1": float(f1_score(y, base, labels=LABELS, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y, base, labels=LABELS).tolist(),
        },
        "learned_classifier_oof": {
            "accuracy": float(accuracy_score(y, oof)),
            "macro_f1": float(f1_score(y, oof, labels=LABELS, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y, oof, labels=LABELS).tolist(),
            "classification_report": classification_report(
                y, oof, labels=LABELS, output_dict=True, zero_division=0),
        },
        "paired_exact_mcnemar_oof_vs_rule": mcnemar(
            [a == g for a, g in zip(base, y)],
            [p == g for p, g in zip(oof, y)],
        ),
        "nested_fold_selected_C": selected_cs,
        "limitation": "Small, partly synthetic dataset; nested CV is exploratory and is not an external test set.",
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    oof_path = RESULTS_DIR / "trainable_verifier_oof.jsonl"
    with oof_path.open("w", encoding="utf-8") as f:
        for row, pred in zip(records, oof):
            f.write(json.dumps({
                "claim_id": row["claim_id"], "paper": row["paper"],
                "gold": row["gold"], "base_verdict": row["verdict"],
                "learned_verdict_oof": pred,
            }, ensure_ascii=False) + "\n")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    model, final_c = fit_final(records)
    dump({"model": model, "labels": LABELS, "C": final_c,
          "deployment_fit_rows": len(records), "feature_version": 1}, MODEL_PATH)
    summary["deployment_fit"] = {
        "training_rows": len(records), "selected_C": final_c,
        "artifact": str(MODEL_PATH.relative_to(ROOT)),
        "note": "Fit on all labelled rows for demonstration; do not report its training score as evaluation.",
    }
    summary_path = RESULTS_DIR / "trainable_verifier_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "n": len(records),
        "labels": summary["label_counts"],
        "rule_accuracy": summary["base_rule"]["accuracy"],
        "rule_macro_f1": summary["base_rule"]["macro_f1"],
        "classifier_oof_accuracy": summary["learned_classifier_oof"]["accuracy"],
        "classifier_oof_macro_f1": summary["learned_classifier_oof"]["macro_f1"],
        "selected_C_outer_folds": selected_cs,
        "final_C": final_c,
        "summary": str(summary_path.relative_to(ROOT)),
        "artifact": str(MODEL_PATH.relative_to(ROOT)),
    }, indent=2))


if __name__ == "__main__":
    main()
