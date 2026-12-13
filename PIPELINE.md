# CitationGuard: current pipeline and runbook

## What the system does

CitationGuard checks whether a literature-review claim is supported by the
paper it cites. It returns a three-way verdict plus verbatim evidence, page,
section, NLI scores, retry trace, and explainable citation-drift signals.

## End-to-end flow

```text
data/papers/*.pdf
  -> PyMuPDF extraction (column order, cleanup, headers/footers)
  -> section/page-aware chunks (300 tokens, 15% overlap)
  -> BGE-small embeddings + SQLite evidence store
  -> cited-paper-only dense + BM25 retrieval
  -> Reciprocal Rank Fusion (RRF_K=60, TOP_K=10)
  -> DeBERTa MNLI/FEVER/ANLI judge
  -> contradiction gate + project-specific verdict thresholds
  -> optional compound-claim decomposition and weakest-link merge
  -> optional Qwen query rewrite (only while verdict is partial, max 2 steps)
  -> optional Qwen paragraph-to-claim extraction for interactive use
  -> optional learned Logistic Regression verdict layer (trained on labelled claims)
  -> evidence report + drift signals + evaluation metrics
```

Python currently runs retrieval and pretrained model inference.
`evidence_core/` contains standalone Rust BM25/RRF primitives; it is not
integrated into the evaluated Python pipeline, and no Python-vs-Rust speedup
has been measured.

To test the LLM in the user-facing workflow, paste a paragraph and choose its
source paper:

```powershell
python ask_paragraph.py "RAG may reduce hallucinations and uses retrieved documents to support generation." rag
```

Qwen extracts structured atomic claims and preserves hedges. DeBERTa still
produces the final verdict for each extracted claim.

For a controlled LLM-judge comparison using the same retrieved evidence as the
NLI system, run a small smoke test first:

```powershell
python run_llm_baseline.py --limit 5
```

Then run all 80 claims:

```powershell
python run_llm_baseline.py
```

This is a Qwen baseline, not an automated ChatGPT comparison. A true ChatGPT
comparison requires collecting ChatGPT outputs through an API or manually
running the same prompts; the result should then be scored with the same
metrics.

## Run with the current five papers

From PowerShell:

```powershell
cd "D:\NLP project"
.\.venv\Scripts\Activate.ps1
python run_week1.py
```

This builds the index if it does not exist, then runs Arm A and Arm B. To
re-extract and re-embed the PDFs after replacing a paper:

```powershell
python run_week1.py --rebuild
```

Run the agentic Arm C comparison after Arm A/B results exist:

```powershell
python run_week3.py
```

Run the local unit tests:

```powershell
python -m unittest discover -s tests -v
```

Run the Rust tests after installing/selecting a Rust toolchain:

```powershell
cargo test --manifest-path evidence_core\Cargo.toml
```

## Current data

The current corpus is five papers in `data/papers/`:

```text
bm25.pdf, rag.pdf, dpr.pdf, specter.pdf, colbert.pdf
```

The current evaluation uses 80 labelled claims from
`data/golden/claims_all.jsonl`. Generated index files are stored in
`data/index/`; experiment outputs are stored in `results/`.

## Model responsibilities

| Component | Model/implementation | Responsibility |
|---|---|---|
| Dense retrieval | `BAAI/bge-small-en-v1.5` | Embed claims and passages |
| Lexical retrieval | Python BM25; standalone Rust implementation | Exact-term ranking; Rust is not used in measured Python results |
| Final judge | `MoritzLaurer/deberta-v3-base-mnli-fever-anli` | Entailment/contradiction model scores, not calibrated truth probabilities |
| Learned decision layer | Logistic Regression | Learns a final verdict from frozen-model scores and evidence/drift features |
| Query router | `Qwen/Qwen2.5-1.5B-Instruct` | Rewrite uncertain search queries only |
| Drift signals | Explainable Python rules | Numbers, hedges, and scope changes |

The embedding model, NLI judge, and Qwen router are frozen pretrained models.
The lightweight Logistic Regression decision layer is trained on the 80
labelled claim results; this does not fine-tune the transformer models.

## MSE-2 trainable decision layer

From PowerShell, run:

```powershell
python train_verifier.py
```

The script performs five-fold stratified nested cross-validation, selecting
Logistic Regression regularization inside each training fold. It writes
out-of-fold predictions and metrics to `results/trainable_verifier_oof.jsonl`
and `results/trainable_verifier_summary.json`, then fits a demonstration model
on all 80 labelled rows at `models/claim_verifier.joblib`. `ask.py` shows the
rule-based NLI verdict and the experimental learned decision separately.

Current pilot result: the rule baseline is 71.3% accuracy / 0.648 macro-F1;
the learned layer is 70.0% / 0.616 on nested out-of-fold predictions. The
learned model currently does not improve the baseline. Treat these as
exploratory results because the set is small, partly synthetic, and not an
independent external test set. The thresholds were also selected using this
pilot set, so nested cross-validation does not make threshold selection
independent of the evaluation claims.
