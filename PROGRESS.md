# CitationGuard — current research status

**Snapshot: 13 December 2026**

## Research question

For a claim attributed to one of five information-retrieval/NLP papers, how do hybrid lexical+dense retrieval and NLI verification behave, and do rule-based or Qwen-assisted query retries improve three-way claim-verdict accuracy?

## Implemented pipeline

1. PyMuPDF extracts the five local PDFs and preserves page and section metadata.
2. Text is divided into approximately 300-whitespace-token chunks with 15% overlap.
3. BM25 and BGE-small-en-v1.5 rank passages from the cited paper only. Reciprocal-rank fusion uses `k=60`; up to 10 candidates are scored per pass.
4. Frozen DeBERTa MNLI/FEVER/ANLI inference produces entailment and contradiction scores. Project-specific score thresholds and a contradiction gate map these scores to Supported, Partially Supported, or Unsupported.
5. Arm A stops after the initial retrieval. Arm B makes a deterministic content-word retry for a partial result. Arm C uses frozen Qwen2.5-1.5B-Instruct to rewrite the search query only for a partial result, up to two retries. Qwen never chooses the verdict.
6. A separate Logistic Regression experiment learns from frozen-model outputs and metadata. It is evaluated with five-fold stratified nested cross-validation; it does not fine-tune either transformer.

The Rust crate contains standalone BM25 and RRF functions with unit tests. It is not connected to Python retrieval or included in the paper's measured model comparison.

## Data and evaluation

- Corpus: five papers (`bm25`, `rag`, `dpr`, `specter`, and `colbert`).
- Pilot: 80 labelled claims — 42 Supported, 9 Partially Supported, and 29 Unsupported.
- The pilot includes synthetic or controlled claim variations. It is not an independently sampled collection of student writing.
- Strict accuracy and macro-F1 are reported for the three-way label task. New
  runs also record a nominal row-wise 95% Wilson interval for accuracy and hash
  the claim dataset and local source PDFs alongside fixed pipeline settings.
- New claim data can be reviewed blindly by a second annotator, summarized with
  raw agreement and Cohen's kappa, and assigned a separate adjudicated label.
  Evaluation can require those fields before running; no additional claims or
  new accuracy results have been created in this update.
- A written labeling rubric now defines the three labels, evidence-recording
  rules, blind review, adjudication, and paper-level split policy.
- A separate SciFact development-set evaluation was run for the frozen
  DeBERTa verifier on 340 external claim–cited-abstract pairs. See
  [SCIFACT_EVALUATION.md](SCIFACT_EVALUATION.md); keep those binary abstract
  metrics separate from the original three-way full-PDF pilot results.

| System | Accuracy | Macro-F1 |
|---|---:|---:|
| Arm A — hybrid retrieval, no retry | 71.3% | 0.648 |
| Arm B — rule-based retry | 72.5% | 0.659 |
| Arm C — Qwen query rewrite | 73.8% | 0.670 |
| Logistic Regression — nested out-of-fold | 70.0% | 0.616 |

For Arm A vs. Arm C, the exact McNemar test has two corrected examples and no regressions (`p=0.50`). This is not statistically significant. The learned layer scores below the rule baseline in nested out-of-fold evaluation.

## Limits to the current evidence

- The sample is small, partly synthetic, and drawn from only five related technical papers.
- The decision thresholds were selected during development using the same 80-claim pilot set; there is no separate external test set.
- Inter-annotator agreement and blind annotation by multiple reviewers have not been measured.
- Retrieval quality has not yet been evaluated independently from final verdict quality.
- These results do not establish generalization to arbitrary papers or real literature reviews.

## Recommended next research steps

1. Write and freeze a label rubric; collect and adjudicate a new set with the independent-review workflow and report agreement.
2. Collect an external test set from papers outside the current five. Keep threshold and model selection confined to training/development data.
3. Report retrieval metrics separately (for example, evidence Recall@k) before evaluating the verdict layer.
4. Add paper-cluster-aware uncertainty estimates when enough independent test papers are available; retain exact paired tests and conduct a planned error analysis.
5. Integrate Rust with Python only after a parity benchmark confirms identical ranking behavior and a measured performance benefit.
