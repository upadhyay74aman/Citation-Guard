# External benchmark check: SciFact

## What this checks

This is a transfer evaluation of CitationGuard's **frozen DeBERTa verifier** on
the public labelled SciFact development split. SciFact is a scientific claim
verification benchmark with expert-written claims, cited-paper IDs, and
evidence rationales. See the [official dataset](https://github.com/allenai/scifact)
and its [EMNLP 2020 paper](https://aclanthology.org/2020.emnlp-main.609/).

The benchmark source contains abstracts, not full papers. For every claim and
each paper listed as cited in the source citation, the experiment supplies that
paper's abstract to the verifier. It therefore tests NLI verdict transfer on
outside papers; it does **not** test PDF extraction, BM25/BGE retrieval, Qwen
query rewriting, or the Logistic Regression layer.

## Run details

- SciFact `claims_dev.jsonl`: 300 claims.
- Expanded to 340 claim–cited-paper pairs from the source `cited_doc_ids`.
- 283 distinct cited paper IDs.
- Pair labels: 138 SUPPORT, 71 CONTRADICT, and 131 cited documents without a
  rationale/evidence annotation (NO_EVIDENCE).
- Gold mapping: SUPPORT is `supported`; CONTRADICT and NO_EVIDENCE are grouped
  as `not_supported`. SciFact has no `partially supported` gold class. A
  CitationGuard `partially` output is grouped as `not_supported` for binary
  metrics, and its rate is reported separately.
- DeBERTa checkpoint: `MoritzLaurer/deberta-v3-base-mnli-fever-anli`, cached
  revision recorded in the JSON summary.
- Frozen project thresholds: supported 0.60, partial 0.35, contradiction gate
  0.99. No model training or threshold tuning was performed on SciFact.
- Uncertainty: 2,000-replicate percentile bootstrap resampling by original
  SciFact claim ID. Repeated source papers may still create dependence.

## Results

| Metric | Result |
|---|---:|
| Binary accuracy | 79.7% |
| Binary macro-F1 | 0.781 |
| 95% claim-cluster bootstrap interval for accuracy | 75.5%–84.1% |
| Supported recall | 65.2% |
| Not-supported recall | 89.6% |

Confusion counts (rows are gold; columns are model prediction):

| Gold class | Predicted supported | Predicted not supported |
|---|---:|---:|
| Supported (138) | 90 | 48 |
| Not supported (202) | 21 | 181 |

The verifier more often missed a genuinely supported claim than accepted an
unsupported one: 48 supported pairs were predicted as not supported, while 21
not-supported pairs were predicted as supported. Binary accuracy combines
contradictions and no-evidence pairs, so the report also records their
individual subgroup scores in `results/scifact_external_summary.json`.

## Interpretation and limits

This is a **public development-set transfer check**, not a blind test: SciFact's
labels are public and have appeared in prior research. Its claims come from
biomedical citation contexts, while the original CitationGuard pilot uses five
NLP/IR papers. The evidence is an abstract, not the full cited paper. These
results are therefore separate from the original 80-claim, three-way PDF
pilot and must not be merged into its accuracy table as though they were the
same task.

The 79.7% figure shows that the frozen verifier can make useful binary
decisions on this external abstract set under the fixed thresholds. The 65.2%
supported recall reveals a substantial conservative false-negative problem.
The benchmark does not show that CitationGuard's hybrid retriever or Qwen retry
improves performance on external full papers.

## Reproduce

Download the official archive into `data/external/scifact/data.tar.gz`, extract
it under `data/external/scifact/`, then run:

```powershell
python run_scifact_external.py
```

The downloaded data and per-pair evidence log stay under the Git-ignored
`data/external/` directory. The aggregate result is saved to
`results/scifact_external_summary.json`.
