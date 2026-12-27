# Locked full-text evaluation protocol

The optional expanded detector retains every existing passage alert. Additional
candidates require at least two distinct nonnumeric claim terms, 25% coverage,
a DeBERTa contradiction score of at least 0.60, and a contradiction score
weighted by square-root coverage at least as high as the best similarly
weighted entailment among windows sharing two or more terms. Thresholds
were selected on the earlier 356 SciFact pairs using a grid of 36 settings,
maximizing recall subject to 70% development precision.

Use [Evidence Inference](https://github.com/jayded/evidence-inference)
revision a661e8c14f973398380c8865cf2f27a535aaaf6d. Exclude train/validation
paper IDs, missing or short texts (under 1,000 words), duplicate titles and
normalized title matches across the SciFact corpus. Take the first 100 eligible
test papers in deterministic SHA-256 order and the lowest numbered usable
prompt per paper. The exact sample and text fingerprints are bound by the
manifest SHA-256 `5c1268fa62a9ed073fe22b6ae2c681c6e489c67d3f99d7fd04e1074a64d01273`.

For each article, index the full plain text as one logical record, use the
existing chunker and hybrid top-ten retrieval, and score the three templated
outcome statements individually. Both detectors use identical evidence windows.
No evidence spans or gold annotations are used to create the statements.
Save predictions before downloading annotations.

Retain a prompt only when valid annotation rows agree on one of the three
outcomes. Ignore invalid labels. Count the matching statement as supported
and the two alternatives as contradicting the annotated comparison. This tests
disagreement with an outcome label, a proxy for contradiction. It does not
establish whether two passages conflict or whether the cited quote suffices.
Report both detectors' precision, recall, F1, confusion counts and false-positive
rate. Estimate paired changes in recall and false-positive rate with 5,000
paper-level bootstrap draws (seed 42). Do not tune on these outcomes.

## Held-out results

The [prediction commit](https://github.com/upadhyay74aman/Citation-Guard/commit/d1c3855baadb05eb137f0aab8247f94332e58425)
preceded the first download of outcome labels. All 100 papers qualified.
The [results](results/fulltext_review.json) cover 200 statements inconsistent
with the annotated outcome and 100 matching it.

| Passage alert | Detected | False alarms | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| Original | 34/200 | 4/100 | 17.0% | 89.5% | 0.286 |
| Expanded | 167/200 | 32/100 | 83.5% | 83.9% | 0.837 |

Recall rose 66.5 percentage points (paired 95% interval 59.5 to 73.5).
The false-positive rate rose 28 points (19 to 37). The expanded check
produced 133 additional correct alerts and 28 additional false alarms.
Use the alerts for manual review. Precision depends on the constructed
two-to-one class ratio. The sample is public and model pretraining exposure
is unknown. These results measure templated outcome disagreement using full
article text, not PDF parsing, natural citation errors or verdict accuracy.
The [SciFact development scores](results/conflict_development.json) were
used to select thresholds and are reported separately.

## How to reproduce

For a quick check of the published counts, install the [project dependencies](README.md#setup)
and run `python score_fulltext_review.py score`. This reads the committed
predictions, downloads the pinned public annotation file and recomputes the
summary. It needs neither a GPU nor the original papers.

To repeat model inference, first follow the [SciFact setup](SCIFACT_EVALUATION.md#reproduce)
for the prior-title exclusion list. All commands run at the repository root.

```powershell
python develop_conflicts.py
python run_fulltext_review.py prepare
python run_fulltext_review.py predict
python score_fulltext_review.py replicate
```

The development command reruns threshold selection and stores all trials
under `data/external/scifact/results/`. It leaves the locked constants alone.
The next two commands download input texts and prompts and write local
predictions. The last command checks the sample fingerprint, compares the new
flags to the published flags and saves `replication.json` under
`data/external/evidence_inference/`. The original one-time `seal` command
refuses to overwrite a lock or run with the annotation file already present.
The source is public. Rerunning this sample after publication is a replication.

## Try an individual PDF

```powershell
python run_fulltext_review.py pdf attention.pdf "The Transformer uses recurrence instead of attention."
```

Use a local copy of [Attention Is All You Need](https://arxiv.org/pdf/1706.03762)
or supply a different PDF and claim. The command prints the normal no-retry
verdict, then reports original or additional alerts and the selected text.
Check the quoted passage in context. An alert is a review suggestion and
does not change the model verdict. This command is separate from the dashboard.
