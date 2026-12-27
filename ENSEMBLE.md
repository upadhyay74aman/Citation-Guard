# Optional full-text verification experiment

The dashboard and ask.py still use the original pipeline. This experiment
asks whether the retrieved text supports one direction of a reported comparison.
It uses a separate binary model. A negative vote can mean insufficient evidence.

## Sample and evaluation

We used the [Evidence Inference collection](https://github.com/jayded/evidence-inference/tree/a661e8c14f973398380c8865cf2f27a535aaaf6d/annotations)
and the same three outcome templates as the [earlier review study](FULLTEXT_PROTOCOL.md).
The three statements describe an increase, decrease or no significant difference.
One matches the annotated outcome. The other two count as negative. The original
three-way verdict counts as positive only for Supported. This experiment tests
agreement with an outcome label. It does not evaluate the correctness of the
selected quotation, the quality of PDF extraction or natural citation errors.

| Use | Official split | Papers sampled | Eligible statements |
|---|---|---:|---:|
| DeBERTa training | train | 120 | 354 |
| Logistic stacking | validation | 50 | 144 |
| Probability calibration | validation | 30 | 90 |
| Final comparison | test | 50 | 150 |

Selection uses the first eligible prompt by numeric ID per article, stable
hash ordering, a 1,000-word minimum, distinct normalized titles, SciFact title
exclusions and exclusion of the previous 100 test IDs. We kept entire articles
together. Each prompt needs a single unanimous outcome among valid labels.
Training lost two papers and stacking lost two. The annotation CSV was already
cached. The code filters labels by stage and saves predictions before scoring
the test split. This is a public held-out evaluation. Pretraining overlap is unknown.

## Methods

1. The reference arm calls verify_claim in no-retry mode on full article text.
   For the other arms, BM25 and BGE retrieve up to ten chunks via reciprocal
   rank fusion. The hybrid control uses the first chunk. MiniLM reranks the
   same candidates and supplies one passage to the remaining arms. The
   two single-chunk controls isolate the ranking change from the switch away
   from the original sentence windows.
2. We fine-tuned the last encoder block, pooler and classification head of
   DeBERTa (7,680,771 trainable parameters). Training uses the retrieved chunk
   and article-level outcome, so supervision is weak at passage level.
   Cross-entropy compares contradiction and entailment logits with class weights
   1 and 2. We used three epochs, batch size four, AdamW at 0.00002, weight
   decay 0.01, gradient norm limit 1, seed 42 and 512 input tokens. Only the
   passage is truncated for the tuned arm. The frozen single-chunk controls
   use the same token budget and the original verdict thresholds.
3. Qwen2.5-1.5B-Instruct reads the selected chunk using the existing binary
   abstract prompt. Its vote compares next-token Yes and No logits. Qwen can
   read more of a long chunk than DeBERTa. Both receive the same source text.
4. Logistic regression combines frozen entailment and contradiction scores,
   the tuned logit difference and the Qwen logit difference. A second logistic
   fit on separate papers calibrates the stacked logit (Platt scaling).
   Both use C=1. No paper ID, direction code or gold label is a model feature.
5. At the preset 0.80 confidence cutoff, the review policy defers cases with
   lower confidence or a quantity warning. The local checks compare explicit
   quantities, common unit conversions, bounds and changes from one percentage
   to another. They cannot associate every number with its subject, infer
   direction from prose or validate a table. Passing these checks proves nothing
   about the rest of the claim. The threshold sweep is descriptive.

## Held-out results

The positive class contains 50 matching statements. The other 100 disagree
with the annotation. Always predicting negative gives 66.7% accuracy and zero
positive F1. The direction prior predicts support only for the most common
training outcome (no significant difference, 44 of 118 papers).

| Method | Accuracy | Precision | Recall | Positive F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Original no-retry | 58.7% | 40.9% | 54% | .466 | .564 |
| Direction prior | 53.3% | 30.0% | 30% | .300 | .475 |
| Frozen, first hybrid chunk | 68.0% | 53.1% | 34% | .415 | .597 |
| Frozen, first MiniLM chunk | 66.0% | 48.4% | 30% | .370 | .569 |
| Tuned DeBERTa on MiniLM chunk | 72.7% | 62.9% | 44% | .518 | .663 |
| Direct Qwen on MiniLM chunk | 66.7% | 50.0% | 50% | .500 | .625 |
| Logistic ensemble | 70.7% | 57.5% | 46% | .511 | .651 |
| Calibrated ensemble | 70.7% | 59.4% | 38% | .463 | .631 |

Tuned DeBERTa got 109 correct versus 88 for the original. The paired
accuracy difference was +14.0 percentage points (95% bootstrap interval
+4.7 to +23.3, resampling 50 papers 5,000 times, seed 42). This exploratory
comparison changes both passage selection and verification. Against the
frozen single-chunk MiniLM control the gain was 6.7 points. Reranking alone
lowered accuracy by 2 points. Multiple comparisons were unadjusted.

False support calls fell from 39 to 13 relative to the original. Missed
supports rose from 23 to 28. Calibration changed the Brier score from .1764
to .1747 (lower is better). At 0.80 confidence with quantity review, the
ensemble answered 46/150 cases and got 42 right. Only seven accepted cases
were positive, and the model caught three. The 0.90 and 0.95 subsets contain
only negatives. Five claims triggered quantity review. We have no independent
labels for whether those warnings were justified.

See the [metrics](results/ensemble.json) and [paired votes](results/ensemble_votes.csv).
The separate PDF smoke test on Attention Is All You Need retrieved the six-layer
encoder passage on page 3. Both models voted support. This example is outside
the benchmark.

## Reproduction

After [project setup](README.md#setup), run the following to recompute the
published metrics from the paired votes. This requires no model downloads.

~~~powershell
python run_ensemble.py replay
~~~

For a complete rerun, place the [SciFact files](SCIFACT_EVALUATION.md#reproduce)
under data/external/scifact/data for the title exclusion list. Run in order
from the repository root. The final report replaces the local benchmark JSON
and CSV. The intermediate documents and trained weights stay in the ignored
data/external/evidence_inference/ensemble directory.

~~~powershell
python -m citationguard.eval.cohorts
python -m citationguard.eval.ensemble retrieve
python -m citationguard.eval.ensemble train
python -m citationguard.eval.ensemble predict
python run_ensemble.py fit
python -m citationguard.eval.ensemble_baseline
python run_ensemble.py report
~~~

After training and fit, try one short claim on a text PDF.

~~~powershell
python run_ensemble.py pdf paper.pdf "The Transformer encoder consists of 6 identical layers."
~~~

The PDF command is a research demo. The probability calibration used scientific
outcome comparisons and may transfer poorly to computer science or other domains.
Inspect the quoted page. Use the regular dashboard for three-way verdicts.

Measured with PyTorch 2.5.1+cu124, Transformers 5.16.1, Sentence Transformers
6.0.1 and scikit-learn 1.9.0 on an RTX 4050. Snapshot prefixes were
5c38ec7c for BGE, 6f5cf0a2 for DeBERTa, 989aa798 for Qwen and 233902d2 for
MiniLM. Hardware, library versions and model revisions can affect predictions.
