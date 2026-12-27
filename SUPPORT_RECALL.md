# Support recall on fresh full-text papers

The comparator is the [fine-tuned DeBERTa arm](ENSEMBLE.md), evaluated again
on the same articles as the new rules. The dashboard and the earlier ensemble
are unchanged. The experiment uses existing model weights.

## Results

All 75 papers qualified. Each method scored the same 75 matching and 150
nonmatching statements. The binary metrics count unconfirmed as negative.

| Method | TP | FP | FN | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tuned DeBERTa | 43 | 17 | 32 | 71.7% | 57.3% | .637 | 78.2% |
| Single claim with Qwen | 36 | 11 | 39 | 76.6% | 48.0% | .590 | 77.8% |
| Grouped DeBERTa | 51 | 24 | 24 | 68.0% | 68.0% | .680 | 78.7% |
| Grouped DeBERTa and Qwen | 55 | 15 | 20 | 78.6% | 73.3% | .759 | 84.4% |

The combined grouped rule recovered 12 more supports in total with two fewer
false support calls than the independent tuned baseline. It left five groups
unconfirmed. Relative to the baseline, recall increased 16.0 percentage points
(95% paired bootstrap interval +5.3 to +26.7). Precision increased 6.9 points
(interval −5.4 to +18.8). We resampled articles 5,000 times with seed 42.
The precision interval includes a possible loss. Comparisons are exploratory.
The grouped rule has additional information about the outcome structure.
Grouping alone increased recall at a precision cost. The single-claim
alternative lost recall, so we kept the existing default.

## Method

Each model reads the top MiniLM passage for each statement. D is the tuned
entailment logit minus contradiction, Q is Qwen's Yes logit minus No.

- Single claim: predict support if D + 0.3 Q is positive.
- Grouped control: choose the unique highest D among three outcomes.
- Contrast: rank by D + 0.5 Q and require a lead of at least 0.2 over the
  runner-up. If the lead is too small, leave all three unconfirmed. These
  cases remain in the denominator and cost a missed support.

The grouped rules assume one correct direction among a significant increase,
a significant decrease and no significant difference. Use them only for
that task. A study with insufficient information or multiple time points
can violate this assumption. Scores are model margins, not probabilities.

We explored weights and thresholds on the previous stacking and calibration
splits combined (78 eligible validation papers). The choices are exploratory.
[Code frozen before scoring](https://github.com/upadhyay74aman/Citation-Guard/commit/a688b40)
includes the decision rules and metric calculations. The public annotation
file was already cached. Only the report command joins fresh votes to labels.

The sample uses the official Evidence Inference test split, one prompt per
article, minimum 1,000 words and the earlier deterministic ordering. Sampling
excludes all 350 earlier full-text IDs, their normalized titles and SciFact
titles. Each paper supplies three templated statements. Scoring requires
unanimity among valid annotations. The positive label means the statement
matches the annotated outcome. This study does not establish performance on
arbitrary claims, independent quote quality, PDF parsing or unseen pretraining data.

## Reproduce

Run `python run_support.py replay` to check the [published paired votes](results/support_recall.json)
without downloading models. For new inference, follow [ensemble setup](ENSEMBLE.md#reproduction)
through the predict step, then run in order.

~~~powershell
python -m citationguard.eval.recall_sample
python run_support.py seal
python run_support.py report
~~~

For a local PDF after training, try either mode.

~~~powershell
python run_support.py pdf paper.pdf "The Transformer encoder consists of 6 identical layers."
python run_support.py outcome trial.pdf "intervention A" "control B" "response rate"
~~~

Replace the placeholders with the study's actual comparison. Review the
retrieved evidence and any number warnings before accepting a suggestion.
