# Comparing evidence ranking, contradiction alerts and direct Qwen verification

[Aggregate results](results/research_benchmark.json) · [Experiment runner](run_research_benchmark.py) · [SciFact](https://github.com/allenai/scifact)

The largest ranking gain was in the first sentence a reader sees. MiniLM moved
a gold evidence sentence to first place in 70.8% of pairs, compared with
53.1% for hybrid retrieval. The effect on final verdicts was smaller.
The conflict detector produced few false alarms, but missed 92 of 112 contradictions.

## Sample and task

We used external annotations from the public SciFact **training split** as
evaluation data. We excluded an entire claim if any cited paper occurred in
the earlier SciFact development study or if its normalized claim text appeared
in development. We retained all remaining cited pairs with an explicit support
or contradiction annotation. Pairs without annotations were excluded, including
15 additional citations associated with the retained claims.

- 321 distinct claims, 234 biomedical abstracts and 356 claim–paper pairs
- 244 supporting pairs and 112 contradicting pairs
- One vote per pair. A claim with several annotated papers contributes several votes.
- Models received the claim and source text. Labels and gold evidence indices
  were reserved for evaluation. We did no model fitting or threshold tuning.

This is a public benchmark with prior exposure possible in pretrained models.
Paper separation from the earlier development study does not establish a blind
test. The results cover neither full PDF extraction nor unrelated domains.
The pilot's 80 claims, three-way labels and Qwen query retries remain separate.

## Does reranking find better evidence?

We embedded each abstract sentence with BGE-small-en-v1.5 and ranked it against
the prefixed claim. BM25 uses the project tokenizer with corpus statistics across
the unique included abstracts. Both rankings are restricted to the cited abstract.
Reciprocal rank fusion uses k = 60. The optional
[MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)
scores each claim jointly with each of the first ten candidates, or all if fewer.
We sort by descending logit, breaking ties by the hybrid rank.

| Sentence ranking | Gold sentence first | Complete evidence within three |
|---|---:|---:|
| BM25 + BGE | 189/356 (53.1%) | 305/356 (85.7%) |
| Hybrid and MiniLM | 252/356 (70.8%) | 310/356 (87.1%) |

Completeness requires all sentences of at least one annotated rationale. MiniLM
gained 17 complete cases and lost 12. The change of +1.4 percentage points
has an exploratory 95% interval of −1.6 to +4.5 points. A gain in completeness
remains uncertain.

## Which approach identified support?

| Input and model | Correct | Binary accuracy | Macro-F1 | Partial outputs |
|---|---:|---:|---:|---:|
| Majority baseline, always support | 244 | 68.5% | 0.407 | — |
| Full abstract, DeBERTa | 246 | 69.1% | 0.683 | 25 |
| Full abstract, direct Qwen | 273 | 76.7% | 0.755 | — |
| Three hybrid sentences, DeBERTa | 198 | 55.6% | 0.556 | 28 |
| Three reranked sentences, DeBERTa | 204 | 57.3% | 0.573 | 26 |

The positive class is support. Only a Supported verdict counts as positive.
A partial verdict therefore counts as a miss on supported claims and a correct
negative on contradicted claims. Correct negatives do not imply the model found
the contradiction.

The full-abstract DeBERTa arm uses the existing judge's single and adjacent
sentence windows across the abstract. The ranking arms pass the first three
sentences separately to the same judge. They cannot combine adjacent sentences
across candidates. Compare the two ranking arms with each other. Their difference
from the full-abstract arm also reflects window construction and context.

For the LLM-only baseline, Qwen2.5-1.5B-Instruct receives the complete abstract
and claim directly. The larger next-token logit for Yes or No determines the
answer, with ties going to No. The [exact prompt](citationguard/eval/benchmark.py)
contains no examples, retrieved rankings, NLI output or gold labels.
This baseline evaluates one prompt and a binary decision. In the application
Qwen continues to extract claims or rewrite queries.

- Reranked versus hybrid accuracy gained six cases and lost zero, +1.7 points
  (95% interval +0.6 to +3.1).
- Direct Qwen versus full-abstract DeBERTa gained 65 and lost 38, +7.6 points
  (95% interval +1.9 to +13.3).

Intervals use 5,000 paired percentile bootstrap draws of claim IDs, seed 42,
keeping all pairs for each drawn claim. Reused papers can still induce dependence.
The intervals are exploratory and unadjusted for multiple comparisons.

## Can the existing conflict check catch contradicting abstracts?

We evaluated the unchanged full-abstract review heuristic against the
CONTRADICT label. This measures whether the cited source contradicts the
claim. SciFact does not provide a gold label for two mutually inconsistent
passages inside one paper.

| Signal | True positives | False positives | Misses | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Potentially conflicting passage | 20 | 4 | 92 | 83.3% | 17.9% | 0.294 |
| Needs review badge | 5 | 1 | 107 | 83.3% | 4.5% | 0.085 |

The badge suppresses alerts when the verdict is already Unsupported. Of the 20
correctly flagged pairs, 17 quotes contained the exact text of every sentence in
at least one gold rationale. Exact containment can miss spacing differences or
match repeated text. Only 24 pairs triggered the passage flag, so the precision
estimate is uncertain. Review unflagged passages too.

## Reproduce

Follow the [project setup](README.md#setup) and [SciFact download steps](SCIFACT_EVALUATION.md#reproduce).
Use the supplied archive's claims_train.jsonl, claims_dev.jsonl and corpus.jsonl.
The first run needs network access to download any missing model weights.

```powershell
python -m unittest discover -s tests -v
python run_research_benchmark.py --smoke
python run_research_benchmark.py
```

The smoke run checks eight pairs and writes only under the ignored
`data/external/scifact/results/` directory. The complete run writes the aggregate
report under `results/` and the per-pair log in the ignored directory. The report
records dataset hashes, model information, thresholds and software versions.
The experiment uses CUDA when available and falls back to CPU.

## Try reranking a PDF separately

Download [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) and
save it as `attention.pdf` in the project folder. Run the following with your
virtual environment active.

```powershell
python compare_pdf.py attention.pdf "The Transformer encoder consists of 6 identical layers."
```

This optional command retrieves the usual hybrid PDF chunks, reranks up to ten
and compares the top three before and after. It uses an in-memory index.
The candidate unit here is a PDF chunk, unlike the abstract sentence experiment.
In our check both rankings selected page 3. This example checks the integration
and contributes no observations to the benchmark.
