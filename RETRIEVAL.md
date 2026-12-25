# Can a reviewer find the evidence in three sentences?

We compared four ways of ranking sentences in the same cited abstract. Three
sentences represent a small reading budget. The production pipeline still
retrieves up to ten PDF chunks and passes windows to DeBERTa.

| Ranking | Hit@1 | Hit@3 | Recall@3 | Complete evidence@3 | MRR |
|---|---:|---:|---:|---:|---:|
| Source order | 5.7% | 26.3% | 18.8% | 22.0% | 0.262 |
| BM25 | 48.3% | 78.9% | 63.6% | 75.6% | 0.653 |
| BGE | 53.6% | 86.6% | 70.4% | 83.3% | 0.709 |
| BM25 + BGE, reciprocal rank fusion | 52.2% | 84.7% | 66.9% | 81.3% | 0.695 |

## What counts as evidence

The [SciFact](https://github.com/allenai/scifact) public development split has
340 cited pairs. We excluded 131 without sentence annotations. The remaining
209 pairs cover 188 claims and 182 abstracts, with 138 supporting and 71
contradicting pairs. Each pair receives equal weight.

Hit@k requires any annotated sentence. Recall@3 measures the fraction of
distinct annotated sentences retrieved per pair. MRR averages reciprocal
rank of the first annotated sentence. Complete evidence@3 requires all
sentences of at least one alternative rationale. For example, if either
sentences {2, 5} together or sentence {7} alone justify the label,
retrieving only sentence 2 earns a hit but fails completeness.

## Paired analysis

On completeness, fusion gained 15 cases and lost 3 against BM25, a difference
of +5.74 percentage points (95% interval +1.90 to +9.87). Against BGE it gained
5 and lost 9, a difference of -1.91 points (95% interval -5.50 to +1.51).
The data leave the relative advantage over BGE uncertain.

We used 5,000 paired percentile bootstrap draws of claim IDs with replacement
(seed 42), preserving each claim's cited pairs. Repeated papers across claims
can still induce dependence. Intervals are exploratory and unadjusted for
multiple comparisons. Excluding the two pairs with at most three candidate
sentences gave completeness of 83.1% for BGE and 81.2% for fusion.

## Reproduce

Extract the SciFact archive as described in [the setup guide](SCIFACT_EVALUATION.md#reproduce).
Run `python run_retrieval_study.py` from the repository root. The runner writes
[aggregate results](results/retrieval_summary.json) and a local
`results/retrieval_pairs.jsonl` with IDs and per-method metrics.

BM25 uses the project tokenizer and computes corpus statistics across 2,575
sentences in all 283 cited abstracts. BGE uses normalized embeddings, the
project query prefix and cosine ranking. Each ranking is restricted to the
cited abstract. Fusion uses the production RRF function with k=60. Ties in
this study follow sentence order. No model fitting or verdict scoring occurs.
These results cannot establish full-PDF performance, performance on claims
without annotations, or accuracy on an unseen test set.
