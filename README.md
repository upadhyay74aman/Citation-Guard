# CitationGuard

CitationGuard checks whether a factual claim in a literature review is supported by the specific paper it cites. It returns a three-way verdict with the selected passage, page, and section so a reader can inspect the source.

This is a local research prototype, not a general-purpose fact checker. The current experiment covers five information-retrieval/NLP papers and an 80-claim pilot set that is partly synthetic. The dashboard also surfaces simple number, hedge, and scope mismatch flags for human review; these heuristic flags do not alter the model verdict or constitute a calibrated risk score.

## Current methodology

1. Extract PDF text while retaining page and section metadata.
2. Split text into chunks of about 300 whitespace tokens with 15% overlap.
3. Search only the paper named by the claim, using BM25 lexical retrieval and BGE-small-en-v1.5 dense retrieval. Fuse their rankings with reciprocal-rank fusion (RRF, `k=60`) and pass up to 10 candidates to the verifier.
4. Use the frozen DeBERTa MNLI/FEVER/ANLI checkpoint to score claim–evidence pairs for entailment and contradiction. Project-specific rules map those scores to Supported, Partially Supported, or Unsupported; a contradiction score of at least 0.99 prevents a Supported verdict.
5. Optionally use Qwen2.5-1.5B-Instruct to rewrite the search query only after a Partially Supported result, for at most two retries. Qwen does not assign the verdict.
6. Separately evaluate a Logistic Regression decision layer over frozen-model scores and other features. It does not fine-tune DeBERTa or Qwen.

The Rust crate implements standalone BM25 and RRF primitives. The Python application still performs retrieval and model inference; the Rust code is not yet integrated into the measured Python pipeline.

## Optional research experiments

**[Support recall on 75 additional full papers](SUPPORT_RECALL.md).** For
comparisons with three mutually exclusive outcomes, scoring the alternatives
together raised support recall from 57.3% to 73.3% and observed precision
from 71.7% to 78.6%. Precision remains uncertain. The single-claim variant
lost recall and stays experimental. Run `python run_support.py replay`.

**[Fine-tuned verifier and Qwen ensemble](ENSEMBLE.md).** On 150 outcome
statements from 50 new held-out papers, tuned DeBERTa achieved 72.7% binary
accuracy, the ensemble 70.7% and the original no-retry pipeline 58.7%.
Support recall fell from 54% to 44% with tuning. The experiment runs separately
from the dashboard. Run `python run_ensemble.py replay` to verify the scores.

**Full-paper contradiction review.** On 300 templated claims from 100
Evidence Inference test articles, the optional check raised recall from
17.0% to 83.5%. False alarms rose from 4 to 32 per 100 matching claims.
The dashboard keeps its original behavior. See the [locked protocol,
results and PDF command](FULLTEXT_PROTOCOL.md).

The [paired benchmark](RESEARCH_BENCHMARK.md) compares four approaches on
321 externally labelled SciFact claims across 234 abstracts. MiniLM reranking
raised first-sentence evidence hits from 53.1% to 70.8%. Direct Qwen achieved
76.7% binary accuracy on the complete abstracts, versus 69.1% for the frozen
DeBERTa judge. The conflict check flagged only 20 of 112 contradicting pairs.
These public training-split results are separate from the three-way PDF pilot.

Run `python run_research_benchmark.py` after the [dataset setup](SCIFACT_EVALUATION.md#reproduce).
To compare hybrid and reranked evidence from a local paper, use
`python compare_pdf.py paper.pdf "Your claim here."`. The dashboard and
standard verification commands keep their existing models and decision rules.

## Evidence retrieval study

On 209 annotated SciFact development pairs, the first three ranked sentences
contained a complete evidence set in 174 cases for BGE, 170 for hybrid ranking
and 158 for BM25. The paired interval for hybrid versus BGE includes zero.
This measures sentence retrieval inside cited abstracts. The dashboard shows
the comparison under Evaluation. See [study design and results](RETRIEVAL.md).

## Pilot results

| System | Strict accuracy | Macro-F1 |
|---|---:|---:|
| Hybrid retrieval, no retry | 71.3% | 0.648 |
| Rule-based query retry | 72.5% | 0.659 |
| Qwen query-rewrite retry | 73.8% | 0.670 |
| Logistic Regression, nested out-of-fold | 70.0% | 0.616 |

The evaluation set has 80 claims: 42 Supported, 9 Partially Supported, and 29 Unsupported. `claims.jsonl` is the initial 50-claim set, `claims_v2.jsonl` contains the 30 additions, and `claims_all.jsonl` is the combined 80-claim set used by default. The Arm C vs. Arm A exact McNemar test has `p=0.50` (two corrected claims, no regressions), so the observed difference is not statistically significant. The learned layer did not outperform the rule baseline in nested cross-validation.

These are exploratory pilot results, not an estimate of performance on arbitrary papers or naturally occurring student writing. Some claims are synthetic or controlled corruptions; thresholds were selected using this same 80-claim set; there is no independent external test set or reported inter-annotator agreement. Nested cross-validation evaluates Logistic Regression hyperparameter selection, but it does not remove the dependence introduced by choosing the rule thresholds on this same pilot set. NLI scores are model outputs, not calibrated probabilities of truth.

## Setup

Use Python 3.10 or newer. From PowerShell:

```powershell
cd "D:\NLP project"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first model-backed run needs internet access to download the pretrained BGE, DeBERTa, and Qwen weights. They are cached under `hf-cache/` by default and that directory is intentionally excluded from Git. To choose another cache directory, set `CITATIONGUARD_HF_HOME`. After all required models are cached, `CITATIONGUARD_OFFLINE=1` enables offline loading.

The source PDFs are not stored in this repository. Download the five papers listed below into `data/papers/` using the exact filenames. The project builds its SQLite index on the first run. Use `--rebuild` after replacing a PDF.

| Filename | Paper | Source |
|---|---|---|
| `bm25.pdf` | Robertson and Zaragoza, “The Probabilistic Relevance Framework: BM25 and Beyond” | [DOI](https://doi.org/10.1561/1500000019) |
| `rag.pdf` | Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks” | [arXiv PDF](https://arxiv.org/pdf/2005.11401) |
| `dpr.pdf` | Karpukhin et al., “Dense Passage Retrieval for Open-Domain Question Answering” | [arXiv PDF](https://arxiv.org/pdf/2004.04906) |
| `specter.pdf` | Cohan et al., “SPECTER: Document-level Representation Learning using Citation-informed Transformers” | [arXiv PDF](https://arxiv.org/pdf/2004.07180) |
| `colbert.pdf` | Khattab and Zaharia, “ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT” | [arXiv PDF](https://arxiv.org/pdf/2004.12832) |

## Run the project

Run the no-retry and rule-retry comparison on the labelled claims:

```powershell
python run_week1.py
```

Rebuild the PDF index and run those arms again:

```powershell
python run_week1.py --rebuild
```

Run the Qwen-assisted Arm C comparison using the cached Arm A/B predictions:

```powershell
python run_week3.py
```

Both comparison scripts accept `--claims PATH` and `--split train|dev|test|unassigned`.
For a held-out evaluation, first run Arms A/B and then Arm C on the same external
`test` split; Arm C checks claim IDs, papers, claim text, and labels before paired
comparisons. Fresh runs write a 95% Wilson interval for accuracy and metadata with
dataset/PDF/index hashes, cached model revisions, and fixed retrieval/threshold settings. Keep
test papers and labels unseen during threshold or prompt tuning. See
[DATASET_GROWTH.md](data/golden/DATASET_GROWTH.md) for the collection protocol.
New annotations should follow the [labeling rubric](data/golden/LABELING_RUBRIC.md).
The current Wilson interval treats claim rows as independent; claims from the
same paper may be correlated, so it is nominal rather than paper-cluster-adjusted.
The claim tool also supports blind second annotation, raw agreement/Cohen's kappa,
and third-person adjudication; the evaluation scripts can require adjudicated
human labels before running.

Train/evaluate the separate Logistic Regression layer with nested cross-validation:

```powershell
python train_verifier.py
```

Ask a claim directly (replace `rag` with `bm25`, `dpr`, `specter`, or `colbert`):

```powershell
python ask.py "RAG uses retrieved documents to support generation." rag
```

Start the local dashboard:

```powershell
python web_app.py
```

Open http://127.0.0.1:8765. You can start without the five pilot PDFs or a SQLite index.

1. Choose **Add a cited paper** and select a text-based English PDF (20 MiB, 200 pages, 1.5 million extracted characters maximum). Apply OCR first for scans. Check the extracted preview and page count. Pages without readable text can be skipped.
2. Type a factual claim and run the evidence check. The existing paragraph and Qwen modes also work with uploaded sources. No labels or retraining are needed.
3. For multiple sources, upload each cited paper first. Expand **Check numbered citations in a manuscript** and choose a draft PDF or paste an excerpt. Review the extracted sentences and choose each numbered source once. Grouped citations produce one check per source. Batch mode runs the baseline without Qwen.
4. Download the JSON report or export a blank review sheet for a separate reader. Reports contain excerpts and file fingerprints. A blank sheet omits predictions. Keep completed reviews separate until comparing labels. Dashboard uploads are temporary and are not automatically added to the adjudicated dataset.

The server keeps up to 12 uploaded sources in RAM, shared across local tabs through opaque source IDs. Remove a source to release its index. It expires after one hour of inactivity or server shutdown. Reloading the tab loses its handles. Each upload uses its own BM25 statistics and the same BGE, RRF and DeBERTa verification code. The original SQLite experiment is untouched.

Numeric cues compare literal quantities, selected units and statistical operators in the chosen passage. They cannot validate calculations, match table cells or prove significance. The numbered citation parser handles brackets such as [1, 3–5] and up to 250 checks. It may miss citations across pages, author-year references and complex layouts. Suggestions require at least four unique shared words of four or more English letters between a numbered entry and the PDF preview, with one clear leader. Confirm the identity manually. These features have no measured accuracy yet.

**Needs review** means the model found support or partial support but also retrieved a potentially conflicting passage. Compare the two excerpts. JSON reports retain the raw `verdict`, `needs_review` and `counterpassages` separately. Paragraph extraction rechecks up to two sentences with missing numeric values. Always compare extracted claims with the original paragraph.

Try [eight upload examples and a known failure](UPLOAD_DEMO.md) using a paper outside the pilot corpus.

Run the Rust unit tests:

```powershell
cargo test --manifest-path evidence_core\Cargo.toml
```

## Repository contents

- `citationguard/`: PDF ingestion, chunking, retrieval, verification, and evaluation code.
- `data/golden/`: the labelled pilot claims and dataset notes.
- `results/*_summary.json`: small aggregate metric summaries; per-claim result files are generated locally and ignored by Git.
- `evidence_core/`: standalone Rust ranking primitives.
- `revised_paper/`: current LaTeX paper source, bibliography, and figures.
- `site/`: dashboard frontend.

See [PIPELINE.md](PIPELINE.md) for component details and [PROGRESS.md](PROGRESS.md) for the current experimental status. Future ideas in [ROADMAP.md](ROADMAP.md) are proposals, not implemented features. No software license has been selected yet; agree on one with the team before inviting reuse.

The separate [SciFact external evaluation](SCIFACT_EVALUATION.md) checks the
frozen DeBERTa judge on a public, abstract-only benchmark. It is not comparable
to the local 80-claim, full-PDF pilot and does not evaluate retrieval or Qwen.
