# Checking a new source with CitationGuard

Download [Attention Is All You Need, Vaswani et al.](https://arxiv.org/pdf/1706.03762).
Run `python web_app.py`, open http://127.0.0.1:8765, and use **Add a cited paper**.
Keep Qwen retry off for this comparison. The tested PDF produced 15 text pages
and 27 chunks. Its SHA-256 was
`bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697`.

## Observed results

Paste each sentence separately. The page column identifies the passage to
inspect, including a conflicting passage where available.

| Claim | Raw verdict | Review in the PDF |
|---|---|---|
| The Transformer encoder consists of 6 identical layers. | Supported | p. 3, §3.1 |
| The Transformer encoder consists of 42 identical layers. | Unsupported | p. 3, §3.1 gives six layers |
| The authors trained their models on 8 NVIDIA P100 GPUs. | Supported | p. 7, §5.2 |
| The authors trained their models on 64 NVIDIA P100 GPUs. | Unsupported | p. 7, §5.2 gives eight GPUs |
| The authors used the Adam optimizer. | Supported | p. 7, §5.3 |
| The Transformer uses recurrence instead of attention. | Supported **(incorrect)** | **Needs review**. Page 2, §1 explicitly rules out recurrence |
| The base models were trained for 100,000 steps. | Supported | p. 7, §5.2 |
| The Transformer achieved 28.4 BLEU on the WMT 2014 English-to-German translation task. | Supported | p. 8, §6.1 for the big model |

Seven of the eight raw verdicts agreed with a reading of the source. These
hand-picked cases guided debugging. They cannot estimate accuracy on unseen
papers and are excluded from the pilot metrics.

## What the warning means

For the recurrence claim, the highest entailment score (0.9175) came from a
description of autoregressive decoding. That passage does not establish
recurrence. A second passage on the same page directly addresses the claim
and scored 0.9990 for contradiction. The dashboard displays both.

The review heuristic looks for a contradiction score of at least 0.90,
at least two shared terms, and coverage of at least two thirds of the
claim's distinct nonnumeric content terms. It also checks capitalized terms
after the first word to reduce confusion between named tasks. This can
miss paraphrases and flag unrelated passages. The scores remain paired with
their own passages. The model thresholds and raw verdict are unchanged.

For an unsupported claim the highest entailment candidate can still be
irrelevant. In both incorrect numeric examples above, expand the candidate
details to compare that passage with the more useful conflicting evidence.

## Other checks

- In paragraph mode, paste the Adam sentence followed by the training-step
  sentence. Both were extracted and linked to page 7 in the final run.
- With the original RAG index available, paste the following into the numbered
  citation checker and map [1] to the upload and [2] to RAG.

  > The authors used the Adam optimizer [1]. RAG uses retrieved documents to support generation [2].

  The two reports cited page 7 of the upload and page 2 of RAG. The blind
  review download omitted verdicts. Removing the upload made its ID unusable.
- Run `python -m unittest discover -s tests -v` for offline regression tests.
  These use fixtures and do not download the paper or rerun model inference.
