# CitationGuard — research and engineering backlog

This file lists proposed next steps. They are not implemented or validated results, and the current project should be described using [README.md](README.md) and [PROGRESS.md](PROGRESS.md).

## Research methodology

1. **Create an external evaluation set.** Gather claims from papers outside the current five-paper corpus. Keep papers, claims, and threshold selection separate across training/development and held-out evaluation.
2. **Use a written annotation rubric.** Have at least two people independently label claims and evidence. Report agreement and adjudicate disagreements before using the labels.
3. **Evaluate retrieval separately.** Annotate gold evidence spans and report Recall@k and a ranking metric such as MRR or nDCG, alongside verdict accuracy and macro-F1.
4. **Use controlled comparisons.** Compare BM25-only, dense-only, hybrid retrieval, no retry, rule retry, and Qwen query rewriting using the same splits and evidence protocol.
5. **Report uncertainty and error types.** Current runs include a nominal row-wise Wilson interval for accuracy; add paper-cluster-aware intervals when enough independent papers are available, alongside per-class metrics and an error analysis. Keep paired significance tests and state the small-sample limitations.
6. **Measure Qwen's contribution as routing.** Evaluate rewrite validity, new-evidence yield, latency, and downstream verdict changes. Do not imply Qwen decides truth labels.
7. **Evaluate claim–evidence drift separately.** The dashboard currently exposes heuristic number, hedge-strengthening, and scope-expansion flags as human-review cues. Annotate these error types independently and report precision/recall and false alarms; do not treat the heuristic count as a calibrated score or let it silently change the NLI verdict.

## Engineering and release

1. Integrate Rust into the Python retrieval path only after parity checks show identical rankings on a fixed fixture; then report latency and memory measurements.
2. Evaluate the in-memory PDF upload workflow on scanned and mixed-layout documents, including how often pages are skipped.
3. Add a clean-clone workflow and automated checks after the setup and current evaluation commands are stable.
4. Choose a project license with the team and verify redistribution rights for all data and model dependencies before release.
5. Measure numbered citation extraction and source matching separately. Extend the current review workflow to author-year references.
