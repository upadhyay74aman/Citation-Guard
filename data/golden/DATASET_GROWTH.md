# Growing the claim dataset responsibly

The original `claims_all.jsonl` is the 80-claim pilot set. Keep it unchanged so
its historical results remain reproducible. Follow
[LABELING_RUBRIC.md](LABELING_RUBRIC.md) and add new claims with traceable
evidence to `claims_human.jsonl`:

```powershell
python manage_claims.py add
```

For each row, record one checkable claim, its source paper, a passage or a
documented full-paper search, PDF page/section, label rationale, annotator, and
split. A claim is **partially** supported when evidence supports only a material
part of it. Use **unsupported** only after checking the cited paper; failure to
retrieve evidence in the top results alone is not proof that the paper does not
support the claim.

To build a stronger evaluation, collect a second label independently. The
`review` command displays the claim and paper but hides the first label and
evidence. Run `agreement` to calculate raw agreement and Cohen's kappa; then a
third person reviews both annotations and records the adjudicated label:

```powershell
python manage_claims.py review data/golden/claims_human.jsonl h0001
python manage_claims.py agreement data/golden/claims_human.jsonl
python manage_claims.py adjudicate data/golden/claims_human.jsonl h0001
```

Repeat review and adjudication for each claim. Evaluation uses `gold_final`
when present and preserves both original labels for auditing.

Validate and inspect class balance before using the new set:

```powershell
python manage_claims.py validate data/golden/claims_human.jsonl --human --ready-for-eval --split test
python manage_claims.py summary data/golden/claims_human.jsonl
```

Use the development papers for any threshold or prompt decisions. Do not use
the held-out paper split to make those decisions:

```powershell
python run_week1.py --claims data/golden/claims_human.jsonl --split dev --require-adjudicated
```

For a meaningful external evaluation, collect claims from papers outside the
current five-paper pilot corpus. Have reviewers record the exact supporting
passage (or a documented full-paper search for unsupported claims), and freeze
the paper list, labels, and split before running the systems. Keep every claim
from an unseen paper in `test`; do not change thresholds, retrieval settings,
or prompts after inspecting test results. A `test` label alone does not make a
set independent if it reuses pilot papers or was used to tune the system.

Run Arms A and B first, then Arm C on exactly the same held-out rows:

```powershell
python run_week1.py --claims data/golden/claims_human.jsonl --split test --require-adjudicated
python run_week3.py --claims data/golden/claims_human.jsonl --split test --require-adjudicated
```

The Qwen script requires matching Arm A/B outputs and verifies that all three
arms contain the same claim IDs, papers, claim text, and labels before paired
tests. Summary JSON records dataset, source PDF, and built-index hashes; cached
model revisions; and fixed pipeline settings. Accuracy includes a 95% Wilson confidence interval;
this nominal interval treats claims as independent. Since claims from one paper
may be correlated, do not interpret it as paper-cluster-adjusted uncertainty;
with enough held-out papers, add a cluster bootstrap over papers. Report the
interval and sample size with that limitation.
Predictions remain local and ignored by Git because they contain source evidence.
