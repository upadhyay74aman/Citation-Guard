# CitationGuard claim-labeling rubric

Use this guide before collecting or reviewing evaluation claims. Apply labels
to the claim's meaning in the cited paper, not to whether a search system found
the right passage.

## Labels

- **Supported:** The cited paper directly supports every material part of the
  claim. Check named entities, quantities, comparisons, conditions, and scope.
- **Partially supported:** The paper supports a material part, but another
  material part is missing, overstated, or outside the paper's stated scope.
  Use this for compound claims when one important subclaim is supported and
  another is not.
- **Unsupported:** The claim conflicts with the cited paper, attributes a result
  the paper does not report, or remains unsupported after a documented search
  of the full paper. A missing top-ranked passage by itself is not enough.

Do not use **Partially supported** as a generic uncertainty label. If the paper
does not discuss the claim and a full-text search finds no supporting evidence,
use **Unsupported** and describe the search. If the paper is unreadable or the
claim cannot be interpreted, pause annotation and record the issue instead of
guessing.

## Annotation procedure

1. Read the full factual claim and identify its material components.
2. Open the cited paper, verify its identity, and search the full text. Use the
   evidence passage, surrounding context, tables, figures, and appendices where
   relevant.
3. Record the exact passage, PDF viewer page number, section, and a short
   rationale. For an unsupported claim, record the search terms/sections checked
   and whether the paper contradicts the claim or simply does not establish it.
4. Label each claim independently before seeing another annotator's label,
   evidence, or rationale. Use `manage_claims.py review` for the second pass.
5. Calculate raw agreement and Cohen's kappa. A third person reviews both
   annotations and the paper, records `gold_final`, and explains disagreements.
6. Assign splits by **paper**, not randomly by claim. Keep every claim from a
   held-out paper in `test`. Freeze labels, thresholds, prompts, and settings
   before running the test evaluation; do not tune after viewing test results.

## Interpretation

The adjudicated label is the evaluation target. Keep both independent labels
and their evidence for auditability. Report the number of papers and claims,
label counts, raw agreement, Cohen's kappa, and adjudication procedure. Agreement
is a measure of annotation consistency; it does not by itself prove that labels
are correct. A small number of papers limits paper-level generalization even if
the claim count is large.
