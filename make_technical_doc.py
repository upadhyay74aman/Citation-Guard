"""make_technical_doc.py — builds CitationGuard_Technical.docx: every formula,
every parameter, every model choice, every measured result.

Run:  .venv/Scripts/python -X utf8 make_technical_doc.py
"""
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc = Document()
normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(10.5)
for name, size, color in [("Title", 28, "1A1A1A"), ("Heading 1", 16, "B42625"),
                          ("Heading 2", 12.5, "1A1A1A")]:
    st = doc.styles[name]
    st.font.name = "Calibri"
    st.font.size = Pt(size)
    st.font.color.rgb = RGBColor.from_string(color)
    if name.startswith("Heading"):
        st.font.bold = True


def para(text, bold=False, italic=False, size=10.5, color=None,
         align=None, space_after=6):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    r.font.size = Pt(size)
    if color:
        r.font.color.rgb = RGBColor.from_string(color)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            r = p.add_run(it[0]); r.bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def mono_block(text, size=9):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.name = "Consolas"
    r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(10)


def table(headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(9)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ================= TITLE =================
para("CitationGuard", bold=True, size=36, color="B42625",
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
para("The complete technical reference", italic=True, size=16,
     color="6E6B64", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=16)
para("Every formula, every parameter, every model choice, every measured "
     "result — nothing left out.", size=11,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=20)
para("Pure RAG claim verification · 5 papers · 244 chunks · 80 labelled "
     "claims · 3 experimental arms · all models frozen (zero training)",
     size=10, color="6E6B64", align=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_page_break()

# ================= 1. PIPELINE =================
doc.add_heading("1. The pipeline and its notation", level=1)
para("A claim c (one sentence from a literature review) is checked against "
     "exactly one paper. That paper has been split into chunks "
     "d\u2081, d\u2082, \u2026, d\u2098 (m \u2248 49 per paper). The system runs four stages:")
mono_block(
    "claim c\n"
    "  \u2502  1. HYBRID RETRIEVAL   dense (bge cosine) + lexical (BM25), fused by RRF\n"
    "  \u2502                       -> top-k = 10 chunks, cited paper only\n"
    "  \u2502  2. NLI JUDGING        DeBERTa scores each chunk: P(entail), P(contra)\n"
    "  \u2502  3. VERDICT RULE       E = max entailment, C = max contradiction\n"
    "  \u2502                       gate + thresholds -> 3-way verdict\n"
    "  \u2502  4. AGENTIC RETRY      if verdict == 'partially' (uncertain):\n"
    "  \u250a                        Qwen rewrites the query, back to step 1\n"
    "  \u25bc                       (max 2 retries, symmetric stop rule)")
para("Notation used throughout: q = search query; D = one chunk; N = number "
     "of chunks in the corpus; E = max entailment over evidence; C = max "
     "contradiction over evidence.", space_after=10)

# ================= 2. MATH =================
doc.add_heading("2. The mathematics, stage by stage", level=1)

doc.add_heading("2.1 Dense retrieval — embeddings and cosine similarity",
                level=2)
para("The query and every chunk are mapped to 384-dimensional vectors by "
     "bge-small-en-v1.5. Vectors are L2-normalised (length 1), so cosine "
     "similarity reduces to a dot product \u2014 one matrix multiply for the "
     "whole paper:")
mono_block(
    "sim(q, D) = cos(q, D) = (q \u00b7 D) / (\u2016q\u2016 \u00b7 \u2016D\u2016)   =  q \u00b7 D   (normalised)")
para("Because queries and documents play different roles, the query is "
     "prefixed with the instruction the model was trained with: "
     "\u201cRepresent this sentence for searching relevant passages: \u201d. "
     "Skipping this prefix measurably degrades bge retrieval \u2014 it is part "
     "of the model contract, not a stylistic choice.")

doc.add_heading("2.2 Lexical retrieval — BM25", level=2)
para("BM25 (Robertson & Zaragoza, \u201cThe Probabilistic Relevance Framework: "
     "BM25 and Beyond\u201d) scores a chunk D for query terms q\u2081\u2026q\u2099:")
mono_block(
    "score(D, q) = \u03a3\u1d62  IDF(q\u1d62) \u00b7 f(q\u1d62, D) \u00b7 (k\u2081 + 1)\n"
    "                   \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\n"
    "                   f(q\u1d62, D) + k\u2081 \u00b7 (1 \u2212 b + b \u00b7 |D|/avgdl)\n"
    "\n"
    "IDF(q\u1d62) = ln( (N \u2212 n(q\u1d62) + 0.5) / (n(q\u1d62) + 0.5) + 1 )")
bullets([
    ("f(q\u1d62, D) ", "= term frequency of query term i in the chunk."),
    ("|D|/avgdl ", "= chunk length relative to the average \u2014 long chunks "
     "are penalised."),
    ("k\u2081 = 1.5 ", "caps term-frequency saturation: after a few mentions, "
     "more mentions of the same word stop helping (returns diminish)."),
    ("b = 0.75 ", "is the length-normalisation strength: 0 = no length "
     "penalty, 1 = full penalty."),
    ("n(q\u1d62) ", "= number of chunks containing the term; rare technical "
     "terms (e.g. \u201cBM25\u201d) get high IDF, stopwords get almost none. "
     "rank_bm25 additionally floors negative IDFs (terms in more than half "
     "the chunks) at 0.75 \u00d7 average IDF."),
])
para("Why BM25 alongside dense search: dense retrieval recognises paraphrase "
     "(\u201cre-ranking\u201d \u2248 \u201ccross-encoder scoring\u201d) but misses exact "
     "rare tokens (model names, numbers like \u201cNQ\u201d); BM25 is the exact "
     "opposite. The two failure modes barely overlap.")

doc.add_heading("2.3 Fusing the two rankings — reciprocal rank fusion", level=2)
para("Dense and BM25 produce different score scales (cosine \u2208 [\u22121, 1]; "
     "BM25 \u2208 [0, \u221e)), so they cannot be summed. RRF (Cormack et al. 2009) "
     "fuses on RANK only \u2014 scale-free and parameter-light:")
mono_block(
    "RRF(D) = \u03a3\u1d63\u2208{dense, bm25}  1 / (k + rank\u1d63(D) + 1)      k = 60")
para("A chunk ranked 1st by both lists gets 2/61 \u2248 0.0328; a chunk ranked "
     "1st once and 5th once gets 1/61 + 1/65 \u2248 0.0318. The constant k = 60 "
     "dampens the difference between top ranks, preventing one ranker from "
     "dominating. The top k = 10 chunks by RRF score are passed to the judge.")

doc.add_heading("2.4 The judge — NLI and softmax", level=2)
para("Natural Language Inference: given a PREMISE and a HYPOTHESIS, "
     "classify entailment / neutral / contradiction. Here the premise is an "
     "evidence chunk (the paper's own words) and the hypothesis is the "
     "claim. The DeBERTa-v3 classifier outputs 3 logits \u2113 = (\u2113\u2091, "
     "\u2113\u2099, \u2113\u2092), converted to probabilities by softmax:")
mono_block(
    "P(class j | evidence, claim) = exp(\u2113\u2c7c) / \u03a3\u2096 exp(\u2113\u2096),  j \u2208 {entail, neutral, contra}")
para("Input order matters: tokenizer(evidence, claim, max_length=512, "
     "truncation). We verified the direction empirically on canonical "
     "entailing/refuting pairs before trusting it.")

doc.add_heading("2.5 Evidence aggregation — max pooling with a contradiction "
                "gate", level=2)
para("Following the SciFact convention, support and refutation are pooled "
     "separately over the k evidence chunks:")
mono_block(
    "E = max\u1d62 P(entail | d\u1d62, c)        (best supporting evidence)\n"
    "C = max\u1d62 P(contra | d\u1d62, c)        (strongest refutation found)")
para("The verdict is a piecewise rule on (E, C):")
mono_block(
    "verdict(E, C) =\n"
    "  if C \u2265 0.99:  'partially'    if E \u2265 0.60   else 'unsupported'\n"
    "                 \u2502  the contradiction GATE: a near-certain refuting\n"
    "                 \u2502  passage anywhere caps the verdict\n"
    "  elif E \u2265 0.60: 'supported'\n"
    "  elif E \u2265 0.35: 'partially'   (also the RETRY band)\n"
    "  else:           'unsupported'")
para("Why max and not mean: a single passage that proves the claim is "
     "sufficient \u2014 ten irrelevant chunks must not dilute it. Why the gate: "
     "E alone over-passes when a clean-but-irrelevant chunk spuriously "
     "entails; a near-certain contradiction anywhere is strong evidence the "
     "claim misreads the paper.")

doc.add_heading("2.6 Compound claims — decomposition and weakest-link merge",
                level=2)
para("\u201cX is A and Y is B\u201d states two facts that usually live in different "
     "passages; no single chunk entails the conjunction. The claim is split "
     "into subclaims s\u2081\u2026s\u209c, each verified independently (own retrieval + "
     "judgement \u2192 own E\u2c7c), then merged:")
mono_block(
    "E(final) = min\u2c7c E(s\u2c7c)        verdict(final) = verdict of the weakest subclaim")
para("A conjunction is only as supported as its least-supported conjunct "
     "\u2014 the logical rule for AND. The splitter is deliberately "
     "conservative: it only splits when both sides pass grammatical guards "
     "(\u2265 3 words, subject-like first word, contains a finite verb, no "
     "appositives), max 4 subclaims. Every guard fails CLOSED: an uncertain "
     "claim returns unsplit, because a wrong split produces unanswerable "
     "fragments \u2014 strictly worse than no split.")

doc.add_heading("2.7 The three arms", level=2)
table(["Arm", "Retry rule", "Query used for retry"], [
    ["A \u2014 baseline", "none", "\u2014"],
    ["B \u2014 rule retry", "if 0.35 \u2264 E < 0.60, retry once",
     "claim with stopwords stripped (content words only), k = 20, only "
     "unseen chunks judged; keep max score"],
    ["C \u2014 agent retry", "while verdict == 'partially', max 2 steps",
     "Qwen-1.5B reads (claim, best evidence) and writes a new 10\u201325-word "
     "query; greedy decoding (do_sample=False), max 48 new tokens; invalid "
     "output degrades to the original claim"],
])
para("Arm C's stop rule is symmetric: retry while UNCERTAIN, never past a "
     "clean first verdict. The first version retried until \u201csupported\u201d "
     "and actively harmed accuracy (see \u00a74.4) \u2014 every extra retry is "
     "another chance for a spurious entailment on an unsupported claim.")

# ================= 3. METRICS MATH =================
doc.add_heading("3. Evaluation mathematics", level=1)
doc.add_heading("3.1 Accuracies", level=2)
mono_block(
    "strict accuracy  = (1/n) \u03a3\u1d62 1[pred\u1d62 = gold\u1d62]                     (n = 80)\n"
    "lenient accuracy = (1/n) \u03a3\u1d62 1[pred\u1d62 = gold\u1d62  OR  (pred\u1d62 = 'partially'\n"
    "                                   AND gold\u1d62 \u2208 {'supported','unsupported'})]")
para("Lenient accuracy answers the user's actual question \u2014 \u201cdid it flag "
     "a problem?\u201d \u2014 because calling a fully-supported claim "
     "\u201cpartially\u201d is a minor cost, while calling an unsupported claim "
     "\u201csupported\u201d is the failure that matters.")

doc.add_heading("3.2 Confusion matrix", level=2)
para("A 3\u00d73 table, rows = gold label, columns = prediction. The diagonal "
     "is correct; the off-diagonal cells name the failure modes (e.g. row "
     "'unsupported', col 'supported' = false reassurance \u2014 the most "
     "dangerous cell in this application).")

doc.add_heading("3.3 Macro-F1", level=2)
para("Per class, precision = TP/(TP+FP) and recall = TP/(TP+FN) from the "
     "one-vs-rest binarisation of the confusion matrix; F1 is their "
     "harmonic mean:")
mono_block(
    "F1(class) = 2 \u00b7 P \u00b7 R / (P + R)\n"
    "macro-F1  = (1/3) \u03a3 F1(class)   over {supported, partially, unsupported}")
para("Macro (unweighted) average, NOT accuracy-weighted micro-F1: the "
     "golden set is imbalanced (42 / 9 / 29), so micro-F1 would mirror the "
     "majority class and hide performance on the 9 partially-supported "
     "claims. Macro-F1 forces every class to count equally \u2014 it is the "
     "harshest and most honest single number here.")

doc.add_heading("3.4 Flag detection (binary)", level=2)
para("Collapsing to \u201cis this claim fully supported or not?\u201d: flag = "
     "verdict \u2208 {partially, unsupported}. Then standard binary "
     "precision / recall / F1 over the 80 claims.")

doc.add_heading("3.5 McNemar's exact test (paired significance)", level=2)
para("Two arms run on the SAME 80 claims, so their errors are paired \u2014 "
     "an unpaired test would waste that structure. Only the DISCORDANT "
     "pairs carry information:")
mono_block(
    "b = #{claims: A wrong, B right}      c = #{claims: A right, B wrong}\n"
    "\n"
    "H\u2080: arms are equally good  =>  b ~ Binomial(b + c, 0.5)\n"
    "\n"
    "p = min(1, 2 \u00b7 P(X \u2264 min(b, c))),   X ~ Bin(b + c, 0.5)")
para("Intuition: if the arms were equally good, the wins should split "
     "50/50 between them; a lopsided split is evidence one is better. The "
     "exact binomial form is used (not the \u03c7\u00b2 approximation) because the "
     "discordant count is small. n = 80 gives little power \u2014 hence the "
     "roadmap's 300-claim target.")

# ================= 4. RESULTS =================
doc.add_heading("4. Every measured result", level=1)

doc.add_heading("4.1 Week-1 pilot (n = 50, first pipeline)", level=2)
table(["Metric", "Arm A", "Arm B"], [
    ["3-way accuracy", "0.480", "0.500"],
    ["Lenient accuracy", "0.800", "0.800"],
    ["Flag-detection recall", "1.000", "1.000"],
    ["False \u201csupported\u201d on unsupported claims", "0", "0"],
    ["McNemar A vs B", "p = 1.0 (1 discordant pair)", ""],
])
para("Error analysis drove the fixes: retrieval misses (gold passage ranked "
     "9\u201339, outside top-k), compound claims scored low as units, and "
     "extraction artifacts from two-column PDFs.")

doc.add_heading("4.2 After the Week-2 fixes (same 50 claims, apples-to-"
                "apples)", level=2)
table(["Metric", "Week 1", "After fixes"], [
    ["3-way accuracy (Arm A)", "0.480", "0.680  (+20 points)"],
    ["Lenient accuracy", "0.800", "0.820"],
])
para("The three fixes: column-aware extraction, compound-claim "
     "decomposition, golden-set expansion 50 \u2192 80 (new claims grounded "
     "directly in the PDFs).")

doc.add_heading("4.3 Final three-arm comparison (n = 80)", level=2)
table(["Metric", "A: no retry", "B: rule retry",
       "C v1: agent, \u201cretry to supported\u201d", "C v2: agent, symmetric stop"], [
    ["3-way accuracy", "0.713", "0.725", "0.637", "0.750"],
    ["Lenient accuracy", "0.850", "0.850", "0.800", "0.850"],
    ["Macro-F1", "0.648", "0.659", "0.572", "0.681"],
    ["Flag-detection F1", "0.786", "0.795", "0.685", "0.815"],
    ["False \u201csupported\u201d on unsupported", "4", "4", "10", "4"],
    ["McNemar vs A", "\u2014", "p = 1.0 (1/0)", "p = 0.359 (4/10)",
     "p = 0.75 (4/1)"],
])
para("Confusion matrices (rows = gold, cols = predicted "
     "[supported, partially, unsupported]):", space_after=4)
table(["Arm", "gold supported", "gold partially", "gold unsupported"], [
    ["A", "[29, 9, 4]", "[1, 5, 3]", "[4, 2, 23]"],
    ["B", "[30, 8, 4]", "[1, 5, 3]", "[4, 2, 23]"],
    ["C v2", "[32, 6, 4]", "[1, 5, 3]", "[4, 2, 23]"],
])
para("Arm A errors by claim type: natural 18, negation 2, entity-swap 2, "
     "wrong-source 1.")

doc.add_heading("4.4 The Week-3 finding: the stop rule experiment", level=2)
para("Arm C v1 stopped when the verdict became \u201csupported\u201d "
     "(confirmation-seeking). Result: accuracy FELL 0.713 \u2192 0.637. Trace "
     "analysis: all 10 newly-broken claims were genuinely UNSUPPORTED "
     "claims the agent retried into spurious entailments (e.g. 0.31 \u2192 "
     "0.92 on a claim the paper never makes); the 4 it fixed were genuinely "
     "supported all along. The symmetric rule (retry only while "
     "\u201cpartially\u201d) removed all 10 false positives and kept the fixes:")
bullets([
    "15 claims entered the retry band; the router upgraded 2 to genuine "
    "\u201csupported\u201d (0.35 \u2192 0.65 and 0.52 \u2192 0.90) and harmed 0.",
    "Documented confound: 2 further gains and 1 loss trace to the agent "
    "pipeline skipping decomposition, not to the router.",
    "Conclusion: in agentic verification, HOW THE LOOP STOPS matters more "
    "than how it searches.",
])

doc.add_heading("4.5 Threshold calibration (measured, not guessed)", level=2)
table(["Knob", "Value tried", "Measured effect", "Final"], [
    ["TOP_K", "5 \u2192 10", "+2 pts accuracy (gold passages sat at ranks 6\u201310)", "10"],
    ["TH_CONTRADICT", "0.50", "strict accuracy 0.713 \u2192 0.487: 17 genuine "
     "claims downgraded (unrelated chunks read as contradictions)", "0.99"],
    ["TH_CONTRADICT", "0.99", "catches 1 direct refutation at zero cost", "0.99"],
    ["Agent stop rule", "retry \u2192 supported", "0.713 \u2192 0.637 (10 false "
     "positives manufactured)", "retry \u2194 partial"],
    ["E/C separation", "same-chunk C", "fails too (0.08 on a false positive)", "max-C, gated 0.99"],
])

# ================= 5. MODEL CHOICES =================
doc.add_heading("5. Why each model \u2014 and why not the alternatives", level=1)

doc.add_heading("5.1 Embedder: BAAI/bge-small-en-v1.5 (33M params)", level=2)
bullets([
    ("Why: ", "top-tier retrieval quality for its size on the MTEB "
     "retrieval benchmark; 384-dim vectors are cheap to store and compare; "
     "supports the asymmetric query/passage prefix; fully local and free."),
    ("Why not all-MiniLM-L6-v2: ", "the previous-generation default \u2014 "
     "clearly weaker on retrieval benchmarks; bge-v1.5 was trained "
     "specifically with retrieval-style fine-tuning."),
    ("Why not bge-base/large: ", "better, but unnecessary \u2014 each search "
     "covers ONE paper (~49 chunks), an easy retrieval problem; the smaller "
     "model leaves GPU memory for the judge and router."),
    ("Why not OpenAI embeddings: ", "API dependency, cost per call, and "
     "text would leave the machine \u2014 against the project's local-only "
     "design."),
])

doc.add_heading("5.2 Judge: MoritzLaurer/deberta-v3-base-mnli-fever-anli "
                "(~190M)", level=2)
bullets([
    ("Why: ", "DeBERTa-v3-base backbone fine-tuned on MNLI + FEVER-NLI + "
     "ANLI \u2014 crucially FEVER is a FACT-VERIFICATION dataset, so the model "
     "has literally been trained to judge evidence\u2192claim relations, not "
     "just sentence pairs. ANLI adds adversarial robustness. Dedicated "
     "3-way classification head with calibrated-ish softmax; deterministic; "
     "~0.5 GB in memory."),
    ("Why not a vanilla MNLI model (e.g. roberta-large-mnli): ", "trained "
     "only on generic sentence-pair entailment; no fact-verification "
     "training; measurably worse on FEVER-style evidence."),
    ("Why not GPT/LLM-as-judge: ", "violates the project's central design "
     "invariant \u2014 the label would come from a generative model that can "
     "hallucinate, be prompt-sensitive, and is non-deterministic; plus API "
     "cost and data-privacy. The NLI model gives a probability we can "
     "threshold, calibrate, and audit."),
    ("Why not the DeBERTa-large variant: ", "better numbers on leaderboards "
     "but ~3\u00d7 memory; the base version already leaves headroom on a "
     "laptop GPU alongside the router."),
])

doc.add_heading("5.3 Router: Qwen/Qwen2.5-1.5B-Instruct", level=2)
bullets([
    ("Why: ", "best instruction-following quality near the 1.5B scale "
     "(chat-template aware, reliable single-query output); bf16 \u2248 3 GB "
     "VRAM, so embedder + judge + router coexist on one consumer/T4 GPU; "
     "fully local; small enough that its role stays honestly narrow "
     "(routing, never labelling)."),
    ("Why not a 7B model: ", "better rewriting, but does not fit "
     "comfortably alongside the other two models under a 16 GB T4 budget, "
     "and slower per retry \u2014 the retry loop multiplies generation cost."),
    ("Why not an API LLM: ", "offline/local requirement again, plus "
     "determinism: greedy local decoding makes the experiment "
     "reproducible."),
    ("Why not a smaller/base (non-instruct) model: ", "base models "
     "continue the prompt instead of answering it; the router's output "
     "contract (one valid query line) needs instruction tuning \u2014 and the "
     "code still validates output with a regex and degrades to the "
     "original claim when the contract is broken."),
])

doc.add_heading("5.4 Why frozen models (no fine-tuning anywhere)", level=2)
bullets([
    "The 80-claim golden set would overfit any tuned weights instantly.",
    "Frozen models make results reproducible and attributable \u2014 a verdict "
    "change can only come from the pipeline, never from drifted weights.",
    "Zero training cost: the whole project runs on one free Kaggle T4 or a "
    "laptop GPU.",
    "It isolates the research question: does ARCHITECTURE (retrieval, "
    "aggregation, retry policy) matter, holding models fixed?",
])

# ================= 6. FULL PARAMETER TABLE =================
doc.add_heading("6. The complete parameter list", level=1)
doc.add_heading("6.1 Set in config.py", level=2)
table(["Parameter", "Value", "Meaning"], [
    ["EMBED_MODEL", "bge-small-en-v1.5", "dense retriever (frozen)"],
    ["NLI_MODEL", "deberta-v3-base-mnli-fever-anli", "judge (frozen)"],
    ["ROUTER_MODEL", "Qwen2.5-1.5B-Instruct", "query rewriter (frozen)"],
    ["MAX_AGENT_STEPS", "2", "max query rewrites per claim"],
    ["QUERY_PREFIX", "\u201cRepresent this sentence\u2026\u201d",
     "bge asymmetric-retrieval query instruction"],
    ["CHUNK_TOKENS", "300", "target chunk length (whitespace tokens)"],
    ["CHUNK_OVERLAP", "0.15", "fraction of tokens carried into next chunk"],
    ["MIN_CHUNK_TOKENS", "80", "shorter pages stay whole"],
    ["TOP_K", "10", "evidence chunks judged per pass"],
    ["RRF_K", "60", "reciprocal-rank fusion constant"],
    ["TH_SUPPORTED", "0.60", "E \u2265 this \u2192 supported"],
    ["TH_PARTIAL", "0.35", "E \u2265 this \u2192 partially (retry band)"],
    ["TH_CONTRADICT", "0.99", "C \u2265 this caps verdict at partially"],
])
doc.add_heading("6.2 Set in code (with defaults from libraries)", level=2)
table(["Parameter", "Value", "Where"], [
    ["BM25 k\u2081", "1.5", "rank_bm25 default; term-frequency saturation"],
    ["BM25 b", "0.75", "rank_bm25 default; length normalisation"],
    ["BM25 \u03b5", "0.75", "negative-IDF floor (\u00d7 average IDF)"],
    ["Judge max_length", "512 tokens", "tokenizer truncation for premise+hypothesis"],
    ["Router decoding", "greedy (do_sample=False)", "deterministic, reproducible"],
    ["Router max_new_tokens", "48", "one query is 10\u201325 words"],
    ["Router input truncation", "2048 tokens", "prompt budget"],
    ["Arm B retry k", "20 (= 2 \u00d7 TOP_K)", "wider second pass, unseen chunks only"],
    ["Decomposition MAX_SUBCLAIMS", "4", "never emit more subclaims"],
    ["Decomposition MIN_WORDS", "3", "minimum independent-clause length"],
    ["Decomposition MAX_ITEM_WORDS", "6", "list items longer than this are not simple NPs"],
    ["Embedding dtype", "float32, L2-normalised", "stored in SQLite as blobs"],
    ["Router dtype", "bfloat16", "halves VRAM, no quality loss for routing"],
])

# ================= 7. DATA =================
doc.add_heading("7. The data", level=1)
table(["Paper", "Role in corpus"], [
    ["Robertson \u2014 The Probabilistic Relevance Framework: BM25 and Beyond",
     "the BM25 source"],
    ["Lewis et al. 2020 \u2014 RAG (arXiv 2005.11401)", "retrieval-augmented generation"],
    ["Karpukhin et al. 2020 \u2014 DPR (arXiv 2004.04906)", "dense passage retrieval"],
    ["Cohan et al. 2020 \u2014 SPECTER (arXiv 2004.07180)", "document embeddings"],
    ["Khattab & Zaharia 2020 \u2014 ColBERT (arXiv 2004.12832)", "late interaction retrieval"],
])
para("~244 chunks total. Golden set: 80 hand-labelled claims \u2014 42 "
     "supported, 9 partially supported, 29 unsupported. Unsupported claims "
     "are either natural misreadings or CONTROLLED corruptions of supported "
     "claims: negation, entity-swap, number-swap, overgeneralisation, "
     "hedge-strengthening, wrong-source. Every supported claim was grounded "
     "by locating its supporting passage in the actual PDF.", space_after=10)

# ================= 8. LIMITATIONS =================
doc.add_heading("8. Limitations (stated plainly)", level=1)
bullets([
    "n = 80: arm differences are not statistically significant (McNemar "
    "p = 0.75 best case); the golden set must grow to ~300.",
    "4 false \u201csupported\u201d remain \u2014 genuine NLI over-entailment on "
    "topical-but-irrelevant passages; characterised (E/C distributions), "
    "not solved.",
    "Verdict thresholds are hand-calibrated, not learned.",
    "The agent arm skips decomposition (documented confound).",
    "Claims must be pre-segmented; automatic paragraph \u2192 claim splitting "
    "is future work.",
])

# ================= 9. REFERENCES =================
doc.add_heading("9. References", level=1)
bullets([
    "Robertson & Zaragoza (2009). The Probabilistic Relevance Framework: "
    "BM25 and Beyond.",
    "Cormack, Clarke & Buettcher (2009). Reciprocal Rank Fusion "
    "outperforms Condorcet and individual Rank Learning Methods.",
    "Lewis et al. (2020). Retrieval-Augmented Generation for "
    "Knowledge-Intensive NLP Tasks. arXiv:2005.11401.",
    "Karpukhin et al. (2020). Dense Passage Retrieval. arXiv:2004.04906.",
    "Cohan et al. (2020). SPECTER: Document-level Representation Learning. "
    "arXiv:2004.07180.",
    "Khattab & Zaharia (2020). ColBERT. arXiv:2004.12832.",
    "Thorne et al. (2018). FEVER: a Large-scale Dataset for Fact "
    "Extraction and VERification.",
    "Wadden et al. (2020). Fact or Fiction: Verifying Scientific Claims "
    "(SciFact).",
    "Nie, Welleck et al. (2020). ANLI: Adversarial Natural Language "
    "Inference.",
    "McNemar (1947). Note on the sampling error of the difference between "
    "correlated proportions.",
])

doc.save(r"D:\NLP project\CitationGuard_Technical.docx")
print("wrote D:\\NLP project\\CitationGuard_Technical.docx")
