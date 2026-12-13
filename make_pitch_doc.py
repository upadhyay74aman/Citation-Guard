"""make_pitch_doc.py — builds CitationGuard_Pitch.docx (the presentation handout).

Run:  .venv/Scripts/python -X utf8 make_pitch_doc.py
Output: D:\\NLP project\\CitationGuard_Pitch.docx
Export to PDF: open in Word -> File -> Save As -> PDF
"""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc = Document()

# ---- base styles ----
normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)

for name, size, color in [("Title", 30, "1A1A1A"), ("Heading 1", 17, "B42625"),
                          ("Heading 2", 13, "1A1A1A")]:
    st = doc.styles[name]
    st.font.name = "Calibri"
    st.font.size = Pt(size)
    st.font.color.rgb = RGBColor.from_string(color)
    if name.startswith("Heading"):
        st.font.bold = True


def para(text, bold=False, italic=False, size=11, color=None,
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
        if isinstance(it, tuple):  # (bold lead, rest)
            r = p.add_run(it[0])
            r.bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def mono_block(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.name = "Consolas"
    r.font.size = Pt(8.5)
    p.paragraph_format.space_after = Pt(10)


def table(headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(9.5)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ================= TITLE PAGE =================
doc.add_paragraph()
para("CitationGuard", bold=True, size=40, color="B42625",
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
para("Does the paper actually say that?", italic=True, size=18,
     color="6E6B64", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=18)
para("Retrieval-augmented verification of literature-review claims — "
     "against the papers they cite", size=12,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=30)
para("Student research project · NLP Semester Project · Week 3 of 8",
     size=11, color="6E6B64", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
para("Everything runs locally. No model is fine-tuned. Every verdict "
     "traces to a page in a PDF.", italic=True, size=10, color="6E6B64",
     align=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_page_break()

# ================= 1. THE PROBLEM =================
doc.add_heading("1. The problem we solve", level=1)
para("Students and researchers routinely cite papers in ways the papers "
     "don't support:")
bullets([
    ("Overstated scope — ", "\u201cconsistently outperforms\u201d when the paper "
     "shows it wins on 2 of 4 datasets."),
    ("Swapped numbers or entities — ", "the 70B result attributed to the 13B model."),
    ("Strengthened hedges — ", "\u201cmay improve\u201d becomes \u201cimproves\u201d."),
    ("Wrong attribution — ", "a claim cited to a paper that never makes it."),
])
para("Checking this by hand means re-reading every cited paper. Existing "
     "tools don't help: LLM chatbots generate answers (hallucination risk, "
     "no traceable evidence), and plagiarism checkers only detect copying, "
     "not misrepresentation.", space_after=10)
para("What's missing is a tool that answers one question with evidence: "
     "does the cited paper actually support this sentence?", bold=True)

# ================= 2. THE IDEA =================
doc.add_heading("2. The idea", level=1)
para("CitationGuard takes a claim from a literature review — for example "
     "\u201cRAG's retriever is based on DPR\u201d — plus the paper it cites, and "
     "returns a three-way verdict:")
table(["Verdict", "Meaning", "Example outcome"], [
    ["SUPPORTED", "A passage in the cited paper entails the claim",
     "\u201cDPR dual-encoder…\u201d (RAG paper, p. 6)"],
    ["PARTIALLY SUPPORTED", "Direction is right; a hedge, scope, or number "
     "is stronger than the paper allows",
     "wins on 2 of 4 datasets, not \u201call\u201d"],
    ["UNSUPPORTED", "Nothing in the cited paper entails the claim",
     "paper reports reduction, not elimination"],
])
para("Every verdict ships with the paper, page number, section, and the "
     "verbatim evidence passage — so a human can check the machine's work "
     "in seconds.", space_after=10)
para("Architecture in one picture:", bold=True)
mono_block(
    "PDF papers \u2500\u2500\u25ba extract (PyMuPDF, column-aware)\n"
    "           \u2500\u2500\u25ba chunk (~300 tokens, page + section tracked)\n"
    "           \u2500\u2500\u25ba embed & store (bge-small \u2500\u25ba SQLite; BM25 index alongside)\n"
    "                          \u2502\n"
    "claim \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u25ba hybrid retrieval (dense + BM25, rank fusion,\n"
    "              restricted to the CITED paper only)\n"
    "           \u2500\u2500\u25ba NLI judge (DeBERTa-v3) scores P(entailment)\n"
    "           \u2500\u2500\u25ba verdict: \u22650.60 supported \u00b7 0.35\u20130.60 partially \u00b7 <0.35 unsupported\n"
    "           \u2500\u2500\u25ba [weak evidence?] \u2500\u25ba LLM router rewrites the query \u2500\u25ba search again")

# ================= 3. WHAT WE ADDED EXTRA =================
doc.add_heading("3. What we added beyond a standard RAG pipeline", level=1)
para("A textbook RAG system retrieves and generates. CitationGuard is a "
     "verification system — the differences are the research contribution:")
bullets([
    ("Retrieval restricted to the cited paper. ",
     "Standard RAG searches the whole corpus; we prove or refute the "
     "citation itself, so any evidence from a different paper is leakage."),
    ("A fact-verification model owns the label — not a chatbot. ",
     "A DeBERTa-v3 model trained on MNLI+FEVER+ANLI scores entailment. "
     "No LLM ever produces a verdict, so no LLM hallucination can become "
     "an official answer."),
    ("Column-aware PDF extraction. ",
     "Academic PDFs are two-column; naive extraction interleaves columns "
     "and destroys sentences. We detect columns at block level, normalise "
     "Unicode (\u201cSp\u00e4rck\u201d \u2192 \u201cSparck\u201d), and strip running headers/footers."),
    ("Compound-claim decomposition. ",
     "\u201cX and Y\u201d claims are split, each half verified against its own "
     "evidence, verdicts merged weakest-link — a claim is only as true as "
     "its weakest part."),
    ("Contradiction-gated verdicts. ",
     "High entailment is not enough: if any retrieved passage refutes the "
     "claim with near-certainty, the verdict is capped. The gate threshold "
     "was calibrated against the golden set (a looser gate destroyed "
     "accuracy — we measured it)."),
    ("An agentic retry loop with a symmetric stopping rule (Week 3, core "
     "contribution). ",
     "When the judge is uncertain, a small local LLM (Qwen 1.5B) reads the "
     "claim and weak evidence, rewrites the search query, and the paper is "
     "searched again. The LLM only routes — it changes what evidence the "
     "judge sees, never the label."),
    ("A negative result we turned into a finding. ",
     "Our first agent stopped when the verdict became \u201csupported\u201d. That "
     "rule manufactured false positives on genuinely unsupported claims "
     "(accuracy fell 0.713 \u2192 0.637). The fix — retry only while uncertain, "
     "never past a clean first answer — made the agent the best arm. "
     "Lesson: how an agentic loop stops matters more than how it searches."),
    ("Honest evaluation methodology. ",
     "80 hand-labelled claims including controlled corruptions (negation, "
     "entity-swap, number-swap, hedge-strengthening); three-way arm "
     "comparison with McNemar's significance test; negative results "
     "reported, not hidden."),
])

# ================= 4. EVERYTHING USED =================
doc.add_heading("4. Everything used", level=1)
doc.add_heading("Models (all frozen — zero training, pure RAG)", level=2)
table(["Role", "Model", "Why"], [
    ["Embedding", "BAAI/bge-small-en-v1.5 (33M)",
     "strong sentence embeddings, runs on a laptop GPU"],
    ["Judge", "MoritzLaurer/deberta-v3-base-mnli-fever-anli",
     "trained specifically for fact verification / entailment"],
    ["Router", "Qwen/Qwen2.5-1.5B-Instruct",
     "small instruction-following LLM for query rewriting, local"],
])
doc.add_heading("Software", level=2)
table(["Component", "Tool"], [
    ["PDF extraction", "PyMuPDF (column-aware reading order)"],
    ["Dense retrieval", "sentence-transformers + SQLite (embeddings on disk)"],
    ["Keyword retrieval", "rank-bm25 (BM25Okapi)"],
    ["Fusion", "reciprocal-rank fusion (RRF, k=60)"],
    ["Neural models", "Hugging Face transformers + PyTorch (CUDA)"],
    ["Evaluation", "scikit-learn (macro-F1, confusion) + scipy (McNemar exact test)"],
    ["Corpus store", "SQLite — chunks with page, section, verbatim text"],
    ["Landing page", "single-file HTML/CSS/JS (no framework)"],
])
doc.add_heading("Data", level=2)
bullets([
    "Corpus: 5 canonical IR/NLP papers — Robertson's BM25 review, RAG "
    "(Lewis et al., 2020), DPR (Karpukhin et al., 2020), SPECTER (Cohan "
    "et al., 2020), ColBERT (Khattab & Zaharia, 2020) — ~244 evidence chunks.",
    "Golden set: 80 hand-labelled claims (42 supported / 9 partially / "
    "29 unsupported), each supported claim grounded in a passage verified "
    "directly from the PDF.",
    "Hardware: everything runs on one local GPU — no API calls, no cloud, "
    "no data leaves the machine.",
])

# ================= 5. RESULTS =================
doc.add_heading("5. Measured results (n = 80 claims)", level=1)
table(["Metric", "A: no retry", "B: rule retry", "C: agent retry (v1 stop)",
       "C: agent retry (symmetric stop)"], [
    ["3-way accuracy", "0.713", "0.725", "0.637", "0.750"],
    ["Lenient accuracy", "0.850", "0.850", "0.800", "0.850"],
    ["Macro-F1", "0.648", "0.659", "0.572", "0.681"],
    ["False \u201csupported\u201d on unsupported claims", "4", "4", "10", "4"],
])
para("Progress across the project: strict accuracy 0.480 (Week-1 pilot, "
     "n=50) \u2192 0.680 (same 50 after extraction + decomposition fixes) "
     "\u2192 0.750 (all 80, agentic arm). Differences between arms are not "
     "statistically significant at n=80 (McNemar p=0.75 A vs C) — which is "
     "itself reported honestly, and why the golden set grows to ~300 "
     "claims next.", space_after=10)
para("The headline result is qualitative: the retry loop with a "
     "confirmation-seeking stop rule actively harmed accuracy; with a "
     "symmetric stop rule it is the best arm with zero false upgrades. "
     "Stopping rules for agentic verification loops are an underexplored "
     "design choice.", bold=True)

# ================= 6. DEMO =================
doc.add_heading("6. Live demo plan (VS Code)", level=1)
mono_block(
    "Terminal 1 (the demo):   .venv\\Scripts\\python -X utf8 ask.py\n"
    "  > BM25 uses term frequency saturation | bm25\n"
    "  \u2192 top-10 chunks, entailment + contradiction score per chunk, verdict\n"
    "\n"
    "Terminal 2 (the experiment, if asked):\n"
    "  .venv\\Scripts\\python -X utf8 run_week3.py\n"
    "  \u2192 three-arm comparison + McNemar, ~2 min on GPU\n"
    "\n"
    "Browser: site\\index.html \u2014 the scroll-story landing page")
bullets([
    "Show a supported claim, then an unsupported one (entity-swap) — point "
    "at the entailment score difference.",
    "Open the evidence passage in the actual PDF at the cited page — the "
    "human-check step is the point of the tool.",
    "Walk the four stages on the landing page (extraction \u2192 retrieval "
    "\u2192 judge \u2192 agentic retry).",
])

# ================= 7. ROADMAP =================
doc.add_heading("7. Roadmap", level=1)
bullets([
    "Weeks 4\u20135: golden set \u2192 ~300 claims over 10\u201315 papers (statistical "
    "power); integrate decomposition into the agent arm for a clean "
    "A-vs-C comparison.",
    "Weeks 5\u20136: Gradio dashboard — upload PDFs, paste a paragraph, get a "
    "claim-by-claim report; report export.",
    "Weeks 7\u20138: research write-up — three-arm comparison, the "
    "stopping-rule finding, honest limitations.",
])

# ================= 8. LIMITATIONS =================
doc.add_heading("8. Honest limitations", level=1)
bullets([
    "n=80 is small; McNemar needs more discordant pairs for significance.",
    "The frozen judge over-entails on irrelevant-but-topical passages "
    "(4 remaining false positives) — characterised, not yet solved.",
    "Verdict thresholds (0.60 / 0.35) are hand-calibrated, not learned.",
    "Claims must be pre-segmented; automatic paragraph \u2192 claim extraction "
    "is future work.",
    "The agent arm currently skips compound-claim decomposition (documented "
    "confound; fix scheduled).",
])

doc.save(r"D:\NLP project\CitationGuard_Pitch.docx")
print("wrote D:\\NLP project\\CitationGuard_Pitch.docx")
