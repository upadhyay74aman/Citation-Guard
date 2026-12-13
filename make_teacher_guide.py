"""Build the teacher-facing CitationGuard presentation guide as a PDF.

Run: .venv/Scripts/python.exe make_teacher_guide.py
Output: output/pdf/CitationGuard_Teacher_Guide.pdf
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate, Frame, KeepTogether, NextPageTemplate, PageBreak,
    PageTemplate, Paragraph, Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "pdf" / "CitationGuard_Teacher_Guide.pdf"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

INK = colors.HexColor("#202820")
GREEN = colors.HexColor("#245B45")
PALE = colors.HexColor("#EEF3ED")
MUTED = colors.HexColor("#657064")
LINE = colors.HexColor("#DDE3DA")
AMBER = colors.HexColor("#8C641F")
AMBER_BG = colors.HexColor("#FBF4E6")
RED = colors.HexColor("#984733")
RED_BG = colors.HexColor("#F9ECE7")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="CGTitle", fontName="Times-Bold", fontSize=34, leading=38,
    textColor=INK, alignment=TA_CENTER, spaceAfter=9,
))
styles.add(ParagraphStyle(
    name="CGSubTitle", fontName="Times-Roman", fontSize=17, leading=22,
    textColor=GREEN, alignment=TA_CENTER, spaceAfter=8,
))
styles.add(ParagraphStyle(
    name="CGDeck", fontName="Helvetica", fontSize=11, leading=16,
    textColor=MUTED, alignment=TA_CENTER, spaceAfter=5,
))
styles.add(ParagraphStyle(
    name="CGH1", fontName="Times-Bold", fontSize=21, leading=25,
    textColor=INK, spaceBefore=2, spaceAfter=9, keepWithNext=True,
))
styles.add(ParagraphStyle(
    name="CGH2", fontName="Helvetica-Bold", fontSize=11.5, leading=15,
    textColor=GREEN, spaceBefore=8, spaceAfter=4, keepWithNext=True,
))
styles.add(ParagraphStyle(
    name="CGBody", fontName="Helvetica", fontSize=9.3, leading=13.6,
    textColor=INK, spaceAfter=6,
))
styles.add(ParagraphStyle(
    name="CGSmall", fontName="Helvetica", fontSize=8, leading=11,
    textColor=MUTED, spaceAfter=4,
))
styles.add(ParagraphStyle(
    name="CGBullet", fontName="Helvetica", fontSize=9, leading=12.5,
    textColor=INK, leftIndent=13, firstLineIndent=-8, spaceAfter=3,
))
styles.add(ParagraphStyle(
    name="CGCell", fontName="Helvetica", fontSize=7.8, leading=10.3,
    textColor=INK,
))
styles.add(ParagraphStyle(
    name="CGCellHead", fontName="Helvetica-Bold", fontSize=8, leading=10,
    textColor=colors.white,
))
styles.add(ParagraphStyle(
    name="CGCallout", fontName="Helvetica", fontSize=9.2, leading=13.5,
    textColor=GREEN, spaceAfter=0,
))
styles.add(ParagraphStyle(
    name="CGCode", fontName="Courier", fontSize=8, leading=12,
    textColor=INK,
))


def P(text, style="CGBody"):
    return Paragraph(text, styles[style])


def bullets(items):
    return [P("-  " + item, "CGBullet") for item in items]


def callout(text, bg=PALE, border=GREEN):
    box = Table([[P(text, "CGCallout")]], colWidths=[168 * mm])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX", (0, 0), (-1, -1), 0.6, border),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return box


def table(headers, rows, widths, font=7.8):
    data = [[P(str(v), "CGCellHead") for v in headers]]
    data.extend([[P(str(v), "CGCell") for v in row] for row in rows])
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), GREEN),
        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F8F5")]),
    ]))
    return t


def draw_cover(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(colors.HexColor("#F6F5F1"))
    canvas.rect(0, 0, w, h, fill=1, stroke=0)
    canvas.setFillColor(GREEN)
    canvas.rect(0, h - 13 * mm, w, 13 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#DDE9DE"))
    canvas.circle(w / 2, h * 0.80, 49 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.roundRect(w / 2 - 22 * mm, h * 0.80 - 27 * mm, 44 * mm, 54 * mm,
                     3 * mm, fill=1, stroke=0)
    canvas.setStrokeColor(GREEN)
    canvas.setLineWidth(1.2)
    for y, width in [(h*.80+13*mm, 29*mm), (h*.80+4*mm, 25*mm),
                     (h*.80-5*mm, 31*mm), (h*.80-14*mm, 19*mm)]:
        canvas.line(w/2-14*mm, y, w/2-14*mm+width, y)
    canvas.setFillColor(GREEN)
    canvas.roundRect(w / 2 + 10 * mm, h * .80 - 17 * mm, 21 * mm, 9 * mm,
                     2 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.setFont("Courier-Bold", 6.5)
    canvas.drawCentredString(w/2+20.5*mm, h*.80-14*mm, "EVIDENCE")
    canvas.restoreState()


def draw_body(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(.5)
    canvas.line(21 * mm, h - 14 * mm, w - 21 * mm, h - 14 * mm)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(21 * mm, h - 11 * mm, "CITATIONGUARD  /  PROJECT PRESENTATION GUIDE")
    canvas.line(21 * mm, 14 * mm, w - 21 * mm, 14 * mm)
    canvas.drawString(21 * mm, 9 * mm, "KIET Group of Institutions  |  CSE-AI")
    canvas.drawRightString(w - 21 * mm, 9 * mm, f"{doc.page}")
    canvas.restoreState()


class GuideDocTemplate(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4,
                         leftMargin=21*mm, rightMargin=21*mm,
                         topMargin=22*mm, bottomMargin=20*mm,
                         title="CitationGuard - Teacher Presentation Guide",
                         author="CitationGuard Student Team")
        cover_frame = Frame(20*mm, 18*mm, A4[0]-40*mm, A4[1]-36*mm,
                            id="cover", leftPadding=0, rightPadding=0,
                            topPadding=0, bottomPadding=0)
        body_frame = Frame(21*mm, 20*mm, A4[0]-42*mm, A4[1]-42*mm,
                           id="body", leftPadding=0, rightPadding=0,
                           topPadding=0, bottomPadding=0)
        self.addPageTemplates([
            PageTemplate(id="Cover", frames=cover_frame, onPage=draw_cover),
            PageTemplate(id="Body", frames=body_frame, onPage=draw_body),
        ])


story = [Spacer(1, 91*mm),
         P("CitationGuard", "CGTitle"),
         P("An evidence-first claim checker for literature reviews", "CGSubTitle"),
         Spacer(1, 3*mm),
         P("Teacher presentation guide - project workflow, models, training, results, and demo", "CGDeck"),
         Spacer(1, 11*mm),
         P("Aman Upadhyay  |  Akul Sharma  |  Aman Singh Yadav  |  Alok Verma  |  Akash", "CGDeck"),
         P("Mentor: Umang Kant", "CGDeck"),
         Spacer(1, 3*mm),
         P("Department of Computer Science and Artificial Intelligence<br/>KIET Group of Institutions", "CGDeck"),
         Spacer(1, 19*mm),
         P("Prepared to help the team explain what is built today, what the scores mean, and what remains to be tested.", "CGDeck"),
         NextPageTemplate("Body"), PageBreak()]

# 1. Quick pitch
story += [P("1. The project in plain language", "CGH1"),
          P("The problem", "CGH2"),
          P("A literature review may attach a citation to a sentence that overstates, misquotes, or misattributes what the cited paper actually says. Manually checking every citation means finding the right passage and comparing its meaning with the review claim."),
          P("The solution", "CGH2"),
          callout("CitationGuard takes one claim and the paper it cites, searches that paper for evidence, compares the claim with the best retrieved passage, and returns Supported, Partially Supported, or Unsupported with the paper page and section."),
          Spacer(1, 4*mm),
          P("A 30-second explanation", "CGH2"),
          callout("\"Our project checks whether a literature-review statement is supported by the specific paper cited for it. It combines keyword and semantic search to find passages, uses a pretrained natural-language-inference model to compare each passage with the claim, and shows the evidence and page alongside a three-way verdict. We tested three retrieval strategies on 80 labelled claims. The Qwen retry version scored highest, but the difference was not statistically significant, so we present it as a promising prototype rather than a proven improvement.\"", bg=colors.HexColor("#F4F6F1"), border=LINE),
          Spacer(1, 4*mm),
          P("What it does not claim", "CGH2")]
story += bullets([
    "It does not establish that a claim is universally true; it estimates support from the selected source paper.",
    "It is not a plagiarism detector, a general chatbot, or a replacement for reading the cited paper.",
    "It does not search all five papers for every claim. The user names the source, and retrieval is restricted to that source.",
    "It is a local research prototype over five indexed PDFs; uploading arbitrary PDFs is not yet implemented.",
])
story += [PageBreak()]

# 2. Workflow
story += [P("2. End-to-end workflow", "CGH1"),
          P("The evidence collection is prepared once. At query time, one claim follows the retrieval and verification path below."),
          table(["Stage", "What happens", "Why it matters"], [
              ["1 - Prepare papers", "PyMuPDF extracts text. The project cleans it and creates page- and section-aware chunks, about 300 tokens each with 15% overlap.", "The source location stays attached to evidence."],
              ["2 - Search source", "BM25 ranks exact terms; BGE-small-en-v1.5 ranks semantic similarity. Reciprocal Rank Fusion merges the rankings; only the named paper is searched.", "Keyword and meaning-based retrieval complement each other without borrowing evidence from another source."],
              ["3 - Compare evidence", "DeBERTa scores retrieved evidence as premise and the user claim as hypothesis, producing entailment and contradiction scores.", "The verifier compares meaning rather than just word overlap."],
              ["4 - Decide and explain", "Thresholds map the best evidence to a three-way label. The interface displays the selected quote, page, section, scores, and optional query trace.", "A teacher or student can inspect the basis for the result."],
              ["Optional - Retry", "When the first result is Partially Supported, Qwen can rewrite the search query up to two times. DeBERTa still assigns the verdict.", "The LLM changes what is searched, not the answer label."],
          ], [27*mm, 78*mm, 52*mm]),
          Spacer(1, 5*mm),
          P("Quick visual", "CGH2"),
          callout("Claim + named source  ->  BM25 + BGE retrieval  ->  RRF top-10 passages  ->  DeBERTa entailment/contradiction  ->  thresholded verdict  ->  page-linked evidence", bg=colors.HexColor("#F4F6F1"), border=LINE),
          Spacer(1, 4*mm),
          P("For a compound claim, the current verifier can split it into subclaims and merge them with a weakest-link rule: the overall statement cannot receive a stronger verdict than its least-supported part."),
          PageBreak()]

# 3. Models and settings
story += [P("3. Models, parameters, and what was trained", "CGH1"),
          table(["Component", "Model / setting", "Role in CitationGuard"], [
              ["Dense retrieval", "BAAI/bge-small-en-v1.5 (frozen)", "Embeds the claim and paper passages so semantically related text can be retrieved."],
              ["Lexical retrieval", "BM25 + BGE rankings fused by RRF; k = 60; top 10 passages", "Finds exact terminology and fuses dense and lexical ranks."],
              ["NLI verifier", "MoritzLaurer/deberta-v3-base-mnli-fever-anli (frozen)", "Scores evidence-to-claim entailment and contradiction. It is the verdict model."],
              ["Thresholds", "Without a near-certain contradiction: entailment >= 0.60 is Supported; >= 0.35 is Partial; otherwise Unsupported. Contradiction >= 0.99 prevents a Supported verdict.", "Project configuration values, not universal truth cutoffs or calibrated confidence."],
              ["Qwen router", "Qwen2.5-1.5B-Instruct (frozen); max 2 retries", "Optionally rewrites the query on partial/uncertain results; it does not output verdicts."],
              ["Claim extraction", "Qwen2.5-1.5B-Instruct; up to 10 extracted claims", "Optional dashboard mode that turns a paragraph into checkable claims."],
              ["Trainable comparison", "Logistic Regression; C in {0.01, 0.1, 1, 10}; balanced classes; max_iter 3000", "Experimental final-decision layer over evidence, NLI, and drift features."],
              ["Low-level component", "Rust EvidenceCore: BM25 and RRF primitives", "Tested as a standalone module; it is not yet wired into the Python ML pipeline."],
          ], [30*mm, 55*mm, 72*mm]),
          Spacer(1, 3*mm),
          P("The Logistic Regression feature set includes paper identity, rule verdict, entailment and contradiction scores, claim/evidence lengths, retry status, subclaim count, and numeric, hedge, and scope-drift indicators. Categorical features are encoded; features are standardized and class weights are balanced." , "CGSmall"),
          Spacer(1, 5*mm),
          P("The important training distinction", "CGH2"),
          callout("BGE, DeBERTa, and Qwen were not trained by this team. They are pretrained, frozen models used for inference. The Logistic Regression experiment is the part the project trained: it learned a final label from the 80 labelled examples and engineered features. Therefore, say \"we trained a lightweight decision layer,\" not \"we trained DeBERTa/Qwen from scratch.\"", bg=AMBER_BG, border=AMBER),
          PageBreak()]

# 4. Dataset and learning
story += [P("4. Data and learning setup", "CGH1"),
          P("Current source corpus", "CGH2"),
          P("Five canonical information-retrieval/NLP papers are indexed: BM25, RAG, DPR, SPECTER, and ColBERT. For each interactive check, the selected paper is searched on its own."),
          P("Evaluation claims", "CGH2"),
          P("The pilot set contains 80 labelled claim records: 42 Supported, 9 Partially Supported, and 29 Unsupported. It combines review-style statements with controlled changes such as negation, entity or number swaps, stronger wording, scope changes, and source mismatch. Some examples are synthetic, so the set is useful for a controlled pilot but is not a representative sample of real student writing."),
          P("Why labels if the main models are frozen?", "CGH2"),
          P("Labels are needed to compare predicted verdicts with reference answers and compute accuracy, macro-F1, and paired significance tests. They are also used to fit and cross-validate the separate Logistic Regression decision-layer experiment. The labels do not fine-tune BGE, DeBERTa, or Qwen."),
          P("How the learned layer was evaluated", "CGH2"),
          P("The project used five-fold stratified outer cross-validation. Within each outer training fold, the regularization parameter C was selected by up to three-fold stratified inner cross-validation using macro-F1. The resulting out-of-fold predictions estimate performance more fairly than reporting the score on the same examples used to fit the model. A separate demonstration model is then fitted on all 80 examples for local use; its training score is not a held-out evaluation."),
          callout("The dataset is not used because every system needs training. It is used because a research comparison needs labelled answers: without them, the team could show examples, but could not calculate whether the verdicts matched a reference set.", bg=colors.HexColor("#F4F6F1"), border=LINE),
          PageBreak()]

# 5. Results
story += [P("5. Results and their honest interpretation", "CGH1"),
          P("Three retrieval strategies were compared on the same 80 claims. Strict accuracy requires the exact three-way label. Lenient accuracy counts a Partially verdict as compatible with either a Supported or Unsupported gold label; it is a secondary pilot metric, not the headline."),
          table(["System", "Strict accuracy", "Macro-F1", "Lenient accuracy"], [
              ["A - Hybrid retrieval, no retry", "71.3%", "0.648", "85.0%"],
              ["B - Rule-based query retry", "72.5%", "0.659", "85.0%"],
              ["C - Qwen query retry", "73.8%", "0.670", "85.0%"],
              ["Logistic Regression, nested OOF", "70.0%", "0.616", "not reported"],
          ], [65*mm, 33*mm, 30*mm, 29*mm]),
          Spacer(1, 4*mm),
          P("Significance test", "CGH2"),
          P("For Arm A versus Arm C, exact McNemar testing uses paired correctness on the same claims. The Qwen arm fixed two claims that the baseline missed and introduced no new errors in this pilot, but the exact p-value is 1.00. The observed +2.5 percentage-point change is therefore not statistically significant; the sample is too small to support a strong improvement claim."),
          P("What we learned", "CGH2"),
          P("The Qwen retry arm had the best observed accuracy and macro-F1, but this is preliminary. An earlier stopping rule that kept retrying until it found a Supported result caused false positives; the corrected system retries only while the first verdict is Partial. This illustrates why an agent's stopping policy matters and why more retrieval is not automatically safer."),
          callout("Safe presentation wording: \"On our 80-claim pilot, the Qwen retry arm had the highest observed strict accuracy (73.8% vs. 71.3%), but the paired difference was not statistically significant (exact McNemar p = 1.00). We need a larger, independently labelled test set.\"", bg=PALE, border=GREEN),
          Spacer(1, 4*mm),
          P("The learned Logistic Regression layer scored below the rule-based baseline in nested cross-validation. That is a valid negative result: it shows the added supervised layer did not yet improve this small experiment."),
          PageBreak()]

# 6. Live demo
story += [P("6. How to run and demonstrate the dashboard", "CGH1"),
          P("Start the local web app", "CGH2"),
          Table([[P("cd \"D:\\NLP project\"<br/>.\\.venv\\Scripts\\Activate.ps1<br/>python web_app.py<br/><br/>Open http://127.0.0.1:8765", "CGCode")]], colWidths=[168*mm], style=TableStyle([
              ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#F3F5F1")),
              ("BOX", (0,0), (-1,-1), .5, LINE),
              ("LEFTPADDING", (0,0), (-1,-1), 10),
              ("RIGHTPADDING", (0,0), (-1,-1), 10),
              ("TOPPADDING", (0,0), (-1,-1), 8),
              ("BOTTOMPADDING", (0,0), (-1,-1), 8),
          ])),
          Spacer(1, 4*mm),
          P("A concise demonstration sequence", "CGH2")]
story += bullets([
    "Choose RAG as the cited paper and use the sample claim: \"RAG uses retrieved documents to support generation.\"",
    "Click Run evidence check. The first request may take time because the local embedding and DeBERTa models initialize.",
    "Point to the verdict, selected passage, page/section, and entailment/contradiction scores. Explain that scores are not calibrated truth probabilities.",
    "Enable Qwen query rewriting and run again. Explain that Qwen proposes a new search query only when the result is Partial; DeBERTa still determines the verdict.",
    "Try Paragraph to claims mode to show optional Qwen claim extraction. The app then verifies each extracted claim separately.",
    "Stop the server with Ctrl+C in the terminal. The current interface uses the five local PDFs; adding new PDFs is future work.",
])
story += [P("Command-line fallback", "CGH2"),
          Table([[P("python ask.py \"RAG uses retrieved documents to support generation.\" rag", "CGCode")]], colWidths=[168*mm], style=TableStyle([
              ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#F3F5F1")),
              ("BOX", (0,0), (-1,-1), .5, LINE),
              ("LEFTPADDING", (0,0), (-1,-1), 9),
              ("TOPPADDING", (0,0), (-1,-1), 7),
              ("BOTTOMPADDING", (0,0), (-1,-1), 7),
          ])),
          PageBreak()]

# 7. Viva questions
story += [P("7. Likely teacher questions", "CGH1")]
qa = [
    ("What problem are you solving?", "Checking whether a literature-review statement is supported by the paper it cites, with the evidence passage and page made visible."),
    ("Why not just ask ChatGPT?", "A general LLM can produce a fluent answer without a reliably traceable passage. CitationGuard restricts retrieval to the named source, displays the quote and page, and assigns the label with an NLI verifier. It is still fallible and must be checked."),
    ("Is this a RAG system?", "It uses retrieval and pretrained models to support a verification workflow. It is not answering with open-ended generated prose; retrieval finds evidence, and the NLI model classifies evidence-to-claim support."),
    ("What does Qwen do?", "In the agent arm, Qwen rewrites a search query only when the current verdict is Partially Supported. In paragraph mode, it can extract checkable claims. It does not choose the final verdict."),
    ("What did your team train?", "The pretrained BGE, DeBERTa, and Qwen models stay frozen. We trained and evaluated a small Logistic Regression final-decision layer on labelled claim results; nested-CV performance was below the rule baseline."),
    ("Why use a dataset with frozen models?", "Labels let us measure agreement with reference verdicts and compare system variants. They are also needed for the small classifier experiment. They are not used to fine-tune the frozen transformer models."),
    ("Are the results conclusive?", "No. The 80-claim set is small and partly synthetic, the partially-supported class has only nine records, and there is no independent external test set. The paired Qwen gain is not significant."),
    ("What does the p-value mean here?", "The exact McNemar p-value of 1.00 means this paired pilot provides no evidence that the Qwen arm is better than the baseline. It does not prove the two systems are identical."),
    ("What is the role of Rust?", "A Rust EvidenceCore module implements deterministic BM25 and reciprocal-rank fusion primitives with tests. It is a standalone low-level component today, not yet integrated or benchmarked against the Python production pipeline."),
    ("What is the main next improvement?", "Build a larger natural-claim dataset with independent annotators, agree on a label guide, evaluate on a held-out external set, and separately measure retrieval quality and verdict quality."),
]
for q, a in qa:
    story.append(KeepTogether([P(q, "CGH2"), P(a)]))
story += [PageBreak()]

# 8. Limitations, next phase, sources
story += [P("8. Limitations and next improvements", "CGH1"),
          P("Limitations to state openly", "CGH2")]
story += bullets([
    "Only five research papers and 80 labelled claims; several examples are controlled or synthetic.",
    "The Partially Supported class has nine examples, making per-class metrics unstable.",
    "Thresholds were selected during development on the pilot set; an independent calibration set is needed.",
    "The test set is not external; claim-level retrieval misses and NLI misclassifications can both affect a result.",
    "The Rust component is not integrated; the dashboard uses the fixed indexed corpus and does not yet accept new PDF uploads.",
])
story += [P("Next research and engineering phase", "CGH2")]
story += bullets([
    "Expand to 300+ naturally written claims across more papers; document provenance and avoid relying only on synthetic mutations.",
    "Use a written annotation guide and at least two annotators; report agreement and adjudication.",
    "Reserve an external paper/claim split. Report strict accuracy, macro-F1, class-wise metrics, confidence intervals, and paired tests.",
    "Measure retrieval recall and evidence correctness separately from final verdict accuracy; calibrate thresholds on separate data.",
    "Integrate Rust through a tested interface and benchmark correctness, speed, and memory against Python.",
    "Extend the UI with safe PDF ingestion, index status, exportable evidence reports, and clear human-review controls.",
])
story += [P("Five current source papers", "CGH2"),
          P("Robertson & Zaragoza, \"The Probabilistic Relevance Framework: BM25 and Beyond,\" DOI: 10.1561/1500000019.<br/>Lewis et al., \"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,\" arXiv:2005.11401.<br/>Karpukhin et al., \"Dense Passage Retrieval for Open-Domain Question Answering,\" arXiv:2004.04906.<br/>Cohan et al., \"SPECTER: Document-level Representation Learning using Citation-informed Transformers,\" arXiv:2004.07180.<br/>Khattab & Zaharia, \"ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT,\" arXiv:2004.12832.", "CGSmall"),
          Spacer(1, 5*mm),
          callout("Closing line for the presentation: \"CitationGuard makes a citation check inspectable: it shows what the system found, where it found it, how the models compared it, and where the current evidence is still too limited to make a broad claim.\"", bg=PALE, border=GREEN)]


doc = GuideDocTemplate(OUTPUT)
doc.build(story)
print(OUTPUT)
