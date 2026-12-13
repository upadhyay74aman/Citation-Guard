"""make_milestone_diagram.py — draws the Milestone-1 architecture diagram.

Output: milestone1_architecture.png (used in the MSE document / slides).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, RED, PAPER, DIM = "#1A1A1A", "#B42625", "#F7F5F0", "#6E6B64"
OK, PART, BAD = "#2F5F46", "#8F6520", "#9A3F28"

fig, ax = plt.subplots(figsize=(8.6, 10.2), dpi=200)
ax.set_xlim(0, 10); ax.set_ylim(0, 12); ax.axis("off")
fig.patch.set_facecolor("white")

def box(x, y, w, h, title, sub="", edge=INK, face="white", tsize=11.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.12,rounding_size=0.14",
                 linewidth=1.6, edgecolor=edge, facecolor=face))
    ax.text(x + w/2, y + h/2 + (0.17 if sub else 0), title,
            ha="center", va="center", fontsize=tsize,
            fontweight="bold", color=INK, family="sans-serif")
    if sub:
        ax.text(x + w/2, y + h/2 - 0.24, sub, ha="center", va="center",
                fontsize=8.6, color=DIM, family="sans-serif")

def arrow(x1, y1, x2, y2, color=INK, label="", lx=0.28, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                 mutation_scale=16, linewidth=1.6, color=color))
    if label:
        ax.text((x1 + x2)/2 + lx, (y1 + y2)/2, label, fontsize=8.4,
                color=DIM, ha="left", va="center", family="sans-serif")

# ---- main vertical flow (centered) ----
CX, W = 2.9, 4.2
box(CX, 10.7, W, 0.95, "Research paper (PDF)", "5 IR/NLP papers ingested")
arrow(5, 10.7, 5, 10.15)
box(CX, 9.2, W, 0.95, "Text extraction", "PyMuPDF — text with page + section")
arrow(5, 9.2, 5, 8.65)
box(CX, 7.7, W, 0.95, "Chunking", "~300-word passages, page tracked")
arrow(5, 7.7, 5, 7.15)
box(CX, 6.2, W, 0.95, "Embedding — BGE-small", "each chunk → 384-dim vector", edge=RED)
arrow(5, 6.2, 5, 5.65)
box(CX, 4.7, W, 0.95, "Cosine similarity search", "claim vs every chunk, top 10", edge=RED)
arrow(5, 4.7, 5, 4.15)
box(CX, 3.2, W, 0.95, "NLI judge — DeBERTa", "premise = evidence, hypothesis = claim", edge=RED)
arrow(5, 3.2, 5, 2.65)

# ---- verdict outputs ----
box(0.35, 1.35, 2.7, 1.0, "SUPPORTED", "entailment ≥ 0.60", edge=OK,
    face="#F1F6F3", tsize=10.5)
box(3.65, 1.35, 2.7, 1.0, "PARTIALLY", "0.35 ≤ entailment < 0.60", edge=PART,
    face="#F9F4EA", tsize=10.5)
box(6.95, 1.35, 2.7, 1.0, "UNSUPPORTED", "entailment < 0.35", edge=BAD,
    face="#F9EFEA", tsize=10.5)
arrow(3.9, 3.2, 1.7, 2.35, color=OK)
arrow(5, 3.2, 5, 2.35, color=PART)
arrow(6.1, 3.2, 8.3, 2.35, color=BAD)

# ---- claim input (left side) ----
box(0.15, 5.35, 2.35, 1.15, "CLAIM", "one sentence\nfrom a lit. review", edge=RED, tsize=11)
arrow(2.5, 6.2, 2.9, 5.5, color=RED, style="-|>")
ax.text(0.15, 4.85, "claim → same BGE\nembedder → 384-dim",
        fontsize=8.2, color=DIM, ha="left", va="top", family="sans-serif")

# ---- evidence output (right side) ----
box(7.5, 3.2, 2.35, 0.95, "EVIDENCE", "page + section +\nverbatim passage", edge=OK, tsize=10.5)
arrow(7.1, 3.67, 7.5, 3.67, color=OK, style="-|>")
arrow(8.67, 3.2, 8.67, 2.35, color=DIM, style="-|>")
ax.text(8.67, 2.18, "shown with\nthe verdict", fontsize=8.2, color=DIM,
        ha="center", va="top", family="sans-serif")

ax.text(5, 11.85, "CitationGuard — Milestone 1 (implemented prototype)",
        ha="center", fontsize=14, fontweight="bold", color=INK)
ax.text(5, 11.45, "PDF → chunks → embeddings → semantic retrieval → NLI → verdict",
        ha="center", fontsize=10, color=DIM)

plt.tight_layout()
plt.savefig("milestone1_architecture.png", bbox_inches="tight",
            facecolor="white")
print("wrote milestone1_architecture.png")
