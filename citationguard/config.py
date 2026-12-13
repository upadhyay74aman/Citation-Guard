"""Central configuration: paths, models, thresholds."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
PAPERS_DIR = DATA_DIR / "papers"          # source PDFs, one paper per file
GOLDEN_DIR = DATA_DIR / "golden"          # hand-labelled claims
INDEX_DIR = DATA_DIR / "index"            # SQLite store
RESULTS_DIR = ROOT / "results"            # per-claim verdicts, metrics

# Keep model weights outside Git. The path can be changed for another machine
# without modifying source code.
HF_CACHE = Path(os.getenv("CITATIONGUARD_HF_HOME", ROOT / "hf-cache")).expanduser()
os.environ["HF_HOME"] = str(HF_CACHE)
# Online model download is the default on a clean clone. Opt in to offline mode
# only after the required model snapshots are present in HF_CACHE.
if os.getenv("CITATIONGUARD_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
    os.environ["HF_HUB_OFFLINE"] = "1"
else:
    os.environ.pop("HF_HUB_OFFLINE", None)


def _local_model(repo_id: str) -> str:
    """Resolve a cached Hub repo to its local snapshot when available."""
    owner, name = repo_id.split("/", 1)
    repo_dir = HF_CACHE / "hub" / f"models--{owner}--{name}"
    ref_file = repo_dir / "refs" / "main"
    if ref_file.exists():
        revision = ref_file.read_text(encoding="utf-8").strip()
        snapshot = repo_dir / "snapshots" / revision
        if (snapshot / "config.json").exists():
            return str(snapshot)
    return repo_id

EMBED_MODEL = _local_model("BAAI/bge-small-en-v1.5")
NLI_MODEL = _local_model("MoritzLaurer/deberta-v3-base-mnli-fever-anli")
ROUTER_MODEL = _local_model("Qwen/Qwen2.5-1.5B-Instruct")
MAX_AGENT_STEPS = 2          # agentic retry: query rewrites per claim
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Chunking
CHUNK_TOKENS = 300        # target chunk length (whitespace tokens)
CHUNK_OVERLAP = 0.15      # fraction of tokens carried into the next chunk
MIN_CHUNK_TOKENS = 80     # shorter pages stay whole

# Retrieval
TOP_K = 10                # evidence chunks judged per retrieval pass
RRF_K = 60                # reciprocal-rank fusion constant

# Project-specific verdict thresholds on NLI model scores.
# TH_CONTRADICT gates "supported": if any evidence chunk contradicts the
# claim this strongly, the verdict cannot be Supported. These values were
# selected using the 80-claim pilot set and have not been independently validated.
TH_SUPPORTED = 0.60
TH_PARTIAL = 0.35
TH_CONTRADICT = 0.99
