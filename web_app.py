"""Local browser UI for CitationGuard's existing evidence-verification pipeline.

Run from the project root with ``python web_app.py``. The server binds only to
127.0.0.1; model loading is lazy and happens on the first verification request.
"""
from __future__ import annotations

import json
import hashlib
import secrets
import time
from contextlib import closing
from citationguard.verify.audit import manuscript_candidates, numeric_review, passage_section
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from citationguard.config import INDEX_DIR, RESULTS_DIR

ROOT = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", 8765
MAX_BODY_BYTES = 24_000
MAX_TEXT_CHARS = 6_000
_runtime: dict = {}
_runtime_lock = threading.Lock()
_work_lock = threading.Lock()
_uploads = {}
PDF_LIMIT = 20 * 1024 * 1024


def expire_uploads():
    cutoff = time.monotonic() - 3600
    for key in list(_uploads):
        if _uploads[key]["used"] < cutoff:
            del _uploads[key]


def parse_pdf(data):
    from citationguard.ingest.extract import extract_paper
    if b"%PDF-" not in data[:1024]:
        raise ValueError("Select a PDF file.")
    try:
        pages = extract_paper(data)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Cannot read this PDF. Try an unlocked, text-based copy.") from exc
    if not pages or sum(len(p["text"]) for p in pages) < 50:
        raise ValueError("No usable text. Run OCR on scanned pages before uploading.")
    if sum(len(p["text"]) for p in pages) > 1500000:
        raise ValueError("Too much extracted text. Upload a shorter PDF.")
    return pages


def index_upload(data):
    from citationguard.ingest.chunk import chunk_all
    from citationguard.verify.retrieve import PaperStore, tokenize
    if len(_uploads) >= 12:
        raise ValueError("Local upload limit reached. Remove a paper or restart the server.")
    pages = parse_pdf(data)
    key = "upload-" + secrets.token_hex(16)
    chunks = chunk_all({key: pages})
    if not any(tokenize(c["text"]) for c in chunks):
        raise ValueError("No searchable English text found.")
    store = PaperStore(chunks=chunks, embedder=_runtime.get("embedder"))
    _runtime["embedder"] = store.embedder
    digest = hashlib.sha256(data).hexdigest()
    _uploads[key] = dict(store=store, pages=pages, sha256=digest, used=time.monotonic())
    return dict(id=key, sha256=digest, chunks=len(chunks),
                pages=len({p["page"] for p in pages}), preview=pages[0]["text"][:220])


def validate_payload(payload: object) -> dict:
    """Validate the small browser API request before loading any ML models."""
    if not isinstance(payload, dict):
        raise ValueError("The request must be a JSON object.")
    text = payload.get("text")
    paper = payload.get("paper")
    mode = payload.get("mode", "claim")
    retry = payload.get("agent_retry", False)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a claim or paragraph to check.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Text is too long. Limit: {MAX_TEXT_CHARS:,} characters.")
    if not isinstance(paper, str) or not paper.strip():
        raise ValueError("Choose the paper that the claim cites.")
    if mode not in ("claim", "paragraph"):
        raise ValueError("Choose either claim verification or paragraph extraction.")
    if mode == "claim" and len(text) > 1_500:
        raise ValueError("A single claim must be 1,500 characters or fewer.")
    if not isinstance(retry, bool):
        raise ValueError("The query-retry option must be true or false.")
    if mode == "paragraph" and retry:
        raise ValueError("Choose paragraph extraction or Qwen query retry, not both.")
    return {"text": text.strip(), "paper": paper.strip(), "mode": mode,
            "agent_retry": retry}


def indexed_papers() -> list[str]:
    """Return paper IDs present in the evidence index, without loading models."""
    db_path = INDEX_DIR / "citationguard.db"
    if not db_path.exists():
        return []
    try:
        with closing(sqlite3.connect(db_path)) as conn:
            rows = conn.execute("SELECT DISTINCT paper FROM chunks ORDER BY paper")
            return [row[0] for row in rows]
    except sqlite3.Error:
        return []


def _load_runtime(paper):
    from citationguard.verify.judge import Judge
    from citationguard.verify.retrieve import PaperStore
    if paper in _uploads:
        _uploads[paper]["used"] = time.monotonic()
        store = _uploads[paper]["store"]
    else:
        if paper not in indexed_papers():
            raise ValueError("Source unavailable. Upload the paper again or choose an indexed paper.")
        if "store" not in _runtime:
            _runtime["store"] = PaperStore(embedder=_runtime.get("embedder"))
            _runtime["embedder"] = _runtime["store"].embedder
        store = _runtime["store"]
    if "judge" not in _runtime:
        _runtime["judge"] = Judge(review=True)
    return store, _runtime["judge"]


def _public_result(result: dict, claim_text: str,
                   claim_meta: dict | None = None) -> dict:
    parts = result.get("subclaims") or []
    pages = _uploads.get(result.get("paper"), {}).get("pages")
    conflicts = []
    for part in parts or [result]:
        counter = part.get("counterpassage")
        if counter:
            if pages:
                counter["section"] = passage_section(pages, counter["page"], counter["evidence"])
            conflicts.append(counter)
    if pages:
        for part in [result, *parts]:
            part["evidence_section"] = passage_section(
                pages, part["evidence_page"], part["evidence_text"])
    checks = [(part["subclaim"], part["evidence_text"]) for part in parts]
    checks = checks or [(claim_text, result.get("evidence_text", ""))]
    return {
        "numeric_checks": [dict(claim=q, **numeric_review(q, e)) for q, e in checks],
        "counterpassages": conflicts,
        "needs_review": bool(conflicts and result["verdict"] != "unsupported"),
        "source_sha256": _uploads.get(result.get("paper"), {}).get("sha256"),
        "claim": claim_text,
        "claim_type": (claim_meta or {}).get("type", "factual"),
        "hedges": (claim_meta or {}).get("hedges", []),
        "paper": result.get("paper"),
        "verdict": result["verdict"],
        "entailment": result.get("score", 0.0),
        "contradiction": result.get("contradiction", 0.0),
        "page": result.get("evidence_page"),
        "section": result.get("evidence_section"),
        "evidence": result.get("evidence_text", ""),
        "retried": bool(result.get("retried", False)
                         or result.get("agent_steps", 0)),
        "agent_steps": result.get("agent_steps", 0),
        "trace": result.get("trace", []),
        "subclaims": result.get("subclaims", []),
        # Deterministic mismatch flags are review aids only; they do not alter
        # the NLI verdict and are not calibrated probabilities or risk scores.
        "drift_flags": (result.get("drift_signals") or {}).get("flags", []),
    }


def _qwen_router():
    from citationguard.verify.agent import Router
    with _runtime_lock:
        if "router" not in _runtime:
            _runtime["router"] = Router()
        return _runtime["router"]


def verify_request(payload: object) -> dict:
    """Run the real frozen-model pipeline and return evidence-linked results."""
    request = validate_payload(payload)
    store, judge = _load_runtime(request["paper"])
    if request["paper"] not in store.papers():
        raise ValueError("That paper is not in the current evidence index.")

    claim_items: list[dict]
    if request["mode"] == "paragraph":
        from citationguard.verify.claim_extractor import ClaimExtractor

        extractor = ClaimExtractor(shared_router=_qwen_router())
        claim_items = extractor.extract(request["text"])
        if not claim_items:
            return {"results": [], "message": "No checkable claims were extracted."}
        # Do not load two copies of Qwen in one request: extraction already used it.
        agent_retry = False
    else:
        claim_items = [{"claim": request["text"], "type": "factual", "hedges": []}]
        agent_retry = request["agent_retry"]

    router = _qwen_router() if agent_retry else None

    from citationguard.verify.agent import agent_verify
    from citationguard.verify.pipeline import verify_claim

    results = []
    for index, item in enumerate(claim_items[:10], start=1):
        claim_text = item["claim"]
        claim = {"claim_id": f"web-{index}", "paper": request["paper"],
                 "gold": "unknown", "corruption": "", "text": claim_text}
        if agent_retry and router is not None:
            result = agent_verify(store, judge, router, claim)
        else:
            result = verify_claim(store, judge, claim, "no_retry")
        results.append(_public_result(result, claim_text, item))
    return {"results": results}


class CitationGuardHandler(BaseHTTPRequestHandler):
    server_version = "CitationGuardLocal/1.0"

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _json(self, status: int, value: dict) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route == "/api/retrieval-study":
            try:
                report = (RESULTS_DIR / "retrieval_summary.json").read_text(encoding="utf8")
                self._json(200, json.loads(report))
            except (OSError, ValueError):
                self._json(404, {"error": "Retrieval study unavailable."})
            return
        if route == "/api/status":
            papers = indexed_papers()
            self._json(200, {"ready": True, "papers": papers,
                             "models_loaded": "judge" in _runtime})
            return
        if route not in {"/", "/index.html"}:
            self._json(404, {"error": "Not found."})
            return
        page = ROOT / "site" / "dashboard.html"
        body = page.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        route = urlparse(self.path).path
        pdf = route in ("/api/upload", "/api/manuscript")
        if not pdf and route not in ("/api/verify", "/api/remove", "/api/citations"):
            self._json(404, {"error": "Not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != ("application/pdf" if pdf else "application/json"):
                raise ValueError("Unexpected upload type.")
            if length <= 0 or length > (PDF_LIMIT if pdf else MAX_BODY_BYTES):
                raise ValueError("PDF limit is 20 MiB." if pdf else "Request must be under 24 KB.")
            raw = self.rfile.read(length)
            payload = None if pdf else json.loads(raw.decode("utf-8"))
            if not pdf and not isinstance(payload, dict):
                raise ValueError("Expected a JSON object.")
            with _work_lock:
                expire_uploads()
                if route == "/api/upload":
                    response = index_upload(raw)
                elif route == "/api/remove":
                    _uploads.pop(str(payload.get("paper")), None)
                    response = {"removed": True}
                elif route in ("/api/manuscript", "/api/citations"):
                    excerpt = payload.get("text") if payload else None
                    if not pdf and not isinstance(excerpt, str):
                        raise ValueError("Paste a cited excerpt.")
                    pages = parse_pdf(raw) if pdf else [{"page": None, "text": excerpt}]
                    response = {"rows": manuscript_candidates(pages)}
                else:
                    response = verify_request(payload)
            self._json(200, response)
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:  # keep backend/model errors visible in the UI
            self._json(500, {"error": f"Verification failed: {exc}"})


class LocalServer(ThreadingHTTPServer):
    def service_actions(self):
        if _work_lock.acquire(blocking=False):
            try:
                expire_uploads()
            finally:
                _work_lock.release()


def main() -> None:
    papers = indexed_papers()
    server = LocalServer((HOST, PORT), CitationGuardHandler)
    print(f"CitationGuard dashboard: http://{HOST}:{PORT}")
    print(f"Indexed source PDFs: {', '.join(papers)}")
    print("Local-only server; models load on the first verification. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping CitationGuard dashboard.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
