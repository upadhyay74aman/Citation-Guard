"""Local browser UI for CitationGuard's existing evidence-verification pipeline.

Run from the project root with ``python web_app.py``. The server binds only to
127.0.0.1; model loading is lazy and happens on the first verification request.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from citationguard.config import INDEX_DIR

ROOT = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", 8765
MAX_BODY_BYTES = 24_000
MAX_TEXT_CHARS = 6_000
_runtime: dict = {}
_runtime_lock = threading.Lock()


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
    if mode not in {"claim", "paragraph"}:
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
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute("SELECT DISTINCT paper FROM chunks ORDER BY paper")
            return [row[0] for row in rows]
    except sqlite3.Error:
        return []


def _load_runtime() -> dict:
    """Load the heavy local models once, only when a verification is requested."""
    if "store" not in _runtime:
        with _runtime_lock:
            if "store" not in _runtime:
                from citationguard.verify.judge import Judge
                from citationguard.verify.retrieve import PaperStore

                _runtime["store"] = PaperStore()
                _runtime["judge"] = Judge()
    return _runtime


def _public_result(result: dict, claim_text: str,
                   claim_meta: dict | None = None) -> dict:
    return {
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
    }


def verify_request(payload: object) -> dict:
    """Run the real frozen-model pipeline and return evidence-linked results."""
    request = validate_payload(payload)
    runtime = _load_runtime()
    store, judge = runtime["store"], runtime["judge"]
    if request["paper"] not in store.papers():
        raise ValueError("That paper is not in the current evidence index.")

    claim_items: list[dict]
    if request["mode"] == "paragraph":
        from citationguard.verify.claim_extractor import ClaimExtractor

        if "extractor" not in _runtime:
            with _runtime_lock:
                if "extractor" not in _runtime:
                    _runtime["extractor"] = ClaimExtractor()
        claim_items = _runtime["extractor"].extract(request["text"])
        if not claim_items:
            return {"results": [], "message": "No checkable claims were extracted."}
        # Do not load two copies of Qwen in one request: extraction already used it.
        agent_retry = False
    else:
        claim_items = [{"claim": request["text"], "type": "factual", "hedges": []}]
        agent_retry = request["agent_retry"]

    router = None
    if agent_retry:
        from citationguard.verify.agent import Router

        if "router" not in _runtime:
            with _runtime_lock:
                if "router" not in _runtime:
                    _runtime["router"] = Router()
        router = _runtime["router"]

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
        if route == "/api/status":
            papers = indexed_papers()
            self._json(200, {"ready": True, "papers": papers,
                             "models_loaded": "store" in _runtime})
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
        if urlparse(self.path).path != "/api/verify":
            self._json(404, {"error": "Not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("Request must be under 24 KB.")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            self._json(200, verify_request(payload))
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:  # keep backend/model errors visible in the UI
            self._json(500, {"error": f"Verification failed: {exc}"})


def main() -> None:
    papers = indexed_papers()
    if not papers:
        raise SystemExit("No paper index found. Run python run_week1.py first to build it.")
    server = ThreadingHTTPServer((HOST, PORT), CitationGuardHandler)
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
