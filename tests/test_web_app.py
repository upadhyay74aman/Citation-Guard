import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from web_app import indexed_papers, validate_payload


class WebPayloadTests(unittest.TestCase):
    def test_valid_single_claim(self):
        value = validate_payload({"text": "A claim.", "paper": "rag"})
        self.assertEqual(value["mode"], "claim")
        self.assertEqual(value["text"], "A claim.")

    def test_rejects_empty_text(self):
        with self.assertRaisesRegex(ValueError, "Enter a claim"):
            validate_payload({"text": "  ", "paper": "rag"})

    def test_rejects_unknown_mode(self):
        with self.assertRaisesRegex(ValueError, "Choose either"):
            validate_payload({"text": "A claim.", "paper": "rag",
                              "mode": "other"})

    def test_paragraph_and_retry_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            validate_payload({"text": "A paragraph.", "paper": "rag",
                              "mode": "paragraph", "agent_retry": True})

    def test_rejects_overlong_claim(self):
        with self.assertRaisesRegex(ValueError, "1,500"):
            validate_payload({"text": "x" * 1501, "paper": "rag"})

    def test_status_uses_papers_in_the_index(self):
        with tempfile.TemporaryDirectory() as temp, patch("web_app.INDEX_DIR", Path(temp)):
            self.assertEqual(indexed_papers(), [])
            db = sqlite3.connect(Path(temp) / "citationguard.db")
            db.execute("CREATE TABLE chunks (paper TEXT)")
            db.executemany("INSERT INTO chunks VALUES (?)", [("rag",), ("dpr",), ("rag",)])
            db.commit()
            db.close()
            self.assertEqual(indexed_papers(), ["dpr", "rag"])


if __name__ == "__main__":
    unittest.main()
