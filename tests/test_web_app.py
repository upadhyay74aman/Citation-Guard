import unittest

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
        self.assertEqual(indexed_papers(),
                         ["bm25", "colbert", "dpr", "rag", "specter"])


if __name__ == "__main__":
    unittest.main()
