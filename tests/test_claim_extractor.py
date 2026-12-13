import unittest

from citationguard.verify.claim_extractor import parse_claims


class ClaimExtractorParsingTest(unittest.TestCase):
    def test_parser_accepts_only_structured_claims(self):
        raw = 'prefix [{"claim":"RAG may reduce hallucinations.","type":"factual","hedges":["may"]}] suffix'
        self.assertEqual(parse_claims(raw), [{
            "claim": "RAG may reduce hallucinations.",
            "type": "factual",
            "hedges": ["may"],
        }])


if __name__ == "__main__":
    unittest.main()
