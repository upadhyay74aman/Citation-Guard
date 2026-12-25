import unittest
from unittest.mock import patch

from citationguard.verify.claim_extractor import ClaimExtractor, parse_claims


class ClaimExtractorParsingTest(unittest.TestCase):
    def test_recheck_dropped_training_steps_without_repeating_citations(self):
        extractor = ClaimExtractor.__new__(ClaimExtractor)
        first = {"claim": "The optimizer was Adam."}
        second = {"claim": "Training took 100,000 steps."}
        paragraph = "The optimizer was Adam [20]. " + second["claim"]
        with patch.object(extractor, "_generate", side_effect=[[first], [second]]) as generate:
            self.assertEqual(extractor.extract(paragraph), [first, second])
            generate.assert_called_with(second["claim"])

    def test_parser_accepts_only_structured_claims(self):
        raw = 'prefix [{"claim":"RAG may reduce hallucinations.","type":"factual","hedges":["may"]}] suffix'
        self.assertEqual(parse_claims(raw), [{
            "claim": "RAG may reduce hallucinations.",
            "type": "factual",
            "hedges": ["may"],
        }])


if __name__ == "__main__":
    unittest.main()
