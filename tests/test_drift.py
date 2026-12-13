import unittest

from citationguard.verify.drift import analyze_drift


class DriftTest(unittest.TestCase):
    def test_detects_number_and_scope_changes(self):
        result = analyze_drift(
            "The method always improves accuracy by 50% on all datasets.",
            "The method may improve accuracy by 12% on two datasets.",
        )
        self.assertIn("number_mismatch", result["flags"])
        self.assertIn("possible_hedge_strengthening", result["flags"])
        self.assertIn("possible_scope_expansion", result["flags"])


if __name__ == "__main__":
    unittest.main()
