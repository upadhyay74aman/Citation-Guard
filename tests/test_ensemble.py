import unittest
from unittest.mock import patch

from citationguard.verify.quantities import warnings
from run_ensemble import apply, features, linear, logistic, validate


class QuantityTests(unittest.TestCase):
    def test_unit_conversion(self):
        self.assertFalse(warnings("500 mg over 2 hours", "0.5 g over 120 minutes"))
        self.assertTrue(warnings("500 mg", "0.5 kg"))
        self.assertTrue(warnings("500 mg", "500 mg/kg"))

    def test_count_and_bound(self):
        self.assertTrue(warnings("42 identical layers", "N = 6 identical layers"))
        self.assertFalse(warnings("6 layers", "N = 6 identical layers"))
        self.assertTrue(warnings("64 GPUs", "8 NVIDIA P100 GPUs"))
        self.assertFalse(warnings("at least 8 GPUs", "8 GPUs"))
        self.assertTrue(warnings("more than 8 GPUs", "8 GPUs"))
        self.assertFalse(warnings("1.5 billion parameters", "1,500 million parameters"))
        self.assertFalse(warnings("1,000 participants", "1000 patients"))
        self.assertTrue(warnings("20 samples", "20 patients"))

    def test_percentage_points(self):
        text = "Accuracy improved from 80% to 88%."
        self.assertFalse(warnings("It rose by 8 percentage points", text))
        self.assertFalse(warnings("It rose by 10%", text))
        self.assertTrue(warnings("It rose by 8%", text))
        self.assertTrue(warnings("It rose by 88%", text))
        self.assertTrue(warnings("It rose by 5%", "From 0% to 5%"))


class EnsembleTests(unittest.TestCase):
    def test_feature_boundary(self):
        row = dict(entail=.6, contra=.1, margin=-.2, qwen_margin=.3)
        self.assertEqual(features(row), features(dict(row, direction=1, doc="1", gold=True)))

    def test_platt_and_abstention(self):
        model = dict(stack=dict(coef=[0, 0, 0, 1], intercept=0),
                     platt=dict(coef=[1], intercept=0))
        row = dict(entail=.6, contra=.1, margin=-.2, qwen_margin=0,
                   claim="8 GPUs", passage="8 GPUs")
        self.assertTrue(apply(model, row)["review"])
        row["qwen_margin"] = -5
        self.assertFalse(apply(model, row)["review"])
        self.assertEqual(apply(model, row)["calibrated"], 0)
        row.update(qwen_margin=5, claim="64 GPUs")
        self.assertTrue(apply(model, row)["review"])
        self.assertEqual(apply(model, row)["calibrated"], 1)

    def test_logit(self):
        model = logistic([[-1], [1]], [0, 1])
        self.assertGreater(linear(model, [1]), 0)

    def test_empty_selection_is_not_perfect_accuracy(self):
        from run_ensemble import ARMS, summarize
        rows = [dict.fromkeys(ARMS, 0) for _ in range(3)]
        for row in rows:
            row.update(doc="1", flags=[], probability=.5, raw=0.)
        summary = summarize(rows, [1, 0, 0])
        self.assertIsNone(summary["selective"][-1]["metrics"])
        self.assertEqual(summary["selective"][-1]["coverage"], 0)
        self.assertEqual(summary["brier"]["calibrated"], .25)

    @patch("run_ensemble.SIZES", {"test": 1})
    def test_no_paper_overlap(self):
        rows = [dict(doc="1", prompt="q", direction=d, split="test") for d in (-1, 0, 1)]
        validate(rows)
        for wrong in (rows[:-1], rows + rows, rows + [dict(rows[0], split="stack")]):
            with self.assertRaises(ValueError):
                validate(wrong)
