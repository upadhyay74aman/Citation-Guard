import unittest
from citationguard.eval.support import grouped, single
from run_support import summarize, ARMS


def triplet(doc="1"):
    return [dict(doc=doc, prompt="a", direction=d, margin=m, qwen_margin=0)
            for d, m in zip((-1, 0, 1), (.1, .6, .2))]


class SupportTests(unittest.TestCase):
    def test_order_and_isolation(self):
        rows = triplet() + triplet("2")
        rows[-1]["qwen_margin"] = 2
        self.assertEqual(grouped(rows[::-1]), [1, 0, 0, 0, 1, 0])

    def test_defer_small_lead_and_tie(self):
        rows = triplet()
        for m in (.59, .6):
            rows[0]["margin"] = m
            self.assertEqual(grouped(rows), [0, 0, 0])

    def test_bad_groups(self):
        rows = triplet()
        for bad in (rows[:2], rows + rows, [rows[0], rows[0], rows[1]]):
            with self.assertRaises(ValueError):
                grouped(bad)

    def test_single_independent_of_other_claims(self):
        self.assertEqual(single(dict(margin=-.2, qwen_margin=1)), 1)
        self.assertEqual(single(dict(margin=.2, qwen_margin=-1)), 0)
        with self.assertRaises(ValueError):
            single(dict(margin=float("nan"), qwen_margin=1))

    def test_paired_differences(self):
        rows = [dict(r, gold=i == 0, **dict.fromkeys(ARMS, int(i == 0)))
                for i, r in enumerate(triplet())]
        self.assertEqual(summarize(rows)["contrast"]["recall_delta_ci95"], [0, 0])
        rows[0]["contrast"] = 0
        result = summarize(rows)["contrast"]
        self.assertEqual(result["recall_delta_ci95"], [-1, -1])
        self.assertIsNone(result["precision_delta_ci95"])
