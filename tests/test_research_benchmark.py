import unittest

from citationguard.eval.benchmark import Pair, reorder, select_pairs
from citationguard.eval.comparison import binary, compare, complete, summarize


def claim(i, text, papers, evidence):
    return dict(id=i, claim=text, cited_doc_ids=papers, evidence=evidence)


class ResearchBenchmarkTests(unittest.TestCase):
    def test_keep_explicit_pairs_only_and_exclude_entire_overlapping_claims(self):
        evidence = {"2": [{"sentences": [0], "label": "SUPPORT"}]}
        dev = [claim(0, "Known claim", [1], {})]
        train = [claim(1, "Overlaps", [1, 2], evidence),
                 claim(2, "known   CLAIM", [2], evidence),
                 claim(3, "Unannotated", [2], {}),
                 claim(4, "New", [2, 3], evidence)]
        pairs, gold = select_pairs(train, dev, {2: ["A sentence."]})
        self.assertEqual(pairs, [Pair(4, 2, "New", ("A sentence.",))])
        self.assertEqual(gold, {"4/2": ("SUPPORT", [{0}])})

    def test_invalid_evidence_is_rejected(self):
        evidence = {"2": [{"sentences": [1], "label": "CONTRADICT"}]}
        with self.assertRaises(ValueError):
            select_pairs([claim(1, "Bad", [2], evidence)], [], {2: ["One sentence."]})

    def test_reranker_keeps_ties_and_unscored_tail(self):
        self.assertEqual(reorder([3, 2, 1, 0], [-4, 5, 5]), [2, 1, 3, 0])
        with self.assertRaises(ValueError):
            reorder([1], [1, 2])

    def test_multi_sentence_evidence_requires_one_complete_alternative(self):
        self.assertFalse(complete([0, 1, 3], [{1, 2}, {4}]))
        self.assertTrue(complete([0, 1, 4], [{1, 2}, {4}]))

    def test_conflict_metrics_and_missing_predictions(self):
        counts = binary([1, 1, 1, 0, 0], [1, 0, 0, 1, 0])
        self.assertEqual(counts["precision"], .5)
        self.assertEqual(counts["recall"], 1 / 3)
        self.assertAlmostEqual(counts["f1"], .4)
        self.assertIsNone(binary([1], [0])["precision"])
        with self.assertRaises(ValueError):
            binary([True], [])

    def test_paired_resampling_groups_related_pairs(self):
        self.assertEqual(compare([1, 1], [1, 0], [0, 1])["ci95"], [0, 0])

    def test_warning_vs_conflict_and_no_silent_partial_credit(self):
        pairs = [Pair(1, d, "Claim", ("Text",)) for d in (1, 2)]
        gold = {"1/1": ("SUPPORT", [{0}]), "1/2": ("CONTRADICT", [{0}])}
        results = {k: dict(full="partially" if k == "1/1" else "unsupported",
                           counterpassage=True, covered=[0], hybrid="supported",
                           reranked="supported", hybrid_order=[0], reranked_order=[0])
                   for k in gold}
        llm = {k: {"supported": k == "1/1"} for k in gold}
        report = summarize(pairs, gold, results, llm)
        self.assertEqual(report["claims"], 1)
        self.assertEqual(report["support_detection"]["full"]["fn"], 1)
        self.assertEqual(report["contradiction_detection"]["counterpassage"]["tp"], 1)
        self.assertEqual(report["contradiction_detection"]["needs_review"]["tp"], 0)
        self.assertEqual(report["contradiction_detection"]["complete_gold_quotes"], 1)
        with self.assertRaises(ValueError):
            summarize(pairs, gold, results, {})
