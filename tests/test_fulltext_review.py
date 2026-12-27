import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from citationguard.eval.conflict import SETTINGS, ReviewJudge, extra, review, signals
from citationguard.verify.judge import Judge
from citationguard.eval.fulltext import choose, digest, hypotheses
import score_fulltext_review as scoring


def prompt(doc, idx):
    return {"PromptID": str(idx), "PMCID": str(doc), "Outcome": "the measured value",
            "Intervention": "group A", "Comparator": "group B"}


def window(text, e, c):
    return dict(text=text, page=2, entailment=e, contradiction=c)


class DetectorTests(unittest.TestCase):
    def test_extra_alert_does_not_change_the_original_verdict(self):
        claim = "The new encoder uses four hidden layers."
        chunks = [dict(text="The encoder includes six layers.", page=3, section="Methods")]
        judge = ReviewJudge.__new__(ReviewJudge)
        judge.device = "cpu"
        judge.review = True
        with patch.object(judge, "score_pair", return_value=(.01, .88)):
            before = Judge.best_evidence(judge, claim, chunks)
            result, alert = review(judge, claim, chunks)
        self.assertEqual(before, result)
        self.assertIsNone(result["counterpassage"])
        self.assertEqual(alert["page"], 3)
        self.assertEqual(alert["evidence"], chunks[0]["text"])

    def test_additional_candidate_with_partial_lexical_overlap(self):
        claim = "The new encoder uses four hidden layers."
        candidates = signals(claim, [window("The encoder includes six layers.", .01, .88)])
        self.assertEqual(extra(candidates, **SETTINGS)["page"], 2)

    def test_reject_unrelated_or_weak_candidate_and_prefer_stronger_support(self):
        claim = "The encoder contains six identical layers."
        candidates = signals(claim, [window("No GPU training is available.", 0, .99),
                                     window("Three encoder layers.", .2, .59)])
        self.assertIsNone(extra(candidates, **SETTINGS))
        candidates += signals(claim, [window(claim, .98, .01),
                                      window("The decoder has fewer layers than the encoder.", .01, .98)])
        self.assertIsNone(extra(candidates, **SETTINGS))
        self.assertEqual(signals("123", [window("123", .1, .9)]), [])

    def test_original_flag_and_verdict_are_preserved(self):
        original = {"verdict": "supported", "counterpassage": {"evidence": "Original"}}
        with patch("citationguard.eval.conflict.ReviewJudge") as judge:
            judge.inspect.return_value = original, []
            result, flag = review(judge, "test", [])
            self.assertIs(result, original)
            self.assertIs(flag, original["counterpassage"])


class BlindEvaluationTests(unittest.TestCase):
    def test_selection_excludes_overlapping_papers_and_is_order_independent(self):
        prompts = [prompt(1, 20), prompt(1, 4), prompt(2, 5), prompt(3, 6)]
        for sequence in (prompts, reversed(prompts)):
            self.assertEqual(choose(sequence, {"1", "2"}, {"2"}), [prompt(1, 4)])
        self.assertEqual(set(hypotheses(prompt(1, 4))), {-1, 0, 1})

    def test_duplicate_votes_do_not_override_disagreement(self):
        def vote(code, valid="1"):
            return {"PMCID": "1", "PromptID": "5", "Label Code": code, "Valid Label": valid}

        labels = scoring.outcomes([vote("1"), vote("1"), vote("0", "0"), vote("-1")])
        self.assertEqual(labels["1", "5"], {-1, 1})
        self.assertEqual(scoring.outcomes([vote("0", "True")])["1", "5"], {0})

    def test_evaluation_skips_entire_unresolved_papers(self):
        preds = [(d, "1", code, 0, int(code == 1))
                 for d in ("1", "2", "3") for code in (-1, 0, 1)]
        result = scoring.score(preds, {("1", "1"): {0}, ("2", "1"): {-1, 1}})
        self.assertEqual(result["excluded_papers"], {"disagreement": 1, "no_valid_code": 1})
        self.assertEqual(result["claims_scored"], 3)
        self.assertEqual(result["expanded"]["recall"], .5)
        self.assertEqual(result["expanded"]["false_positive_rate"], 0)
        self.assertEqual(result["recall_change"]["ci95"], [.5, .5])
        with self.assertRaises(ValueError):
            scoring.score(preds[:-1], {("1", "1"): {0}})

    def test_seal_rejects_duplicates_and_preexisting_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "inputs.json").write_bytes(b"[]")
            p = prompt(1, 4)
            row = dict(inputs_sha256=digest(b"[]"), paper="1", prompt="4", direction=1,
                       claim_sha256=digest(hypotheses(p)[1].encode()), baseline=False, expanded=True)
            (root / "predictions.jsonl").write_text((json.dumps(row) + "\n") * 3)
            with patch.object(scoring, "ROOT", root), patch.object(
                    scoring, "inputs", return_value=[(p, "example")]):
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    scoring.validated_predictions()
                (root / scoring.GOLD).touch()
                with self.assertRaisesRegex(ValueError, "unblinded"):
                    scoring.seal()

    def test_scoring_requires_seal_before_fetching_labels(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
                scoring, "LOCK", Path(folder) / "missing.json"), patch.object(
                scoring, "download") as fetch, patch("sys.argv", ["score_fulltext_review.py", "score"]):
            with self.assertRaises(FileNotFoundError):
                scoring.main()
            fetch.assert_not_called()

    def test_sealed_predictions_can_be_rescored_without_models(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sample = prompt(7, 99)
            (root / "inputs.json").write_bytes(b"[]")
            predictions = [
                dict(inputs_sha256=digest(b"[]"), paper="7", prompt="99", direction=d,
                     claim_sha256=digest(t.encode()), baseline=False, expanded=d != 0)
                for d, t in hypotheses(sample).items()]
            (root / "predictions.jsonl").write_text("\n".join(map(json.dumps, predictions)))
            target = root / "report.json"
            with patch.multiple(scoring, ROOT=root, LOCK=root / "lock.json", REPORT=target,
                                N_PAPERS=1, RESULTS_DIR=root), patch.object(
                    scoring, "inputs", return_value=[(sample, "text")]), patch("builtins.print"):
                scoring.seal()
                (root / "predictions.jsonl").unlink()
                labels = root / scoring.GOLD
                labels.write_text("PMCID,PromptID,Label Code,Valid Label\n7,99,0,1\n")
                with patch.object(scoring, "download", return_value=labels), patch(
                        "sys.argv", ["score_fulltext_review.py", "score"]):
                    scoring.main()
                report = json.loads(target.read_text())
                self.assertEqual(report["expanded"]["recall"], 1)
                self.assertEqual(report["baseline"]["recall"], 0)
