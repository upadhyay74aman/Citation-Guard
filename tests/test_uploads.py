"""Offline regression tests for uploaded sources and dashboard review cues."""
import hashlib
import unittest
from unittest.mock import patch

import numpy as np
import pymupdf

import web_app as web
from citationguard.ingest.extract import _merge_lone_headings
from citationguard.verify.audit import (
    counterpassage, manuscript_candidates, numeric_review, passage_section,
)
from citationguard.verify.judge import Judge
from citationguard.verify.retrieve import fuse_ranks


class Embedder:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 1), dtype=np.float32)


def pdf(*lines):
    with pymupdf.open() as doc:
        page = doc.new_page()
        for i, line in enumerate(lines):
            page.insert_text((70, 100 + i * 40), line)
        return doc.tobytes()


class UploadTests(unittest.TestCase):
    def test_local_indexes_and_expiry(self):
        with patch.dict(web._uploads, clear=True), patch.dict(
                web._runtime, {"embedder": Embedder()}, clear=True):
            raw = pdf("3.1 Methods", "The encoder contains six identical layers for this experiment.",
                      "5 Results", "We evaluated our model on a translation task.")
            a = web.index_upload(raw)
            b = web.index_upload(pdf("The decoder contains four layers in a different study."))
            self.assertEqual(a["sha256"], hashlib.sha256(raw).hexdigest())
            first = web._uploads[a["id"]]
            self.assertEqual(first["store"].papers(), [a["id"]])
            self.assertEqual(first["store"].search("encoder", a["id"])[0]["page"], 1)
            with self.assertRaises(KeyError):
                first["store"].search("decoder", b["id"])
            self.assertEqual(passage_section(first["pages"], 1, "six identical layers"), "3.1")
            self.assertEqual(passage_section(first["pages"], 1, "translation task"), "5")
            first["used"] -= 3601
            web.expire_uploads()
            self.assertEqual(list(web._uploads), [b["id"]])

    def test_bad_uploads(self):
        for raw in (b"not a pdf", b"%PDF-corrupt", pdf()):
            with self.subTest(size=len(raw)), self.assertRaises(ValueError):
                web.parse_pdf(raw)

    def test_heading_merge_keeps_following_lines(self):
        self.assertEqual(_merge_lone_headings(["3.1", "Methods\nSentence one."]),
                         ["3.1 Methods\nSentence one."])

    def test_grouped_citations_and_bibliography(self):
        rows = manuscript_candidates([dict(page=2, text="One claim [1, 3-4]. References [1] A [3] B [4] C")])
        self.assertEqual([(r["ref"], r["reference"]) for r in rows], [(1,"A"), (3,"B"), (4,"C")])
        self.assertTrue(all(r["text"] == "One claim." for r in rows))
        with self.assertRaises(ValueError):
            manuscript_candidates([dict(page=1, text="A [1-600].")])

    def test_numeric_checks(self):
        check = numeric_review("100,000 steps [2], p < 0.05, 8 kg", "100000 steps, p > 0.05, 8 mg")
        self.assertEqual(check["unmatched"], ["p < 0.05", "8 kg"])

    def test_conflict_is_separate_from_raw_verdict(self):
        claim = "The Transformer uses recurrence instead of attention."
        judge = Judge.__new__(Judge)
        judge.review = True
        chunks = [dict(text="A decoder generates tokens.", page=2, section="3"),
                  dict(text="The Transformer avoids recurrence and instead relies on attention.",
                       page=1, section="abstract")]
        with patch.object(judge, "_score_windows", return_value=[(.92, .01), (.01, .99)]):
            result = web._public_result(judge.best_evidence(claim, chunks), claim)
        self.assertTrue(result["needs_review"])
        self.assertEqual(result["verdict"], "supported")
        self.assertEqual(result["page"], 2)
        self.assertEqual(result["counterpassages"][0]["page"], 1)
        self.assertEqual(result["contradiction"], .01)

    def test_related_tasks_are_not_interchangeable(self):
        claim = "The English-to-German score was 28.4 BLEU."
        windows = [dict(contradiction=.999, text="The English-to-French score was 41.8 BLEU."),
                   dict(contradiction=.999, text="The decoder generates words.")]
        self.assertIsNone(counterpassage(claim, windows))

    def test_fusion_breaks_ties_in_source_order(self):
        self.assertEqual([i for i, score in fuse_ranks([1, 0], [0, 1])], [0, 1])
