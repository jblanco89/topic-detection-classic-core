"""Tests for core.cli: argument handling, file/text/stdin inputs, JSON output."""

import json
import tempfile
import unittest
from pathlib import Path

from core.cli import main, run
from core.keyword_scorer import KeywordTopicScorer
from core.tfidf_scorer import TFIDFTopicScorer


class RunFunctionTests(unittest.TestCase):
    def test_inline_text_returns_ranked_topics(self):
        results = run(["Bitcoin liquidity"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["kind"], "text")
        self.assertEqual(results[0]["source"], "<inline>")
        self.assertGreaterEqual(results[0]["topics"][0]["count"], 1)

    def test_file_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("El Congreso de los Diputados debatió el IVA", encoding="utf-8")
            results = run([str(path)])
        self.assertEqual(results[0]["kind"], "file")
        self.assertEqual(results[0]["topics"][0]["topic"], "spain")

    def test_file_cp1252_encoding_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.txt"
            path.write_bytes(
                "El Congreso de los Diputados debatió el IVA".encode("cp1252")
            )
            results = run([str(path)])
        self.assertEqual(
            results[0]["topics"][0]["matched"],
            ["congreso de los diputados", "iva"],
        )

    def test_keyword_weight_one_keeps_scores_bounded(self):
        results = run(["Bitcoin liquidity"], keyword_weight=1.0)
        self.assertGreater(len(results[0]["topics"]), 0)
        for topic in results[0]["topics"]:
            self.assertLessEqual(topic["score"], 1.0)

    def test_scorer_choice_changes_factory(self):
        run(["Bitcoin"], scorer_factory=KeywordTopicScorer, k=1)
        run(["Bitcoin"], scorer_factory=TFIDFTopicScorer, k=1)

    def test_result_is_json_serializable(self):
        results = run(["Bitcoin liquidity"])
        json.dumps(results)  # must not raise


class MainTests(unittest.TestCase):
    def test_main_returns_zero(self):
        self.assertEqual(main(["Bitcoin liquidity", "--k", "2"]), 0)

    def test_main_json_output(self):
        code = main(["Bitcoin", "--json"])
        self.assertEqual(code, 0)

    def test_main_rejects_bad_k(self):
        with self.assertRaises(SystemExit):
            main(["Bitcoin", "--k", "0"])

    def test_main_rejects_bad_weight(self):
        with self.assertRaises(SystemExit):
            main(["Bitcoin", "--keyword-weight", "2.0"])


if __name__ == "__main__":
    unittest.main()
