"""Tests for core.cli: argument handling, file/text/stdin inputs, JSON output."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.cli import main, run
from core.keyword_scorer import KeywordTopicScorer, build_index
from core.tfidf_scorer import TFIDFTopicScorer
from jargon_data import DATA_VERSION, compute_data_version


class RunFunctionTests(unittest.TestCase):
    def test_inline_text_returns_ranked_topics(self):
        results = run(["Bitcoin liquidity"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["kind"], "text")
        self.assertEqual(results[0]["source"], "<inline>")
        self.assertGreaterEqual(results[0]["topics"][0]["count"], 1)
        self.assertNotIn("meta", results[0])

    def test_default_index_is_cached_between_run_calls(self):
        with patch("core.cli._DEFAULT_INDEX", None), patch(
            "core.cli._DEFAULT_INDEX_SIGNATURE", None
        ), patch(
            "core.cli._DEFAULT_INDEX_DATA_VERSION", DATA_VERSION
        ), patch("core.cli.build_index", wraps=build_index) as build:
            run(["Bitcoin"])
            run(["Ethereum"])
        self.assertEqual(build.call_count, 1)

    def test_default_index_cache_invalidates_when_data_changes(self):
        topics = {"custom": ["alpha"]}
        with patch("core.cli.TOPICS", topics), patch(
            "core.cli.JARGON", {}
        ), patch("core.cli._DEFAULT_INDEX", None), patch(
            "core.cli._DEFAULT_INDEX_SIGNATURE", None
        ), patch(
            "core.cli._DEFAULT_INDEX_DATA_VERSION", DATA_VERSION
        ), patch("core.cli.build_index", wraps=build_index) as build:
            run(["alpha"], scorer_factory=KeywordTopicScorer)
            topics["custom"].append("beta")
            results = run(["beta"], scorer_factory=KeywordTopicScorer)
        self.assertEqual(build.call_count, 2)
        self.assertEqual(results[0]["topics"][0]["topic"], "custom")

    def test_run_metadata_contains_data_and_scoring_configuration(self):
        results = run(
            ["Bitcoin"],
            k=2,
            min_coverage=0.1,
            min_count=2,
            min_score=0.25,
            keyword_weight=0.7,
            include_meta=True,
        )
        metadata = results[0]["meta"]
        self.assertEqual(metadata["data_version"], DATA_VERSION)
        self.assertEqual(metadata["scorer"], "ensemble")
        self.assertEqual(metadata["keyword_weight"], 0.7)
        self.assertAlmostEqual(metadata["tfidf_weight"], 0.3)
        self.assertEqual(metadata["k"], 2)
        self.assertEqual(metadata["min_coverage"], 0.1)
        self.assertEqual(metadata["min_count"], 2)
        self.assertEqual(metadata["min_score"], 0.25)

    def test_run_metadata_hashes_custom_data(self):
        topics = {"demo": ["alpha"]}
        jargon = {}
        results = run(
            ["alpha"],
            scorer_factory=KeywordTopicScorer,
            topics=topics,
            jargon=jargon,
            include_meta=True,
        )
        metadata = results[0]["meta"]
        self.assertEqual(metadata["data_version"], compute_data_version(topics, jargon))
        self.assertNotEqual(metadata["data_version"], DATA_VERSION)
        self.assertEqual(metadata["scorer"], "keyword")
        self.assertIsNone(metadata["keyword_weight"])
        self.assertIsNone(metadata["tfidf_weight"])

    def test_inline_text_with_slash_is_not_treated_as_a_path(self):
        results = run(["US/China tensions raise market concerns"])
        self.assertEqual(results[0]["kind"], "text")

    def test_inline_text_with_dollar_amount_is_not_treated_as_a_path(self):
        results = run(["BTC($165.07M)"])
        self.assertEqual(results[0]["kind"], "text")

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

    def test_file_latin1_encoding_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.txt"
            path.write_bytes(b"Bitcoin \x81")
            results = run([str(path)])
        self.assertEqual(results[0]["topics"][0]["topic"], "cryptocoins")

    def test_missing_text_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.txt"
            with self.assertRaises(FileNotFoundError):
                run([str(path)])

    def test_missing_nested_file_with_unsupported_extension_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            run(["news/archive.csv"])

    def test_existing_unsupported_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "news.csv"
            path.write_text("Bitcoin", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported file extension"):
                run([str(path)])

    def test_scorer_factory_accepts_callable(self):
        results = run(
            ["Bitcoin"],
            scorer_factory=lambda index: KeywordTopicScorer(index),
            k=1,
        )
        self.assertEqual(results[0]["topics"][0]["topic"], "cryptocoins")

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

    def test_main_handles_streams_without_reconfigure(self):
        fake_stdin = io.StringIO()
        fake_stdout = io.StringIO()
        with patch("core.cli.sys.stdin", fake_stdin), patch(
            "core.cli.sys.stdout", fake_stdout
        ):
            self.assertEqual(main(["Bitcoin", "--json"]), 0)
        self.assertIn('"topic": "cryptocoins"', fake_stdout.getvalue())

    def test_main_meta_json_output(self):
        fake_stdout = io.StringIO()
        with patch("core.cli.sys.stdout", fake_stdout):
            self.assertEqual(main(["Bitcoin", "--json", "--meta"]), 0)
        payload = json.loads(fake_stdout.getvalue())
        self.assertEqual(payload[0]["meta"]["data_version"], DATA_VERSION)

    def test_main_meta_requires_json(self):
        with self.assertRaises(SystemExit) as exc:
            main(["Bitcoin", "--meta"])
        self.assertEqual(exc.exception.code, 2)

    def test_main_reports_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.txt"
            with self.assertRaises(SystemExit) as exc:
                main([str(path)])
        self.assertEqual(exc.exception.code, 2)

    def test_main_rejects_bad_k(self):
        with self.assertRaises(SystemExit):
            main(["Bitcoin", "--k", "0"])

    def test_main_rejects_bad_weight(self):
        with self.assertRaises(SystemExit):
            main(["Bitcoin", "--keyword-weight", "2.0"])


if __name__ == "__main__":
    unittest.main()
