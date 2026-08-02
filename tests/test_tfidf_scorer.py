"""Tests for core.tfidf_scorer: TF-IDF + cosine topic scoring."""

import math
import unittest

from core.tfidf_scorer import TFIDFTopicScorer
from core.keyword_scorer import build_index

SIMPLE_TOPICS = {
    "crypto": ["Bitcoin", "exchange", "liquidity"],
    "finance": ["interest rate", "exchange", "inflation"],
}


class TFIDFScorerTests(unittest.TestCase):
    def setUp(self):
        self.index = build_index(SIMPLE_TOPICS)
        self.scorer = TFIDFTopicScorer(self.index)

    def _topics(self, text):
        return {s.topic: s for s in self.scorer.score(text)}

    def test_matches_owned_concepts(self):
        scores = self._topics("Bitcoin liquidity")
        self.assertEqual(scores["crypto"].count, 2)
        self.assertEqual(scores["crypto"].coverage, 2 / 3)

    def test_shared_concept_gets_lower_idf(self):
        # "exchange" is shared by both topics -> lower idf than unique "Bitcoin"
        shared_idf = self.scorer._idf["exchange"]
        unique_idf = self.scorer._idf["bitcoin"]
        self.assertLess(shared_idf, unique_idf)

    def test_shared_term_ranks_both_owners(self):
        # "exchange" is shared by both topics; both owners must be present.
        # (Ranking order is intentionally not asserted: the topics are symmetric.)
        topics = self._topics("exchange")
        self.assertIn("crypto", topics)
        self.assertIn("finance", topics)

    def test_empty_text(self):
        self.assertEqual(self.scorer.score(""), [])

    def test_none_text_returns_empty(self):
        self.assertEqual(self.scorer.score(None), [])

    def test_repeated_term_dominates(self):
        # TF weighting: a heavily repeated term drives similarity toward the
        # topic that owns it, even when both topics have single concepts.
        index = build_index({"a": ["x"], "b": ["y"]})
        scorer = TFIDFTopicScorer(index)
        scores = {s.topic: s.score for s in scorer.score("x x x x x x y")}
        self.assertGreater(scores["a"], scores["b"])

    def test_unsmoothed_idf_keeps_count_and_score_consistent(self):
        # with unsmoothed IDF, df == num_topics -> idf == 0, so the shared
        # concept is dropped from the text vector. finance then has no hits and
        # must be absent, while crypto (bitcoin) keeps count > 0 AND score > 0.
        scorer = TFIDFTopicScorer(self.index, smooth_idf=False)
        scores = self._topics_with(scorer, "exchange Bitcoin")
        self.assertNotIn("finance", scores)
        self.assertIn("crypto", scores)
        self.assertGreater(scores["crypto"].count, 0)
        self.assertGreater(scores["crypto"].score, 0.0)

    def _topics_with(self, scorer, text):
        return {s.topic: s for s in scorer.score(text)}

    def test_score_bounded(self):
        scores = self.scorer.score("Bitcoin exchange inflation")
        for s in scores:
            self.assertGreaterEqual(s.score, 0.0)
            self.assertLessEqual(s.score, 1.0)

    def test_cosine_math(self):
        # hand-check: crypto vector = normalize({bitcoin:idf, exchange:idf, liquidity:idf})
        tv = self.scorer._topic_vectors["crypto"]
        b = tv["bitcoin"]
        self.assertAlmostEqual(b * b + tv["exchange"] ** 2 + tv["liquidity"] ** 2, 1.0)


if __name__ == "__main__":
    unittest.main()
