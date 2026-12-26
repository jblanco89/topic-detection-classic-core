"""Tests for core.ensemble_scorer: weighted keyword + TF-IDF blending."""

import unittest

from core.ensemble_scorer import EnsembleTopicScorer
from core.keyword_scorer import build_index

SIMPLE_TOPICS = {
    "crypto": ["Bitcoin", "exchange", "liquidity"],
    "finance": ["interest rate", "exchange", "inflation"],
}


class EnsembleScorerTests(unittest.TestCase):
    def setUp(self):
        self.index = build_index(SIMPLE_TOPICS)

    def test_empty_text(self):
        ens = EnsembleTopicScorer(self.index)
        self.assertEqual(ens.score(""), [])

    def test_weights_must_sum_to_positive(self):
        with self.assertRaises(ValueError):
            EnsembleTopicScorer(self.index, keyword_weight=0.0, tfidf_weight=0.0)

    def test_keyword_only_weight_ranks_like_keyword_scorer(self):
        ens = EnsembleTopicScorer(self.index, keyword_weight=1.0, tfidf_weight=0.0)
        scores = ens.score("Bitcoin liquidity exchange inflation")
        self.assertEqual(scores[0].topic, "crypto")
        self.assertEqual(scores[0].count, 3)

    def test_tfidf_only_weight_ranks_like_tfidf_scorer(self):
        ens = EnsembleTopicScorer(self.index, keyword_weight=0.0, tfidf_weight=1.0)
        scores = ens.score("Bitcoin liquidity exchange inflation")
        self.assertEqual(scores[0].topic, "crypto")

    def test_balanced_blend_preserves_best_topic(self):
        ens = EnsembleTopicScorer(self.index)
        scores = ens.score("Bitcoin liquidity exchange inflation")
        self.assertEqual(scores[0].topic, "crypto")

    def test_weights_not_summing_to_one_are_normalized(self):
        text = "Bitcoin liquidity exchange inflation"
        default_scores = EnsembleTopicScorer(self.index).score(text)
        scaled_scores = EnsembleTopicScorer(
            self.index, keyword_weight=0.25, tfidf_weight=0.25
        ).score(text)
        self.assertEqual(scaled_scores, default_scores)

    def test_score_within_0_and_1(self):
        ens = EnsembleTopicScorer(self.index)
        scores = ens.score("Bitcoin liquidity")
        for s in scores:
            self.assertGreaterEqual(s.score, 0.0)
            self.assertLessEqual(s.score, 1.0)

    def test_weights_must_be_in_range(self):
        with self.assertRaises(ValueError):
            EnsembleTopicScorer(self.index, keyword_weight=1.5, tfidf_weight=0.5)
        with self.assertRaises(ValueError):
            EnsembleTopicScorer(self.index, keyword_weight=0.5, tfidf_weight=-0.1)

    def test_tie_break_is_deterministic_by_topic(self):
        index = build_index({"alpha": ["x"], "beta": ["y"]})
        ens = EnsembleTopicScorer(index)
        order1 = [s.topic for s in ens.score("x y")]
        order2 = [s.topic for s in ens.score("x y")]
        self.assertEqual(order1, order2)
        self.assertEqual(order1, sorted(order1))  # tied topics sort by name


if __name__ == "__main__":
    unittest.main()
