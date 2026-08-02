"""Tests for core.keyword_scorer and the index builder."""

import unittest

from core.keyword_scorer import KeywordTopicScorer, build_index


SIMPLE_TOPICS = {
    "crypto": ["Bitcoin", "near", "NEAR", "exchange", "liquidity"],
    "finance": ["interest rate", "exchange", "inflation"],
}


class BuildIndexTests(unittest.TestCase):
    def test_concepts_dedupe_word_and_acronym_forms(self):
        index = build_index(SIMPLE_TOPICS)
        # "near" and "NEAR" fold to the same concept key
        concept = index.concepts["near"]
        self.assertIn("near", concept.word_terms)
        self.assertIn("NEAR", concept.acro_terms)

    def test_shared_terms_attributed_to_all_topics(self):
        index = build_index(SIMPLE_TOPICS)
        self.assertIn("finance", index.concepts["exchange"].topics)
        self.assertIn("crypto", index.concepts["exchange"].topics)

    def test_jargon_enrichment_adds_translations(self):
        jargon = {"intercambio": "exchange"}
        index = build_index({"crypto": ["intercambio"]}, jargon=jargon)
        self.assertIn("exchange", index.concepts)

    def test_jargon_enrichment_ignores_missing_keys(self):
        index = build_index({"crypto": ["Bitcoin"]}, jargon={"foo": "bar"})
        self.assertIn("bitcoin", index.concepts)

    def test_topic_size(self):
        index = build_index(SIMPLE_TOPICS)
        # "near" + "NEAR" dedupe into one concept
        self.assertEqual(index.topic_size("crypto"), 4)
        self.assertEqual(index.topic_size("finance"), 3)


class KeywordScorerTests(unittest.TestCase):
    def setUp(self):
        self.index = build_index(SIMPLE_TOPICS)
        self.scorer = KeywordTopicScorer(self.index)

    def _topics(self, text):
        return {s.topic: s for s in self.scorer.score(text)}

    def test_matches_both_languages_and_forms(self):
        scores = self._topics("Bitcoin near liquidity")
        self.assertEqual(scores["crypto"].count, 3)
        self.assertAlmostEqual(scores["crypto"].coverage, 3 / 4)

    def test_word_and_acronym_forms_both_match(self):
        self.assertIn("crypto", self._topics("NEAR"))
        self.assertIn("crypto", self._topics("near"))
        self.assertEqual(self._topics("NEAR")["crypto"].count, 1)

    def test_shared_concept_is_counted_once(self):
        # "NEAR" (acronym) and "near" (word form) are one concept -> one count
        scores = self._topics("NEAR near")
        self.assertEqual(scores["crypto"].count, 1)

    def test_lowercase_is_not_the_acronym_form(self):
        # a pure-acronym concept (no word form) matches only when uppercase
        index = build_index({"crypto": ["BTC"]})
        scores = {s.topic: s for s in KeywordTopicScorer(index).score("btc BTC")}
        self.assertEqual(scores["crypto"].count, 1)  # only "BTC" counted

    def test_coverage_ranking(self):
        # more matches in one topic should not exceed 1.0
        scores = self.scorer.score("interest rate interest rate inflation")
        self.assertLessEqual(scores[0].coverage, 1.0)

    def test_empty_text(self):
        self.assertEqual(self.scorer.score(""), [])

    def test_none_text_returns_empty(self):
        self.assertEqual(self.scorer.score(None), [])

    def test_ranked_by_score_then_count(self):
        scores = self.scorer.score("interest rate inflation exchange")
        self.assertEqual(scores[0].topic, "finance")
        self.assertEqual(scores[0].count, 3)


class VariantMatchingTests(unittest.TestCase):
    """Phase 1a: morphological variants match as extra surface forms."""

    def setUp(self):
        self.index = build_index({"demo": ["Migrant"], "fin": ["bank", "Finance"]})
        self.scorer = KeywordTopicScorer(self.index)

    def _topics(self, text):
        return {s.topic: s for s in self.scorer.score(text)}

    def test_plural_variant_matches(self):
        self.assertIn("demo", self._topics("Migrants arrive"))
        self.assertEqual(self._topics("Migrants arrive")["demo"].count, 1)

    def test_plural_variant_same_concept_not_double_counted(self):
        scores = self._topics("Migrant migrants")
        self.assertEqual(scores["demo"].count, 1)

    def test_variant_does_not_grow_coverage_denominator(self):
        self.assertEqual(self.index.topic_size("demo"), 1)

    def test_english_verb_variant_matches(self):
        self.assertIn("fin", self._topics("financing round"))

    def test_phrase_terms_get_no_variants(self):
        index = build_index({"ai": ["Large Language Model"]})
        self.assertNotIn("models", index.concepts["large language model"].word_terms)


class LowercaseAcronymTests(unittest.TestCase):
    """Phase 1b: lowercase acronyms match only with same-topic co-occurrence."""

    def test_lowercase_alone_does_not_fire(self):
        index = build_index({"ai": ["NEAR"]})
        scorer = KeywordTopicScorer(index)
        self.assertEqual(scorer.score("we live near the coast"), [])

    def test_lowercase_fires_with_context(self):
        index = build_index({"ai": ["NEAR", "model"]})
        scorer = KeywordTopicScorer(index)
        scores = {s.topic: s for s in scorer.score("near model")}
        self.assertEqual(scores["ai"].count, 2)

    def test_lowercase_acronym_uppercase_still_counts_once(self):
        index = build_index({"ai": ["NEAR", "model"]})
        scorer = KeywordTopicScorer(index)
        scores = {s.topic: s for s in scorer.score("NEAR near model")}
        self.assertEqual(scores["ai"].count, 2)

    def test_pure_acronym_lowercase_alone_does_not_fire(self):
        index = build_index({"crypto": ["BTC"]})
        scorer = KeywordTopicScorer(index)
        scores = {s.topic: s for s in scorer.score("btc")}
        self.assertNotIn("crypto", scores)


if __name__ == "__main__":
    unittest.main()
