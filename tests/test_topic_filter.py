"""Tests for core.topic_filter: the public facade and its thresholds."""

import unittest

from core.keyword_scorer import KeywordTopicScorer
from core.tfidf_scorer import TFIDFTopicScorer
from core.topic_filter import TopicFilter, build_index

SIMPLE_TOPICS = {
    "crypto": ["Bitcoin", "exchange", "liquidity"],
    "finance": ["interest rate", "exchange", "inflation"],
}


class TopicFilterTests(unittest.TestCase):
    def setUp(self):
        self.filt = TopicFilter.from_topics(SIMPLE_TOPICS)

    def test_score_ranks_most_present_first(self):
        scores = self.filt.score("Bitcoin liquidity interest rate inflation")
        self.assertEqual(scores[0].topic, "crypto")
        self.assertEqual(scores[1].topic, "finance")

    def test_present_topics_min_coverage(self):
        # "exchange" alone is 1/3 coverage for crypto and 1/3 for finance
        results = self.filt.present_topics("exchange", min_coverage=0.4)
        self.assertEqual(results, [])

    def test_present_topics_min_count(self):
        results = self.filt.present_topics("Bitcoin inflation", min_count=2)
        self.assertEqual([s.topic for s in results], [])

    def test_present_topics_min_score(self):
        all_scores = self.filt.score("Bitcoin")
        threshold = all_scores[0].score + 0.01
        self.assertEqual(self.filt.present_topics("Bitcoin", min_score=threshold), [])

    def test_select_top_k(self):
        top1 = self.filt.select_top("Bitcoin liquidity interest rate inflation", k=1)
        self.assertEqual(len(top1), 1)
        self.assertEqual(top1[0].topic, "crypto")

    def test_scorer_factory_swaps_implementation(self):
        filt = TopicFilter.from_topics(
            SIMPLE_TOPICS, scorer_factory=TFIDFTopicScorer
        )
        self.assertIsInstance(filt.scorer, TFIDFTopicScorer)
        scores = filt.score("Bitcoin")
        self.assertEqual(scores[0].topic, "crypto")

    def test_from_topics_defaults_to_keyword(self):
        self.assertIsInstance(self.filt.scorer, KeywordTopicScorer)

    def test_build_index_reexport(self):
        index = build_index(SIMPLE_TOPICS)
        self.assertEqual(set(index.topics), {"crypto", "finance"})

    def test_topics_property(self):
        self.assertEqual(set(self.filt.topics), {"crypto", "finance"})


class RealDataIntegrationTests(unittest.TestCase):
    """End-to-end checks against the real jargon_data TOPICS/JARGON."""

    def setUp(self):
        from jargon_data import JARGON, TOPICS

        self.topics = TOPICS
        self.jargon = JARGON
        self.filt = TopicFilter.from_topics(TOPICS, JARGON)

    def _ranked_topics(self, text, k=5):
        return [s.topic for s in self.filt.select_top(text, k=k)]

    def test_crypto_english(self):
        self.assertEqual(
            self._ranked_topics(
                "Bitcoin and Ethereum rallied as BTC broke resistance on the exchange"
            )[0],
            "cryptocoins",
        )

    def test_crypto_spanish(self):
        self.assertEqual(
            self._ranked_topics("El precio de Bitcoin y Ethereum subió con fuerza")[0],
            "cryptocoins",
        )

    def test_crypto_tickers_match(self):
        self.assertIn(
            "cryptocoins",
            self._ranked_topics("Trump Media sold another 2,628 $BTC($165.07M)"),
        )
        self.assertEqual(
            self._ranked_topics("ETH and SOL lead the crypto rally")[0],
            "cryptocoins",
        )
        self.assertIn(
            "cryptocoins",
            self._ranked_topics("XRP and DOGE jumped after the announcement"),
        )

    def test_us_politics_international(self):
        self.assertIn(
            "international",
            self._ranked_topics(
                "TRUMP SELLS EARLY ACCESS TO HIS POSTS — FOR UP TO 100,000 PER MONTH"
            ),
        )
        self.assertIn("international", self._ranked_topics("The President called the election"))
        self.assertIn("international", self._ranked_topics("El Presidente convocó elecciones"))
        self.assertIn(
            "international", self._ranked_topics("White House denies the report")
        )
        self.assertEqual(
            self._ranked_topics("El Congreso de los Diputados debatió el IVA")[0],
            "spain",
        )

    def test_financing_spanish(self):
        self.assertEqual(
            self._ranked_topics(
                "La Reserva Federal sube los tipos de interés para frenar la inflación"
            )[0],
            "financing",
        )

    def test_spain_spanish(self):
        self.assertEqual(
            self._ranked_topics("El Congreso de los Diputados debatió el IVA")[0],
            "spain",
        )

    def test_geospatial_spanish(self):
        self.assertEqual(
            self._ranked_topics("El satélite Sentinel mide el NDVI tras la inundación")[0],
            "geospatial",
        )

    def test_international_middle_east_embassies(self):
        headline = (
            "U.S. Embassies across the Middle East including UAE, Qatar, Oman, Iraq, "
            "Jordan, Israel, Kuwait, Saudi Arabia, Bahrain and Egypt issue security "
            "alerts advising U.S. citizens"
        )
        ranked = self._ranked_topics(headline, k=2)
        self.assertIn("international", ranked)

    def test_international_middle_east_countries(self):
        for headline in (
            "Trump orders new attack on Iran",
            "strike in Syria",
            "troops to Afghanistan",
            "talks with Turkey",
            "escalation in Yemen",
        ):
            with self.subTest(headline=headline):
                self.assertEqual(
                    self._ranked_topics(headline, k=1)[0], "international"
                )

    def test_demographics_fertility_and_immigration(self):
        headline = (
            "Australia's fertility rate falls to 1.4 births per woman, a record low, "
            "although population continues to grow, driven now by immigration rather "
            "than births"
        )
        ranked = self._ranked_topics(headline, k=2)
        self.assertIn("demographics", ranked)

    def test_ai_english_acronym_not_substring(self):
        results = self._ranked_topics("the rain said we should move on", k=5)
        self.assertNotIn("ai", results)

    def test_ai_english(self):
        self.assertEqual(
            self._ranked_topics("A large language model produces text")[0], "ai"
        )

    def test_demographics_migrant_plural(self):
        headline = "Migrants and immigrants continue to cross the border"
        ranked = self._ranked_topics(headline, k=3)
        self.assertIn("demographics", ranked)

    def test_lowercase_acronym_with_context(self):
        ranked = self._ranked_topics("neural networks and ai", k=3)
        self.assertEqual(ranked[0], "ai")

    def test_lowercase_acronym_alone_still_does_not_fire(self):
        self.assertEqual(
            self._ranked_topics("we live near the coast", k=5),
            [],
        )

    def test_denylist_blocks_common_word_false_positives(self):
        cases = (
            ("Sports officials were biased in the final", "ai"),
            ("The committee granted permission to proceed", "research"),
            ("Farmers raise turkeys for Thanksgiving", "international"),
            ("He mastered the art of negotiation", "research"),
            ("They exchanged fire near the border", "cryptocoins"),
        )
        for headline, topic in cases:
            with self.subTest(headline=headline, topic=topic):
                self.assertNotIn(
                    topic, self._ranked_topics(headline, k=5), msg=headline
                )

    def test_capa_layer_removed_from_geospatial(self):
        for headline in ("layer cake recipe", "El pastel tenía varias capas de chocolate"):
            with self.subTest(headline=headline):
                self.assertNotIn(
                    "geospatial", self._ranked_topics(headline, k=5), msg=headline
                )

    def test_financing_gerund_in_financing_topic(self):
        for headline in (
            "The startup raised financing for expansion",
            "La financiación del proyecto sigue pendiente",
        ):
            with self.subTest(headline=headline):
                self.assertIn(
                    "financing", self._ranked_topics(headline, k=3), msg=headline
                )

    def test_capital_spanish_plural_matches_financing(self):
        self.assertIn(
            "financing",
            self._ranked_topics("Aumentan los capitales privados"),
        )

    def test_research_degree_matches_curly_apostrophe(self):
        headlines = (
            "She earned a Bachelor's Degree in economics",
            "She earned a Bachelor\u2019s Degree in economics",
        )
        for headline in headlines:
            with self.subTest(headline=headline):
                self.assertEqual(self._ranked_topics(headline)[0], "research")

    def test_empty_text(self):
        self.assertEqual(self.filt.select_top("", k=5), [])


if __name__ == "__main__":
    unittest.main()
