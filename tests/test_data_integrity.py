"""Integrity checks for the production TOPICS and JARGON data."""

import unittest

from core.preprocessing import normalize_term
from jargon_data import DATA_VERSION, JARGON, TOPICS, compute_data_version


ALLOWED_EXTRA_TRANSLATIONS = {
    "basque government",
    "government of catalonia",
    "spaniard",
    "spaniards",
    "stop order",
}


class TopicDataIntegrityTests(unittest.TestCase):
    def test_data_version_matches_the_default_data(self):
        self.assertEqual(DATA_VERSION, compute_data_version(TOPICS, JARGON))
        self.assertTrue(DATA_VERSION.startswith("sha256:"))
        reversed_topics = dict(reversed(list(TOPICS.items())))
        reversed_jargon = dict(reversed(list(JARGON.items())))
        self.assertEqual(
            DATA_VERSION,
            compute_data_version(reversed_topics, reversed_jargon),
        )

    def test_topic_terms_have_no_normalized_duplicates(self):
        for topic, terms in TOPICS.items():
            with self.subTest(topic=topic):
                normalized = [normalize_term(term) for term in terms]
                self.assertEqual(len(normalized), len(set(normalized)))

    def test_jargon_has_no_fully_orphaned_entries(self):
        topic_terms = {
            normalize_term(term)
            for terms in TOPICS.values()
            for term in terms
        }
        orphaned = {
            (key, value)
            for key, value in JARGON.items()
            if normalize_term(key) not in topic_terms
            and normalize_term(value) not in topic_terms
        }
        self.assertEqual(orphaned, set())

    def test_extra_jargon_translations_are_allowlisted(self):
        topic_terms = {
            normalize_term(term)
            for terms in TOPICS.values()
            for term in terms
        }
        topic_surfaces = {
            term for terms in TOPICS.values() for term in terms
        }
        extra_translations = {
            normalize_term(value)
            for key, value in JARGON.items()
            if key in topic_surfaces and normalize_term(value) not in topic_terms
        }
        self.assertEqual(extra_translations, ALLOWED_EXTRA_TRANSLATIONS)


if __name__ == "__main__":
    unittest.main()
