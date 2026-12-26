"""Tests for core.preprocessing: normalization and boundary-aware matching."""

import unittest

from core.preprocessing import (
    contains_acronym,
    contains_word,
    count_acronym,
    count_word,
    is_acronym,
    normalize_term,
    scan_text,
)


class NormalizeTermTests(unittest.TestCase):
    def test_lowercases(self):
        self.assertEqual(normalize_term("Bitcoin"), "bitcoin")

    def test_strips_diacritics(self):
        self.assertEqual(normalize_term("Política"), "politica")
        self.assertEqual(normalize_term("índice h"), "indice h")

    def test_normalizes_unicode(self):
        # composed vs decomposed é both fold to the same key
        self.assertEqual(normalize_term("é"), normalize_term("e\u0301"))


    def test_normalizes_typographic_apostrophes(self):
        expected = normalize_term("Bachelor's Degree")
        for apostrophe in ("\u2018", "\u2019", "\u201b", "\u02bc", "\uff07"):
            with self.subTest(apostrophe=apostrophe):
                self.assertEqual(
                    normalize_term("Bachelor%ss Degree" % apostrophe),
                    expected,
                )


class IsAcronymTests(unittest.TestCase):
    def test_uppercase_short_tokens_are_acronyms(self):
        self.assertTrue(is_acronym("AI"))
        self.assertTrue(is_acronym("BTC"))
        self.assertTrue(is_acronym("NDVI"))

    def test_mixed_and_lowercase_are_not(self):
        self.assertFalse(is_acronym("Bitcoin"))
        self.assertFalse(is_acronym("near"))
        self.assertFalse(is_acronym("GPT-4"))  # not pure alpha
        self.assertFalse(is_acronym("IBEX 35"))  # has a space


class WordBoundaryTests(unittest.TestCase):
    def test_ai_does_not_match_inside_words(self):
        self.assertFalse(contains_acronym("AI", "The rain said it"))

    def test_ai_matches_as_uppercase_word(self):
        self.assertTrue(contains_acronym("AI", "The AI Act"))

    def test_lowercase_ai_is_not_the_acronym(self):
        self.assertFalse(contains_acronym("AI", "ai model"))

    def test_near_not_nearly(self):
        self.assertTrue(contains_word("near", "we nearly missed near the map"))
        self.assertFalse(contains_word("near", "nearly"))

    def test_digit_ending_terms_need_real_boundary(self):
        self.assertTrue(contains_word("ibex 35", "the IBEX 35 rose"))
        self.assertFalse(contains_word("ibex 35", "IBEX 350 rose"))
        self.assertTrue(contains_word("gpt-4", "gpt-4"))
        self.assertFalse(contains_word("gpt-4", "gpt-4o"))

    def test_hyphenated_terms(self):
        self.assertTrue(contains_word("stop-loss", "use a stop-loss order"))
        self.assertFalse(contains_word("stop-loss", "stop loss order"))

    def test_slashed_terms(self):
        self.assertTrue(contains_word("p/e ratio", "the p/e ratio fell"))
        self.assertFalse(contains_word("p/e ratio", "the p/er ratio"))

    def test_boundary_at_string_start_and_end(self):
        self.assertTrue(contains_word("gold", "gold"))
        self.assertTrue(contains_word("gold", "gold."))
        self.assertTrue(contains_word("gold", ".gold"))

    def test_no_match_inside_hyphenated_compound(self):
        self.assertFalse(contains_word("gpt-4", "gpt-4-turbo"))
        self.assertFalse(contains_word("near", "near-far"))
        self.assertFalse(contains_word("ibex 35", "ibex 35-index"))


class CountTests(unittest.TestCase):
    def test_count_word_multiple(self):
        self.assertEqual(count_word("near", "near near near"), 3)

    def test_count_acronym_case_sensitive(self):
        self.assertEqual(count_acronym("AI", "AI said AI"), 2)
        self.assertEqual(count_acronym("AI", "ai said AI"), 1)


class TextScanTests(unittest.TestCase):
    """Phase 1c: the token scan must reproduce the boundary-regex behavior."""

    def _counts(self, text):
        return scan_text(text).folded_counts

    def test_single_token_word_counts(self):
        self.assertEqual(self._counts("Bitcoin bitcoin BTC")["bitcoin"], 2)

    def test_blocked_hyphenated_token_not_counted(self):
        # "near" must not match inside "near-far" (trailing (?![\w/-]))
        self.assertNotIn("near", self._counts("near-far"))
        self.assertIn("near", self._counts("near-far near"))

    def test_blocked_slashed_token_not_counted(self):
        self.assertNotIn("usd", self._counts("usd/eur rate"))

    def test_digit_ending_tokens_kept(self):
        self.assertIn("35", self._counts("the IBEX 35 rose"))

    def test_scan_matches_count_word_for_words(self):
        text = "near near near"
        scan = scan_text(text)
        self.assertEqual(scan.folded_counts["near"], count_word("near", scan.folded))

    def test_scan_matches_count_acronym_case_sensitively(self):
        scan = scan_text("AI said ai")
        self.assertEqual(scan.original_counts["AI"], 1)
        self.assertEqual(scan.original_counts["ai"], 1)

    def test_folded_all_includes_blocked_tokens_for_phrase_gating(self):
        scan = scan_text("gpt-4-turbo")
        self.assertIn("gpt", scan.folded_all)
        self.assertIn("4", scan.folded_all)

    def test_empty_text(self):
        scan = scan_text("")
        self.assertEqual(scan.folded_counts, {})
        self.assertEqual(scan.original_counts, {})


if __name__ == "__main__":
    unittest.main()
