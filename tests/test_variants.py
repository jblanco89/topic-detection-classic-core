"""Tests for core.variants: conservative morphological variant generation."""

import unittest

from core.variants import generate_word_variants, is_single_token


class IsSingleTokenTests(unittest.TestCase):
    def test_single_word(self):
        self.assertTrue(is_single_token("bitcoin"))

    def test_phrase_and_hyphen_are_not(self):
        self.assertFalse(is_single_token("large language model"))
        self.assertFalse(is_single_token("stop-loss"))


class GenerateWordVariantsTests(unittest.TestCase):
    def test_english_plural_s(self):
        self.assertIn("tokens", generate_word_variants("token"))
        self.assertIn("banks", generate_word_variants("bank"))

    def test_english_plural_consonant_y_ies(self):
        self.assertIn("embassies", generate_word_variants("embassy"))

    def test_english_plural_sibilant_es(self):
        self.assertIn("taxes", generate_word_variants("tax"))

    def test_english_irregular_plurals(self):
        self.assertIn("children", generate_word_variants("child"))
        self.assertIn("people", generate_word_variants("person"))

    def test_english_verb_forms(self):
        variants = generate_word_variants("finance")
        self.assertIn("financing", variants)
        self.assertIn("financed", variants)

    def test_english_ing_drops_final_e(self):
        self.assertIn("trading", generate_word_variants("trade"))
        self.assertIn("rating", generate_word_variants("rate"))

    def test_no_plural_for_common_ambiguous_bases(self):
        self.assertNotIn("capitals", generate_word_variants("capital"))
        self.assertNotIn("turkeys", generate_word_variants("turkey"))
        self.assertNotIn("jordans", generate_word_variants("jordan"))
        self.assertNotIn("llamas", generate_word_variants("llama"))
        self.assertNotIn("prompts", generate_word_variants("prompt"))
        self.assertNotIn("grants", generate_word_variants("grant"))
        self.assertNotIn("biases", generate_word_variants("bias"))

    def test_spanish_plural_rules_are_independent_of_english_denylist(self):
        self.assertIn("capitales", generate_word_variants("capital"))
        self.assertIn("gases", generate_word_variants("gas"))

    def test_no_verb_for_common_ambiguous_bases(self):
        self.assertNotIn("capitaled", generate_word_variants("capital"))
        self.assertNotIn("capitaling", generate_word_variants("capital"))
        self.assertNotIn("gased", generate_word_variants("gas"))
        self.assertNotIn("gasing", generate_word_variants("gas"))
        self.assertNotIn("interesting", generate_word_variants("interest"))
        self.assertNotIn("marketing", generate_word_variants("market"))
        self.assertNotIn("balanced", generate_word_variants("balance"))
        self.assertNotIn("mastered", generate_word_variants("master"))
        self.assertNotIn("prompted", generate_word_variants("prompt"))
        self.assertNotIn("granted", generate_word_variants("grant"))
        self.assertNotIn("exchanging", generate_word_variants("exchange"))
        self.assertNotIn("biased", generate_word_variants("bias"))

    def test_plural_still_generated_for_degree_master(self):
        # "masters" (Master's degree) is kept; only verb forms are denied
        self.assertIn("masters", generate_word_variants("master"))

    def test_spanish_plural_vowel_s(self):
        self.assertIn("tasas", generate_word_variants("tasa"))
        self.assertIn("migraciones", generate_word_variants("migracion"))

    def test_spanish_plural_consonant_es(self):
        self.assertIn("mujeres", generate_word_variants("mujer"))

    def test_spanish_plural_z_ces(self):
        self.assertIn("luces", generate_word_variants("luz"))

    def test_spanish_plural_unchanged_for_s_x(self):
        variants = generate_word_variants("crisis")
        self.assertNotIn("crisises", variants)
        self.assertNotIn("crises", variants)

    def test_phrase_terms_get_no_variants(self):
        self.assertEqual(generate_word_variants("large language model"), [])

    def test_hyphenated_terms_get_no_variants(self):
        self.assertEqual(generate_word_variants("stop-loss"), [])

    def test_short_words_get_no_variants(self):
        self.assertEqual(generate_word_variants("ai"), [])

    def test_never_generates_the_word_itself(self):
        self.assertNotIn("bitcoin", generate_word_variants("bitcoin"))

    def test_variants_are_sorted(self):
        variants = generate_word_variants("bank")
        self.assertEqual(variants, sorted(variants))


if __name__ == "__main__":
    unittest.main()
