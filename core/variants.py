"""Conservative morphological variant generation for single-token word terms.

Phase 1a of the news-filter roadmap: real headlines inflect terms that the
exact-word matcher would miss (``Migrants`` for ``Migrant``, ``tokens`` for
``token``, ``banco`` -> ``bancos``). Instead of changing the matcher, each
single-token word form in the index gets a small set of rule-derived *surface
forms* added to the same concept -- never to a new concept -- so coverage
denominators and concept counts are untouched.

Rules are deliberately conservative:

* only single-token all-word terms (``^\w+$``) get variants; phrases
  (``Large Language Model``) and acronyms (``BTC``) are never inflected;
* English plurals (``-s``/``-es``/``-ies`` + irregulars) and a few English verb
  forms (``-ed``/``-ing``), plus Spanish plurals (``-s``/``-es``/``-ces``);
* denylists remove bases whose rule-derived form is a common word with an
  unrelated meaning (``capital`` -> ``capitals``, ``interest`` ->
  ``interesting``), the main false-positive risk.

Both rule sets run over every word because the index is bilingual and no
reliable language tag exists per term; nonsense forms are harmless in practice
(the exact-word boundary still applies), while the denylists prevent the
plausible-but-wrong ones.
"""

import re
from typing import List, Set

_WORD_RE = re.compile(r"^\w+$")

# English plurals not derivable by the -s/-es/-ies rules.
_EN_IRREGULAR_PLURALS = {
    "child": {"children"},
    "man": {"men"},
    "woman": {"women"},
    "person": {"people"},
    "foot": {"feet"},
    "tooth": {"teeth"},
    "mouse": {"mice"},
    "goose": {"geese"},
}

# Bases whose rule-derived plural is a common word with an unrelated meaning
# (``turkeys`` the bird, ``jordans`` the shoes, ``llamas`` the animal,
# ``prompts``/``grants`` as verbs, ``biases`` in everyday Spanish/English).
_EN_NO_PLURAL = {
    "gas",
    "capital",
    "interest",
    "turkey",
    "jordan",
    "llama",
    "prompt",
    "grant",
    "bias",
}

# English bases that should not receive Spanish plural rules because the
# resulting forms are likely unrelated to the English source term.
_ES_NO_PLURAL = {
    "turkey",
    "jordan",
    "llama",
    "prompt",
    "grant",
    "bias",
}

# Bases whose rule-derived verb form is a common word with an unrelated meaning
# (``market`` -> ``marketing``, ``interest`` -> ``interesting``,
# ``balanced``/``mastered``/``prompted``/``granted``/``exchanging``/``biased``).
_EN_NO_VERB = {
    "gas",
    "capital",
    "interest",
    "market",
    "bond",
    "stock",
    "balance",
    "master",
    "prompt",
    "grant",
    "exchange",
    "bias",
}

_ES_IRREGULAR_PLURALS = {
    "gas": {"gases"},
}


def is_single_token(term: str) -> bool:
    """True when the normalized term is one run of word characters."""
    return _WORD_RE.match(term) is not None


def _en_plurals(word: str) -> Set[str]:
    irregular = _EN_IRREGULAR_PLURALS.get(word)
    if irregular is not None:
        return set(irregular)
    if word in _EN_NO_PLURAL:
        return set()
    if word.endswith("is"):
        return set()
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return {word + "es"}
    if word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
        return {word[:-1] + "ies"}
    return {word + "s"}


def _en_verbs(word: str) -> Set[str]:
    if word in _EN_NO_VERB:
        return set()
    forms: Set[str] = set()
    if word.endswith("e"):
        forms.add(word + "d")
    elif word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
        forms.add(word[:-1] + "ied")
    else:
        forms.add(word + "ed")
    if word.endswith("e") and not word.endswith(("ee", "ie", "oe", "ye")):
        forms.add(word[:-1] + "ing")
    else:
        forms.add(word + "ing")
    return forms


def _es_plurals(word: str) -> Set[str]:
    if word in _ES_NO_PLURAL:
        return set()
    irregular = _ES_IRREGULAR_PLURALS.get(word)
    if irregular is not None:
        return set(irregular)
    if word.endswith(("s", "x")):
        return set()
    if word.endswith("z"):
        return {word[:-1] + "ces"}
    if word[-1] in "aeiou":
        return {word + "s"}
    return {word + "es"}


def generate_word_variants(word: str) -> List[str]:
    """Inflected surface forms for one normalized single-token word form.

    Returns an empty list for phrases, acronyms and words shorter than 3 chars.
    """
    if len(word) < 3 or not is_single_token(word):
        return []
    variants: Set[str] = set()
    variants.update(_en_plurals(word))
    variants.update(_en_verbs(word))
    variants.update(_es_plurals(word))
    variants.discard(word)
    return sorted(variants)
