"""Text/term normalization and boundary-aware matching helpers.

Term classes (used to avoid the classic false positives of naive matching):

* ``acronym``  -- single all-uppercase tokens (``BTC``, ``AI``, ``SAR``). Matched
  case-sensitively, whole-word, on the original (case-preserving) text, so ``AI``
  never matches inside ``said``/``rain``.
* ``word``/``phrase`` -- everything else (``near``, ``gold``, ``modelo de lenguaje
  grande``). Matched case-insensitively, whole-word, on the NFC + diacritic-folded
  text, so ``Near`` never matches inside ``nearly`` and ``política`` matches
  ``politica``.

All normalization applied to terms at index-build time is applied identically to
the input text at scoring time, so both sides fold consistently.
"""

import functools
import re
import unicodedata
from dataclasses import dataclass
from typing import FrozenSet, Mapping, Optional, Tuple

_TOKEN_RE = re.compile(r"\w+")
_APOSTROPHE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201b": "'",
        "\u02bc": "'",
        "\uff07": "'",
    }
)


def nfc(text: str) -> str:
    """Unicode NFC normalization (composition, e.g. é as a single codepoint)."""
    return unicodedata.normalize("NFC", text)


def fold_diacritics(text: str) -> str:
    """Strip combining marks so accented letters map to ASCII (á -> a)."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def normalize_term(term: str) -> str:
    """Canonical fold: NFC, diacritics, apostrophe variants and lowercase."""
    return fold_diacritics(nfc(term)).translate(_APOSTROPHE_TRANSLATION).lower()


def is_acronym(term: str) -> bool:
    """True for all-uppercase single tokens of length >= 2 (BTC, AI, NDVI)."""
    return (
        len(term) >= 2
        and term.isupper()
        and term.isalpha()
        and term.isascii()
    )


def _boundary_pattern(text: str) -> str:
    # Lookarounds instead of \b so terms like "IBEX 35" or "GPT-4" (which end in a
    # digit) still require a real boundary and cannot match inside longer tokens.
    # The trailing class also excludes "-" and "/" so a term never matches inside a
    # hyphen/slash-delimited compound (e.g. "gpt-4" does not match "gpt-4-turbo").
    return r"(?<!\w)" + re.escape(text) + r"(?![\w/-])"


@functools.lru_cache(maxsize=2048)
def _word_regex(term: str) -> re.Pattern:
    return re.compile(_boundary_pattern(term), re.IGNORECASE)


@functools.lru_cache(maxsize=2048)
def _acronym_regex(term: str) -> re.Pattern:
    return re.compile(_boundary_pattern(term))


def contains_word(term: str, folded_text: str) -> bool:
    """Case-insensitive whole-word match against folded text."""
    return _word_regex(term).search(folded_text) is not None


def contains_acronym(term: str, original_text: str) -> bool:
    """Case-sensitive whole-word match against the original text."""
    return _acronym_regex(term).search(original_text) is not None


def count_word(term: str, folded_text: str) -> int:
    """Number of case-insensitive whole-word occurrences in folded text."""
    return len(_word_regex(term).findall(folded_text))


def count_acronym(term: str, original_text: str) -> int:
    """Number of case-sensitive whole-word occurrences in the original text."""
    return len(_acronym_regex(term).findall(original_text))


@functools.lru_cache(maxsize=2048)
def term_tokens(term: str) -> Tuple[str, ...]:
    """The ``\\w+`` tokens inside a normalized term (used for phrase gating)."""
    return tuple(_TOKEN_RE.findall(term))


@dataclass(frozen=True)
class TextScan:
    """Tokenized view of the input text for one-pass concept matching.

    ``folded_counts`` / ``original_counts`` hold per-token counts of *unblocked*
    occurrences -- a token is blocked when the character after it is ``-`` or
    ``/``, which mirrors the ``(?![\w/-])`` boundary so ``near`` never matches
    inside ``near-far``. ``folded_all`` additionally keeps every token (blocked
    or not) so multi-token phrase terms can be cheaply gated before their
    regex runs.
    """

    original: str
    folded: str
    original_counts: Mapping[str, int]
    folded_counts: Mapping[str, int]
    folded_all: FrozenSet[str]


def scan_text(text: str) -> TextScan:
    """Tokenize the input once; ``folded_counts``/``original_counts`` by token.

    This is the O(L) tokenization behind Phase 1c: concept matching then does
    inverted-index lookups per token instead of one regex scan per concept.
    """
    original = nfc(text)
    folded = normalize_term(text)

    original_counts: dict = {}
    for m in _TOKEN_RE.finditer(original):
        token = m.group()
        if m.end() < len(original) and original[m.end()] in "-/":
            continue
        original_counts[token] = original_counts.get(token, 0) + 1

    folded_counts: dict = {}
    folded_all: set = set()
    for m in _TOKEN_RE.finditer(folded):
        token = m.group()
        folded_all.add(token)
        if m.end() < len(folded) and folded[m.end()] in "-/":
            continue
        folded_counts[token] = folded_counts.get(token, 0) + 1

    return TextScan(
        original=original,
        folded=folded,
        original_counts=original_counts,
        folded_counts=folded_counts,
        folded_all=frozenset(folded_all),
    )
