"""Shared types for topic detection: result objects, the scorer protocol, and the index.

The ``TopicScorer`` protocol is the extension point for future scorers (e.g. a
TF-IDF + cosine implementation per the text-similarity skill). Any scorer that
returns ``List[TopicScore]`` is a drop-in replacement behind ``TopicFilter``.
"""

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Mapping, Protocol, Tuple

from core.preprocessing import (
    contains_acronym,
    contains_word,
    count_acronym,
    count_word,
    normalize_term,
    scan_text,
    term_tokens,
)


@dataclass(frozen=True)
class TopicScore:
    """Result for a single topic: how present it is in the scored text.

    ``coverage`` and ``count`` are scorer-agnostic (fraction of owned concepts
    matched, and distinct matched concepts). ``score`` is the scalar used to rank
    topics -- coverage for the keyword scorer, cosine similarity for the TF-IDF
    scorer -- so consumers can sort uniformly on ``(score, count)``.
    """

    topic: str
    coverage: float
    count: int
    score: float = 0.0
    matched_terms: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.matched_terms, tuple):
            object.__setattr__(self, "matched_terms", tuple(self.matched_terms))


@dataclass
class Concept:
    """One normalized jargon concept and the term forms used to match it.

    A concept can carry both a case-insensitive form and an acronym form (e.g.
    ``Near``/``NEAR``), so a single concept is counted once however it is found.
    It may belong to several topics (e.g. ``cryptocurrency`` appears in both
    ``cryptocoins`` and ``financing``).
    """

    key: str
    word_terms: set = field(default_factory=set)
    acro_terms: set = field(default_factory=set)
    topics: list = field(default_factory=list)

    def matches(self, folded_text: str, original_text: str) -> bool:
        for term in self.word_terms:
            if contains_word(term, folded_text):
                return True
        for term in self.acro_terms:
            if contains_acronym(term, original_text):
                return True
        return False

    def count_occurrences(self, folded_text: str, original_text: str) -> int:
        """Total number of occurrences of this concept in the text.

        Summed across all surface forms (case-insensitive words and case-sensitive
        acronyms). Used by TF-IDF scoring to build a term-frequency vector.

        An acronym form whose folded spelling already appears in ``word_terms``
        (e.g. ``NEAR`` where ``near`` is a word form) is skipped: its occurrences
        were already counted by the case-insensitive word pass, so counting it
        again would double-count.
        """
        total = 0
        for term in self.word_terms:
            total += count_word(term, folded_text)
        for term in self.acro_terms:
            if normalize_term(term) in self.word_terms:
                continue
            total += count_acronym(term, original_text)
        return total


@dataclass(frozen=True)
class TopicIndex:
    """Prebuilt, normalized view of a TOPICS mapping.

    ``topic_concepts[topic]`` is the set of concept keys that topic owns; coverage
    for a topic is ``len(matched ∩ owned) / len(owned)``.

    The inverted structures make ``match()`` O(tokens + phrases) instead of the
    previous O(concepts x length) regex scan:

    * ``word_index[token]`` -- concept keys having a single-token word form.
    * ``acro_index[token]``  -- concept keys having a non-shadowed acronym form
      (an acronym whose folded spelling is also a word form is excluded, since
      the case-insensitive word pass already catches it).
    * ``folded_acro_index[token]`` -- folded acronym form -> keys, used for the
      Phase 1b contextual lowercase-acronym matching.
    * ``phrases[key]`` -- multi-token word forms of a concept plus the token set
      that must be present before its boundary regex is worth running.
    """

    topics: Tuple[str, ...]
    topic_concepts: Mapping[str, FrozenSet[str]]
    concepts: Mapping[str, Concept]
    word_index: Mapping[str, FrozenSet[str]] = field(default_factory=dict)
    acro_index: Mapping[str, FrozenSet[str]] = field(default_factory=dict)
    folded_acro_index: Mapping[str, FrozenSet[str]] = field(default_factory=dict)
    phrases: Mapping[str, Tuple[Tuple[str, FrozenSet[str]], ...]] = field(
        default_factory=dict
    )

    def topic_size(self, topic: str) -> int:
        return len(self.topic_concepts.get(topic, ()))

    def match(self, scan) -> Tuple[FrozenSet[str], Dict[str, int]]:
        """One-pass concept match over a ``TextScan``.

        Returns ``(matched keys, per-key occurrence counts)``. Counts sum across
        all surface forms of a concept (word, acronym and phrase), mirroring the
        old ``Concept.count_occurrences`` semantics. ``counts`` also includes
        Phase 1b lowercase-acronym hits so the TF-IDF scorer sees them too.
        """
        matched: set = set()
        counts: Dict[str, int] = {}

        for token, occurrences in scan.folded_counts.items():
            for key in self.word_index.get(token, ()):
                counts[key] = counts.get(key, 0) + occurrences
                matched.add(key)

        for token, occurrences in scan.original_counts.items():
            for key in self.acro_index.get(token, ()):
                counts[key] = counts.get(key, 0) + occurrences
                matched.add(key)

        for key, phrases in self.phrases.items():
            for phrase, required_tokens in phrases:
                if not required_tokens.issubset(scan.folded_all):
                    continue
                n = count_word(phrase, scan.folded)
                if n:
                    counts[key] = counts.get(key, 0) + n
                    matched.add(key)

        self._match_lowercase_acronyms(scan, matched, counts)
        return frozenset(matched), counts

    def _match_lowercase_acronyms(self, scan, matched, counts) -> None:
        """Phase 1b: let an acronym match when its lowercase form is present.

        A lowercase surface (``ai``, ``near``) only counts if *another* concept
        of one of the acronym's topics is already matched, so a bare common word
        like ``near`` can never fire a topic on its own (AGENTS.md keeps the
        ``NEAR`` acronym while deliberately rejecting its word form).
        """
        for token, occurrences in scan.folded_counts.items():
            for key in self.folded_acro_index.get(token, ()):
                if key in matched:
                    continue
                for topic in self.concepts[key].topics:
                    if self.topic_concepts[topic].intersection(matched):
                        matched.add(key)
                        counts[key] = counts.get(key, 0) + occurrences
                        break


class TopicScorer(Protocol):
    """Interface every scorer must satisfy. See TopicFilter for the public API."""

    def score(self, text: str) -> List[TopicScore]:
        """Score ``text`` against all topics; return present topics, ranked."""
        ...
