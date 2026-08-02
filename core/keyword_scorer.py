"""Keyword-based topic scorer (baseline) and the index builder.

Builds a normalized ``TopicIndex`` from a ``TOPICS`` mapping (optionally enriched
with the English translations from a ``JARGON`` ES->EN mapping) and scores text by
coverage-normalized overlap: for each topic, the fraction of its own concepts that
appear in the text. This is the Jaccard-style overlap of the text-similarity skill
applied to the topic lexicon.
"""

from typing import Iterable, List, Mapping, Optional

from core.preprocessing import is_acronym, nfc, normalize_term, scan_text, term_tokens
from core.topic_scorer import Concept, TopicIndex, TopicScore, TopicScorer
from core.variants import generate_word_variants, is_single_token


def build_index(
    topics: Mapping[str, Iterable[str]],
    jargon: Optional[Mapping[str, str]] = None,
) -> TopicIndex:
    """Build a normalized index from a TOPICS mapping.

    ``jargon`` (optional) is the ES->EN translation dict: any topic term that is a
    key in it gets its English value added to the same topic, improving recall.

    The built index is enriched in two ways (Phase 1):

    * every single-token word form gets conservative morphological variants
      (``Migrant`` -> ``Migrants``); and
    * the inverted lookups (``word_index``/``acro_index``/``phrases``) that power
      one-pass matching are precomputed.
    """
    concepts: dict = {}
    topic_concepts: dict = {}

    def add_term(topic: str, term: str) -> None:
        term = term.strip()
        if not term:
            return
        key = normalize_term(term)
        concept = concepts.get(key)
        if concept is None:
            concept = Concept(key=key)
            concepts[key] = concept
        if is_acronym(term):
            concept.acro_terms.add(nfc(term))
        else:
            concept.word_terms.add(key)
        if topic not in concept.topics:
            concept.topics.append(topic)
        topic_concepts.setdefault(topic, set()).add(key)

    for topic, terms in topics.items():
        for term in terms:
            add_term(topic, term)
            if jargon is not None:
                translated = jargon.get(term)
                if translated and translated.strip():
                    add_term(topic, translated)

    # Phase 1a: add morphological variants as extra surface forms (never new
    # concepts), so coverage denominators and concept counts are unchanged.
    for concept in concepts.values():
        variants: set = set()
        for word_form in concept.word_terms:
            variants.update(generate_word_variants(word_form))
        concept.word_terms.update(variants)

    # Phase 1c: inverted lookups for one-pass matching.
    word_index: dict = {}
    acro_index: dict = {}
    folded_acro_index: dict = {}
    phrases: dict = {}
    for key, concept in concepts.items():
        for word_form in concept.word_terms:
            if is_single_token(word_form):
                word_index.setdefault(word_form, set()).add(key)
            else:
                phrases.setdefault(key, []).append(
                    (word_form, frozenset(term_tokens(word_form)))
                )
        for acronym in concept.acro_terms:
            if normalize_term(acronym) in concept.word_terms:
                continue
            acro_index.setdefault(acronym, set()).add(key)
            folded_acro_index.setdefault(normalize_term(acronym), set()).add(key)

    return TopicIndex(
        topics=tuple(sorted(topic_concepts)),
        topic_concepts={
            topic: frozenset(keys) for topic, keys in topic_concepts.items()
        },
        concepts=concepts,
        word_index={token: frozenset(keys) for token, keys in word_index.items()},
        acro_index={token: frozenset(keys) for token, keys in acro_index.items()},
        folded_acro_index={
            token: frozenset(keys) for token, keys in folded_acro_index.items()
        },
        phrases={key: tuple(entry) for key, entry in phrases.items()},
    )


class KeywordTopicScorer(TopicScorer):
    """Scores text by coverage-normalized jargon-term overlap per topic."""

    def __init__(self, index: TopicIndex) -> None:
        self._index = index

    def score(self, text: str) -> List[TopicScore]:
        text = text or ""
        matched, _counts = self._index.match(scan_text(text))

        scores: List[TopicScore] = []
        for topic, owned in self._index.topic_concepts.items():
            if not owned:
                continue
            hits = owned.intersection(matched)
            if not hits:
                continue
            scores.append(
                TopicScore(
                    topic=topic,
                    coverage=len(hits) / len(owned),
                    count=len(hits),
                    score=len(hits) / len(owned),
                    matched_terms=tuple(sorted(hits)),
                )
            )

        scores.sort(key=lambda s: (s.score, s.count), reverse=True)
        return scores
