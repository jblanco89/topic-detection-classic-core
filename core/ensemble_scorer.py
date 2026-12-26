"""Ensemble topic scorer: blends keyword (coverage) and TF-IDF (cosine) scores.

The two sub-scorers produce scores on different scales -- keyword coverage is a
0..1 fraction of owned concepts, TF-IDF cosine is typically 0..~0.3. The ensemble
max-normalizes each sub-scorer's values over its present topics before blending,
so both contribute comparably. Topics absent from a sub-scorer contribute 0.
"""

from typing import Dict, List

from core.keyword_scorer import KeywordTopicScorer
from core.tfidf_scorer import TFIDFTopicScorer
from core.topic_scorer import TopicIndex, TopicScore, TopicScorer


class EnsembleTopicScorer(TopicScorer):
    """Weighted blend of keyword and TF-IDF scores with normalized weights."""

    def __init__(
        self,
        index: TopicIndex,
        keyword_weight: float = 0.5,
        tfidf_weight: float = 0.5,
    ) -> None:
        if not (
            0.0 <= keyword_weight <= 1.0 and 0.0 <= tfidf_weight <= 1.0
        ):
            raise ValueError("keyword_weight and tfidf_weight must be in [0, 1]")
        total_weight = keyword_weight + tfidf_weight
        if total_weight <= 0:
            raise ValueError("keyword_weight + tfidf_weight must be positive")
        self._index = index
        self._keyword_weight = keyword_weight / total_weight
        self._tfidf_weight = tfidf_weight / total_weight
        self._keyword = KeywordTopicScorer(index)
        self._tfidf = TFIDFTopicScorer(index)

    @staticmethod
    def _max_normalize(values: Dict[str, float]) -> Dict[str, float]:
        if not values:
            return {}
        max_value = max(values.values())
        if max_value <= 0.0:
            return {topic: 0.0 for topic in values}
        return {topic: value / max_value for topic, value in values.items()}

    def score(self, text: str) -> List[TopicScore]:
        text = text or ""
        keyword_scores = {s.topic: s for s in self._keyword.score(text)}
        tfidf_scores = {s.topic: s for s in self._tfidf.score(text)}

        keyword_norm = self._max_normalize(
            {topic: s.score for topic, s in keyword_scores.items()}
        )
        tfidf_norm = self._max_normalize(
            {topic: s.score for topic, s in tfidf_scores.items()}
        )

        topics = set(keyword_scores) | set(tfidf_scores)
        if not topics:
            return []

        results: List[TopicScore] = []
        for topic in topics:
            combined = (
                self._keyword_weight * keyword_norm.get(topic, 0.0)
                + self._tfidf_weight * tfidf_norm.get(topic, 0.0)
            )
            matched = set()
            if topic in keyword_scores:
                matched.update(keyword_scores[topic].matched_terms)
            if topic in tfidf_scores:
                matched.update(tfidf_scores[topic].matched_terms)

            owned = self._index.topic_concepts.get(topic, frozenset())
            count = len(matched)
            coverage = count / len(owned) if owned else 0.0
            results.append(
                TopicScore(
                    topic=topic,
                    coverage=coverage,
                    count=count,
                    score=combined,
                    matched_terms=tuple(sorted(matched)),
                )
            )

        # Deterministic ranking: topic name breaks ties, so the order no longer
        # depends on set iteration / PYTHONHASHSEED.
        results.sort(key=lambda s: (-s.score, -s.count, s.topic))
        return results
