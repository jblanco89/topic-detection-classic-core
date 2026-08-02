"""TF-IDF + cosine topic scorer (upgrade path behind the TopicScorer protocol).

Builds a per-topic pseudo-document from the topic's own concepts and a smoothed
IDF over the topic corpus, then scores a text by cosine similarity between its
TF-IDF vector and each topic vector (the text-similarity skill, ch01/ch03).

Intuition (ch03): a concept that appears in only one topic (e.g. ``OTAN`` in
``international``) is highly discriminative and gets a high IDF weight, while a
concept shared across many topics (e.g. ``cryptocurrency`` in both ``cryptocoins``
and ``financing``) is down-weighted. Cosine then ranks the topics whose own terms
dominate the text's vector.
"""

import math
from typing import Dict, List

from core.preprocessing import scan_text
from core.topic_scorer import TopicIndex, TopicScore, TopicScorer


class TFIDFTopicScorer(TopicScorer):
    """Scores text by TF-IDF cosine similarity against per-topic pseudo-documents."""

    def __init__(self, index: TopicIndex, smooth_idf: bool = True) -> None:
        self._index = index
        self._idf: Dict[str, float] = {}
        self._topic_vectors: Dict[str, Dict[str, float]] = {}

        num_topics = max(1, len(index.topics))
        df: Dict[str, int] = {}
        for owned in index.topic_concepts.values():
            for key in owned:
                df[key] = df.get(key, 0) + 1

        for key in index.concepts:
            document_freq = df.get(key, 0)
            if smooth_idf:
                self._idf[key] = math.log((1 + num_topics) / (1 + document_freq)) + 1.0
            else:
                self._idf[key] = (
                    math.log(num_topics / document_freq) if document_freq else 0.0
                )

        for topic, owned in index.topic_concepts.items():
            vector = {key: self._idf[key] for key in owned}
            self._topic_vectors[topic] = self._l2_normalize(vector)

    @staticmethod
    def _l2_normalize(vector: Dict[str, float]) -> Dict[str, float]:
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm == 0.0:
            return vector
        return {key: value / norm for key, value in vector.items()}

    def score(self, text: str) -> List[TopicScore]:
        text = text or ""
        _matched, counts = self._index.match(scan_text(text))

        text_vector = {}
        for key, count in counts.items():
            idf = self._idf.get(key, 0.0)
            if idf <= 0.0:
                continue
            text_vector[key] = (1.0 + math.log(count)) * idf
        text_vector = self._l2_normalize(text_vector)

        # Only concepts that actually contribute to the score count as "matched";
        # keeps count/coverage consistent with score even with unsmoothed IDF,
        # where some concepts can get idf <= 0 and be dropped above.
        matched_global = set(text_vector)
        scores: List[TopicScore] = []
        for topic, topic_vector in self._topic_vectors.items():
            owned = self._index.topic_concepts[topic]
            similarity = 0.0
            for key, value in text_vector.items():
                if key in topic_vector:
                    similarity += value * topic_vector[key]

            hits = owned.intersection(matched_global)
            if not hits and similarity <= 0.0:
                continue

            scores.append(
                TopicScore(
                    topic=topic,
                    coverage=len(hits) / len(owned) if owned else 0.0,
                    count=len(hits),
                    score=similarity,
                    matched_terms=tuple(sorted(hits)),
                )
            )

        scores.sort(key=lambda s: (s.score, s.count), reverse=True)
        return scores
