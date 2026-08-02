"""Public facade for topic detection.

Typical usage::

    from jargon_data import JARGON, TOPICS
    from core.topic_filter import TopicFilter

    filt = TopicFilter.from_topics(TOPICS, JARGON)
    scores = filt.score(text)                       # all present topics, ranked
    top = filt.select_top(text, k=3)                # most present topics
"""

from typing import Callable, Iterable, List, Mapping, Optional, Tuple

from core.keyword_scorer import KeywordTopicScorer, build_index as _build_keyword_index
from core.tfidf_scorer import TFIDFTopicScorer
from core.topic_scorer import TopicIndex, TopicScore, TopicScorer

ScorerFactory = Callable[[TopicIndex], TopicScorer]


class TopicFilter:
    """Detects which topics are present in a text and ranks the most present."""

    def __init__(self, scorer: TopicScorer, index: TopicIndex) -> None:
        self._scorer = scorer
        self._index = index

    @classmethod
    def from_topics(
        cls,
        topics: Mapping[str, Iterable[str]],
        jargon: Optional[Mapping[str, str]] = None,
        scorer_factory: ScorerFactory = KeywordTopicScorer,
    ) -> "TopicFilter":
        index = _build_keyword_index(topics, jargon)
        return cls(scorer_factory(index), index)

    @property
    def topics(self) -> Tuple[str, ...]:
        return self._index.topics

    @property
    def scorer(self) -> TopicScorer:
        return self._scorer

    def score(self, text: str) -> List[TopicScore]:
        """All topics present in ``text``, ranked by coverage then count."""
        return self._scorer.score(text)

    def present_topics(
        self,
        text: str,
        min_coverage: float = 0.0,
        min_count: int = 1,
        min_score: float = 0.0,
    ) -> List[TopicScore]:
        """Present topics filtered by minimum coverage, match count and/or score."""
        return [
            s
            for s in self._scorer.score(text)
            if s.coverage >= min_coverage and s.count >= min_count and s.score >= min_score
        ]

    def select_top(
        self,
        text: str,
        k: int = 1,
        min_coverage: float = 0.0,
        min_count: int = 1,
        min_score: float = 0.0,
    ) -> List[TopicScore]:
        """The ``k`` most present topics, after applying presence thresholds."""
        return self.present_topics(text, min_coverage, min_count, min_score)[:k]


def build_index(
    topics: Mapping[str, Iterable[str]],
    jargon: Optional[Mapping[str, str]] = None,
) -> TopicIndex:
    """Build a normalized TopicIndex (re-exported convenience)."""
    return _build_keyword_index(topics, jargon)
