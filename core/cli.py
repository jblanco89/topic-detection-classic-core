"""Command-line interface and batch processing for topic detection.

Each positional argument is treated as a file path if it exists with a supported
text extension, otherwise as raw text. ``-`` reads raw text from stdin.

Usage examples::

    python -m core.cli "Bitcoin broke resistance on the exchange"
    python -m core.cli --scorer tfidf --k 5 news.txt report.md
    cat article.txt | python -m core.cli - --json

Security: the CLI only reads text files and never executes anything; it is safe
to run on untrusted input. Output JSON is escaped (``ensure_ascii``-aware) so
untrusted text cannot inject control bytes into the printed document.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

from jargon_data import DATA_VERSION, JARGON, TOPICS, compute_data_version
from core.ensemble_scorer import EnsembleTopicScorer
from core.keyword_scorer import KeywordTopicScorer
from core.tfidf_scorer import TFIDFTopicScorer
from core.topic_filter import TopicFilter, build_index

SCORER_FACTORIES = {
    "keyword": KeywordTopicScorer,
    "tfidf": TFIDFTopicScorer,
    "ensemble": EnsembleTopicScorer,
}

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".rst", ".adoc"}
_DEFAULT_INDEX = None
_DEFAULT_INDEX_SIGNATURE = None
_DEFAULT_INDEX_DATA_VERSION = DATA_VERSION


def _is_text_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in TEXT_EXTENSIONS


def _read_text_file(path: Path) -> str:
    """Read a text file, falling back to cp1252/latin-1 for legacy encodings.

    UTF-8 is the canonical format; legacy Windows files in cp1252/latin-1 decode
    as garbage under strict UTF-8, so try those before giving up.
    """
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return raw.decode("cp1252")
        except UnicodeDecodeError:
            return raw.decode("latin-1")


def _read_input(item: str) -> Dict[str, str]:
    """Return ``{"source", "kind", "text"}`` for one CLI positional argument."""
    if item == "-":
        return {"source": "<stdin>", "kind": "text", "text": sys.stdin.read()}
    path = Path(item)
    try:
        path_exists = path.exists()
    except OSError:
        path_exists = False
    if path_exists:
        if not path.is_file():
            raise ValueError("input path is not a file: %s" % item)
        if not _is_text_file(path):
            raise ValueError(
                "unsupported file extension for %s; supported extensions: %s"
                % (item, ", ".join(sorted(TEXT_EXTENSIONS)))
            )
        return {
            "source": str(path),
            "kind": "file",
            "text": _read_text_file(path),
        }
    is_path_like = (
        path.suffix.lower() in TEXT_EXTENSIONS
        or path.is_absolute()
        or "\\" in item
        or item.startswith(("./", "../"))
        or bool(re.fullmatch(r"[^./\\]+\.[A-Za-z0-9]{1,8}", path.name))
    )
    if is_path_like:
        raise FileNotFoundError("input file not found: %s" % item)
    return {"source": "<inline>", "kind": "text", "text": item}


def _default_data_signature() -> tuple:
    return (
        tuple((topic, tuple(terms)) for topic, terms in TOPICS.items()),
        tuple(JARGON.items()),
    )


def _get_default_index():
    global _DEFAULT_INDEX, _DEFAULT_INDEX_SIGNATURE, _DEFAULT_INDEX_DATA_VERSION
    signature = _default_data_signature()
    if _DEFAULT_INDEX is None or signature != _DEFAULT_INDEX_SIGNATURE:
        _DEFAULT_INDEX = build_index(TOPICS, JARGON)
        _DEFAULT_INDEX_SIGNATURE = signature
        _DEFAULT_INDEX_DATA_VERSION = compute_data_version(TOPICS, JARGON)
    return _DEFAULT_INDEX


def _scorer_name(scorer_factory) -> str:
    for name, factory in SCORER_FACTORIES.items():
        if scorer_factory is factory:
            return name
    return getattr(scorer_factory, "__name__", type(scorer_factory).__name__)


def run(
    inputs: List[str],
    scorer_factory=EnsembleTopicScorer,
    k: int = 3,
    min_coverage: float = 0.0,
    min_count: int = 1,
    min_score: float = 0.0,
    keyword_weight: float = 0.5,
    topics: Optional[Dict] = None,
    jargon: Optional[Dict] = None,
    include_meta: bool = False,
) -> List[Dict]:
    """Score every input and return a JSON-serializable result list.

    Testable core of the CLI: performs no I/O beyond reading input text and
    returns plain dicts so callers can format or assert on them directly. The
    index for the module-level default data is cached and rebuilt if that data
    changes; custom data gets a fresh index for each call. ``include_meta`` adds
    data version and scorer configuration to each result without changing the
    default result schema.
    """
    uses_default_data = topics is None and jargon is None
    if uses_default_data:
        index = _get_default_index()
        data_version = _DEFAULT_INDEX_DATA_VERSION
    else:
        if topics is None:
            topics = TOPICS
        if jargon is None:
            jargon = JARGON
        if include_meta:
            topics = {
                topic: tuple(terms)
                for topic, terms in topics.items()
            }
            jargon = dict(jargon)
            data_version = compute_data_version(topics, jargon)
        index = build_index(topics, jargon)
    is_ensemble_class = isinstance(scorer_factory, type) and issubclass(
        scorer_factory, EnsembleTopicScorer
    )
    if is_ensemble_class:
        scorer = EnsembleTopicScorer(
            index,
            keyword_weight=keyword_weight,
            tfidf_weight=1.0 - keyword_weight,
        )
    else:
        scorer = scorer_factory(index)
    filt = TopicFilter(scorer, index)
    metadata = None
    if include_meta:
        is_ensemble = is_ensemble_class
        metadata = {
            "data_version": data_version,
            "scorer": _scorer_name(scorer_factory),
            "keyword_weight": keyword_weight if is_ensemble else None,
            "tfidf_weight": 1.0 - keyword_weight if is_ensemble else None,
            "k": k,
            "min_coverage": min_coverage,
            "min_count": min_count,
            "min_score": min_score,
        }

    results = []
    for item in inputs:
        source = _read_input(item)
        top = filt.select_top(
            source["text"],
            k=k,
            min_coverage=min_coverage,
            min_count=min_count,
            min_score=min_score,
        )
        result = {
            "source": source["source"],
            "kind": source["kind"],
            "topics": [
                {
                    "topic": s.topic,
                    "score": round(s.score, 6),
                    "coverage": round(s.coverage, 6),
                    "count": s.count,
                    "matched": list(s.matched_terms),
                }
                for s in top
            ],
        }
        if metadata is not None:
            result["meta"] = dict(metadata)
        results.append(result)
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="core.cli",
        description="Detect which jargon topics are present in text and rank them.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="text, '-' for stdin, or a path to a .txt/.md/.rst/.adoc file",
    )
    parser.add_argument(
        "--scorer",
        choices=sorted(SCORER_FACTORIES),
        default="ensemble",
        help="scorer to use (default: ensemble)",
    )
    parser.add_argument("--k", type=int, default=3, help="top-k topics per input")
    parser.add_argument("--min-coverage", type=float, default=0.0)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument(
        "--keyword-weight",
        type=float,
        default=0.5,
        help="ensemble: weight of the keyword sub-scorer (tfidf weight = 1 - this)",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    parser.add_argument(
        "--meta",
        action="store_true",
        help="include data version and scoring configuration in JSON output",
    )
    return parser


def _format_text(result: Dict) -> str:
    lines = ["source: %s" % result["source"]]
    if not result["topics"]:
        lines.append("  (no topics detected)")
        return "\n".join(lines)
    for rank, topic in enumerate(result["topics"], start=1):
        lines.append(
            "  %d. %s (score=%.3f coverage=%.3f count=%d)"
            % (
                rank,
                topic["topic"],
                topic["score"],
                topic["coverage"],
                topic["count"],
            )
        )
    return "\n".join(lines)


def _reconfigure_utf8(stream) -> None:
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is None:
        return
    try:
        reconfigure(encoding="utf-8")
    except (OSError, ValueError):
        pass


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.k < 1:
        parser.error("--k must be >= 1")
    if not 0.0 <= args.keyword_weight <= 1.0:
        parser.error("--keyword-weight must be in [0, 1]")
    if args.meta and not args.json:
        parser.error("--meta requires --json")

    # Windows consoles default to cp1252; force UTF-8 so UTF-8 piped input and
    # non-Latin characters in JSON output survive (see AGENTS.md).
    _reconfigure_utf8(sys.stdin)
    _reconfigure_utf8(sys.stdout)

    factory = SCORER_FACTORIES[args.scorer]
    try:
        results = run(
            args.inputs,
            scorer_factory=factory,
            k=args.k,
            min_coverage=args.min_coverage,
            min_count=args.min_count,
            min_score=args.min_score,
            keyword_weight=args.keyword_weight,
            include_meta=args.meta,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        print("\n\n".join(_format_text(result) for result in results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
