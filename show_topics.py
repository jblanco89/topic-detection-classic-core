import sys

from jargon_data import TOPICS


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for topic in ("cryptocoins", "spain"):
        terms = TOPICS[topic]
        print("=" * 70)
        print(topic, "-", len(terms), "términos")
        print("=" * 70)
        print(", ".join(terms))
        print()


if __name__ == "__main__":
    main()
