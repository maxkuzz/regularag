import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.tools.wikipedia import wikipedia_summary


def main() -> None:
    queries = [
        "General Data Protection Regulation",
        "Artificial Intelligence Act",
        "European Data Protection Board",
        "",
        "Some completely nonexistent page regularag test 123456",
    ]

    for query in queries:
        print("=" * 100)
        print("Query:", repr(query))
        result = wikipedia_summary(query)
        print("Title:", result["title"])
        print("URL:", result["url"])
        print("Error:", result["error"])
        print("Summary:", (result["summary"] or "")[:700])


if __name__ == "__main__":
    main()