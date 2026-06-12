import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REVIEW_PATH = PROJECT_ROOT / "data" / "eval" / "manual_judge_review_template.csv"
QUESTIONS_PATH = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def main() -> None:
    with QUESTIONS_PATH.open("r", encoding="utf-8") as handle:
        total_s2_questions = sum(bool(line.strip()) for line in handle)

    with REVIEW_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    reviewed = [row for row in rows if parse_bool(row.get("reviewed", ""))]
    agreements = [
        parse_bool(row.get("judge_agrees", ""))
        for row in reviewed
    ]
    review_rate = len(reviewed) / total_s2_questions
    agreement_rate = sum(agreements) / len(agreements) if agreements else 0.0

    print(f"Reviewed decisions: {len(reviewed)}/{total_s2_questions} ({review_rate:.1%})")
    print(f"Judge agreement rate: {agreement_rate:.1%}")

    if review_rate < 0.20:
        print("WARNING: manually review at least 20% of S2 judge decisions.")


if __name__ == "__main__":
    main()
