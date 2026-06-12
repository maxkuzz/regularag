import json
import sys
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean, median

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

RESULTS_PATH = PROJECT_ROOT / "data" / "eval" / "results_s2.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "data" / "eval" / "summary_s2.json"


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []

    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {path}, line {line_number}: {exc}"
                ) from exc

    return rows


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def safe_average(values: list[float]) -> float | None:
    if not values:
        return None

    return float(mean(values))


def safe_median(values: list[float]) -> float | None:
    if not values:
        return None

    return float(median(values))


def extract_answer(row: dict) -> dict | None:
    answer = row.get("answer")

    if isinstance(answer, dict):
        return answer

    return None


def extract_actual_tools(row: dict) -> list[str]:
    tool_calls = row.get("tool_calls", [])

    if not isinstance(tool_calls, list):
        return []

    tools: list[str] = []

    for call in tool_calls:
        if isinstance(call, dict) and call.get("tool_name"):
            tools.append(str(call["tool_name"]))

    return tools


def has_tool_in_order(actual_tools: list[str], expected_tools: list[str]) -> bool:
    """
    Checks whether expected_tools appear as an ordered subsequence of actual_tools.

    Example:
    actual   = ["search_kb", "search_kb", "calculator"]
    expected = ["search_kb", "calculator"]
    result   = True
    """
    if not expected_tools:
        return True

    position = 0

    for tool in actual_tools:
        if position < len(expected_tools) and tool == expected_tools[position]:
            position += 1

    return position == len(expected_tools)


def main() -> None:
    rows = load_jsonl(RESULTS_PATH)

    total = len(rows)
    errors = [row for row in rows if row.get("error")]

    answered: list[dict] = []
    abstained: list[dict] = []

    expected_abstentions: list[dict] = []
    expected_answers: list[dict] = []
    unexpected_abstentions: list[dict] = []
    unexpected_answers: list[dict] = []

    confidences: list[float] = []
    latencies: list[float] = []

    tool_usage_counts: Counter[str] = Counter()
    tool_mismatches: list[dict] = []
    tool_order_mismatches: list[dict] = []
    tool_error_rows: list[dict] = []

    rows_by_type: dict[str, list[dict]] = defaultdict(list)

    for row in rows:
        row_type = row.get("type") or "unknown"
        rows_by_type[row_type].append(row)

        answer = extract_answer(row)
        should_abstain = row.get("should_abstain")

        latency = row.get("latency_seconds")
        if isinstance(latency, (int, float)):
            latencies.append(float(latency))

        actual_tools = extract_actual_tools(row)
        expected_tools = row.get("expected_tools", [])

        if not isinstance(expected_tools, list):
            expected_tools = []

        for tool_name in actual_tools:
            tool_usage_counts[tool_name] += 1

        actual_tool_set = set(actual_tools)
        expected_tool_set = set(expected_tools)

        missing_tools = sorted(expected_tool_set - actual_tool_set)
        extra_tools = sorted(actual_tool_set - expected_tool_set)

        if missing_tools:
            tool_mismatches.append(
                {
                    "id": row.get("id"),
                    "type": row.get("type"),
                    "question": row.get("question"),
                    "expected_tools": expected_tools,
                    "actual_tools": actual_tools,
                    "missing_tools": missing_tools,
                    "extra_tools": extra_tools,
                }
            )

        if expected_tools and not has_tool_in_order(actual_tools, expected_tools):
            tool_order_mismatches.append(
                {
                    "id": row.get("id"),
                    "type": row.get("type"),
                    "question": row.get("question"),
                    "expected_tools": expected_tools,
                    "actual_tools": actual_tools,
                }
            )

        for call in row.get("tool_calls", []) or []:
            if isinstance(call, dict) and call.get("error"):
                tool_error_rows.append(
                    {
                        "id": row.get("id"),
                        "question": row.get("question"),
                        "tool_name": call.get("tool_name"),
                        "arguments": call.get("arguments"),
                        "error": call.get("error"),
                    }
                )

        if not answer:
            continue

        confidence = answer.get("confidence")
        if isinstance(confidence, (int, float)):
            confidences.append(float(confidence))

        did_abstain = bool(answer.get("abstained"))

        if did_abstain:
            abstained.append(row)

            if should_abstain is True:
                expected_abstentions.append(row)
            elif should_abstain is False:
                unexpected_abstentions.append(row)

        else:
            answered.append(row)

            if should_abstain is False:
                expected_answers.append(row)
            elif should_abstain is True:
                unexpected_answers.append(row)

    type_summary: dict[str, dict] = {}

    for row_type, type_rows in sorted(rows_by_type.items()):
        type_total = len(type_rows)
        type_errors = [row for row in type_rows if row.get("error")]

        type_answered = []
        type_abstained = []
        type_unexpected_abstentions = []
        type_unexpected_answers = []

        for row in type_rows:
            answer = extract_answer(row)
            should_abstain = row.get("should_abstain")

            if not answer:
                continue

            did_abstain = bool(answer.get("abstained"))

            if did_abstain:
                type_abstained.append(row)
                if should_abstain is False:
                    type_unexpected_abstentions.append(row)
            else:
                type_answered.append(row)
                if should_abstain is True:
                    type_unexpected_answers.append(row)

        type_summary[row_type] = {
            "total": type_total,
            "answered": len(type_answered),
            "abstained": len(type_abstained),
            "errors": len(type_errors),
            "unexpected_abstentions": len(type_unexpected_abstentions),
            "unexpected_answers": len(type_unexpected_answers),
        }

    summary = {
        "total_questions": total,
        "answered": len(answered),
        "abstained": len(abstained),
        "errors": len(errors),
        "expected_answers": len(expected_answers),
        "expected_abstentions": len(expected_abstentions),
        "unexpected_abstentions": len(unexpected_abstentions),
        "unexpected_answers": len(unexpected_answers),
        "average_confidence": safe_average(confidences),
        "median_confidence": safe_median(confidences),
        "average_latency_seconds": safe_average(latencies),
        "median_latency_seconds": safe_median(latencies),
        "total_latency_seconds": sum(latencies) if latencies else None,
        "tool_usage_counts": dict(tool_usage_counts),
        "tool_mismatches_count": len(tool_mismatches),
        "tool_order_mismatches_count": len(tool_order_mismatches),
        "tool_errors_count": len(tool_error_rows),
        "by_type": type_summary,
        "unexpected_abstentions": [
            {
                "id": row.get("id"),
                "type": row.get("type"),
                "question": row.get("question"),
            }
            for row in unexpected_abstentions
        ],
        "unexpected_answers": [
            {
                "id": row.get("id"),
                "type": row.get("type"),
                "question": row.get("question"),
            }
            for row in unexpected_answers
        ],
        "tool_mismatches": tool_mismatches,
        "tool_order_mismatches": tool_order_mismatches,
        "tool_errors": tool_error_rows,
        "errors_list": [
            {
                "id": row.get("id"),
                "type": row.get("type"),
                "question": row.get("question"),
                "error": row.get("error"),
            }
            for row in errors
        ],
    }

    save_json(SUMMARY_PATH, summary)

    print("=" * 100)
    print("S2 Evaluation Summary")
    print("=" * 100)

    print(f"Total questions: {total}")
    print(f"Answered: {len(answered)}")
    print(f"Abstained: {len(abstained)}")
    print(f"Errors: {len(errors)}")
    print(f"Expected answers: {len(expected_answers)}")
    print(f"Expected abstentions: {len(expected_abstentions)}")
    print(f"Unexpected abstentions: {len(unexpected_abstentions)}")
    print(f"Unexpected answers: {len(unexpected_answers)}")

    if confidences:
        print(f"Average confidence: {safe_average(confidences):.3f}")
        print(f"Median confidence: {safe_median(confidences):.3f}")

    if latencies:
        print(f"Average latency: {safe_average(latencies):.2f}s")
        print(f"Median latency: {safe_median(latencies):.2f}s")
        print(f"Total latency: {sum(latencies):.2f}s")

    print()
    print("Tool usage:")
    if tool_usage_counts:
        for tool_name, count in sorted(tool_usage_counts.items()):
            print(f"- {tool_name}: {count}")
    else:
        print("- No tool calls found. Did you add tool_calls to results_s2.jsonl?")

    print()
    print(f"Tool mismatches: {len(tool_mismatches)}")
    for item in tool_mismatches:
        print(
            f"- {item['id']}: missing={item['missing_tools']} "
            f"actual={item['actual_tools']}"
        )

    print()
    print(f"Tool order mismatches: {len(tool_order_mismatches)}")
    for item in tool_order_mismatches:
        print(
            f"- {item['id']}: expected_order={item['expected_tools']} "
            f"actual={item['actual_tools']}"
        )

    print()
    print("Unexpected abstentions:")
    if unexpected_abstentions:
        for row in unexpected_abstentions:
            print(f"- {row.get('id')}: {row.get('question')}")
    else:
        print("- None")

    print()
    print("Unexpected answers:")
    if unexpected_answers:
        for row in unexpected_answers:
            print(f"- {row.get('id')}: {row.get('question')}")
    else:
        print("- None")

    print()
    print("Errors:")
    if errors:
        for row in errors:
            print(f"- {row.get('id')}: {row.get('error')}")
    else:
        print("- None")

    print()
    print("By type:")
    for row_type, stats in type_summary.items():
        print(
            f"- {row_type}: total={stats['total']}, "
            f"answered={stats['answered']}, "
            f"abstained={stats['abstained']}, "
            f"errors={stats['errors']}, "
            f"unexpected_abstentions={stats['unexpected_abstentions']}, "
            f"unexpected_answers={stats['unexpected_answers']}"
        )

    print()
    print(f"Saved summary to: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()