import json
import sys
import time
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.agents.react_agent import run_react_agent
from src.llm.model_config import ModelConfig


QUESTIONS_PATH = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"
RESULTS_PATH = PROJECT_ROOT / "data" / "eval" / "results_s2.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    questions = load_jsonl(QUESTIONS_PATH)

    if RESULTS_PATH.exists():
        RESULTS_PATH.unlink()

    config = ModelConfig(
        name="ministral-3:8b-cloud",
        temperature=0.0,
        top_p=0.9,
        num_ctx=8192,
    )

    for item in questions:
        question_id = item["id"]
        question = item["question"]

        print()
        print("=" * 100)
        print(f"{question_id}: {question}")

        started = time.perf_counter()

        try:
            run = run_react_agent(
                question=question,
                max_iterations=6,
                config=config,
                debug=False,
            )

            answer = run.answer

            latency_seconds = time.perf_counter() - started

            result = {
                "id": question_id,
                "type": item.get("type"),
                "question": question,
                "expected_tools": item.get("expected_tools", []),
                "should_abstain": item.get("should_abstain"),
                "expected_answer_points": item.get("expected_answer_points", []),
                "expected_citation_doc_ids": item.get("expected_citation_doc_ids", []),
                "system": "S2_react_agent",
                "model": config.name,
                "answer": answer.model_dump(),
                "tool_calls": run.tool_calls,
                "iterations": run.iterations,
                "latency_seconds": latency_seconds,
                "error": None,
                "timestamp": datetime.utcnow().isoformat(),
            }

            print(json.dumps(answer.model_dump(), ensure_ascii=False, indent=2))
            print(f"Latency: {latency_seconds:.2f}s")

        except Exception as exc:
            latency_seconds = time.perf_counter() - started

            result = {
                "id": question_id,
                "type": item.get("type"),
                "question": question,
                "expected_tools": item.get("expected_tools", []),
                "should_abstain": item.get("should_abstain"),
                "expected_answer_points": item.get("expected_answer_points", []),
                "expected_citation_doc_ids": item.get("expected_citation_doc_ids", []),
                "system": "S2_react_agent",
                "model": config.name,
                "answer": None,
                "latency_seconds": latency_seconds,
                "error": str(exc),
                "timestamp": datetime.utcnow().isoformat(),
                "tool_calls": [],
                "iterations": None,
            }

            print("ERROR:", exc)

        append_jsonl(RESULTS_PATH, result)

    print()
    print("=" * 100)
    print(f"Saved results to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
