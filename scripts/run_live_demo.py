from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from src.agents.baseline import answer_without_tools
from src.agents.multi_agent import run_multi_agent
from src.agents.react_agent import run_react_agent
from src.llm.model_config import ModelConfig
from src.llm.usage import reset_usage, summarize_usage


OUTPUT_PATH = PROJECT_ROOT / "data" / "eval" / "live_demo_outputs.jsonl"
PRETTY_OUTPUT_PATH = PROJECT_ROOT / "data" / "eval" / "live_demo_outputs.pretty.json"

DEMO_CASES = [
    {
        "case": "successful_case",
        "system": "S2",
        "question": (
            "If a company has worldwide annual turnover of 120,000,000 EUR, "
            "what is the maximum AI Act fine for prohibited AI practices?"
        ),
    },
    {
        "case": "failure_case",
        "system": "S3",
        "question": "What are penalties under the AI Act?",
        "expected_failure": "Multi-agent critic can over-abstain on broad answerable legal questions.",
    },
    {
        "case": "abstention_case",
        "system": "S2",
        "question": "What fine did the AI Act impose on Company X in 2026?",
    },
]


def run_case(case: dict[str, Any], config: ModelConfig) -> dict[str, Any]:
    reset_usage()
    started = time.perf_counter()
    tool_calls: list[dict[str, Any]] = []
    iterations = None

    if case["system"] == "S0":
        answer = answer_without_tools(question=case["question"], config=config)
    elif case["system"] == "S3":
        run = run_multi_agent(question=case["question"], config=config, debug=False)
        answer = run.answer
        tool_calls = run.tool_calls
        iterations = run.iterations
    else:
        run = run_react_agent(
            question=case["question"],
            max_iterations=6,
            config=config,
            debug=False,
        )
        answer = run.answer
        tool_calls = run.tool_calls
        iterations = run.iterations

    latency_seconds = time.perf_counter() - started

    return {
        "case": case["case"],
        "system": case["system"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": config.name,
        "question": case["question"],
        "expected_failure": case.get("expected_failure"),
        "answer": answer.model_dump(),
        "tool_calls": tool_calls,
        "iterations": iterations,
        "latency_seconds": latency_seconds,
        "usage": summarize_usage(),
    }


def main() -> None:
    model_name = os.getenv("OLLAMA_MODEL", "ministral-3:8b-cloud")
    config = ModelConfig(name=model_name)
    rows = [run_case(case, config) for case in DEMO_CASES]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with PRETTY_OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)

    print("=" * 100)
    print("LIVE DEMO JSON OUTPUTS")
    print("=" * 100)
    for row in rows:
        print(json.dumps(row, ensure_ascii=False, indent=2))
    print("=" * 100)
    print(f"Saved live demo outputs to {OUTPUT_PATH}")
    print(f"Saved pretty live demo outputs to {PRETTY_OUTPUT_PATH}")
    print("=" * 100)


if __name__ == "__main__":
    main()
