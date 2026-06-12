from __future__ import annotations

import subprocess
import sys
import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "eval" / "observability_raw.jsonl"
RAW_SUMMARY_PATH = PROJECT_ROOT / "data" / "eval" / "observability_raw_summary.json"
SAMPLES_PATH = PROJECT_ROOT / "data" / "eval" / "observability_samples.jsonl"
PRETTY_SAMPLES_PATH = PROJECT_ROOT / "data" / "eval" / "observability_samples.pretty.json"
SUMMARY_PATH = PROJECT_ROOT / "data" / "eval" / "observability_summary.json"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def collect_retrieved_chunk_ids(tool_calls: list[dict]) -> list[str]:
    chunk_ids: list[str] = []

    for call in tool_calls:
        for chunk_id in call.get("retrieved_chunk_ids", []) or []:
            if chunk_id and chunk_id not in chunk_ids:
                chunk_ids.append(chunk_id)

    return chunk_ids


def normalize_trace(row: dict, index: int) -> dict:
    run_details = row.get("run_details") or {}
    tool_calls = row.get("tool_calls") or []

    return {
        "trace_id": f"c5-sample-{index:02d}",
        "timestamp": row.get("timestamp"),
        "question_id": row.get("id"),
        "question_type": row.get("type"),
        "question": row.get("question"),
        "system": row.get("system", "S3"),
        "answer_model": row.get("answer_model"),
        "judge_model": row.get("judge_model"),
        "latency_seconds": row.get("latency_seconds"),
        "answer_token_usage": row.get("usage"),
        "judge_token_usage": row.get("judge_usage"),
        "tool_calls": tool_calls,
        "retrieved_chunk_ids": collect_retrieved_chunk_ids(tool_calls),
        "final_json_answer": row.get("answer"),
        "judge_scores": row.get("judge"),
        "state_trace": run_details.get("state_transitions", []),
        "critic_verdicts": run_details.get("critic_verdicts", []),
        "error": row.get("error"),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def main() -> None:
    answer_model = os.getenv("OLLAMA_MODEL", "ministral-3:8b-cloud")
    judge_model = os.getenv("OLLAMA_JUDGE_MODEL", "ministral-3:14b-cloud")

    if judge_model == answer_model:
        judge_model = "ministral-3:14b-cloud"

    command = [
        sys.executable,
        "scripts/run_eval.py",
        "--systems",
        "S3",
        "--limit",
        "5",
        "--answer-model",
        answer_model,
        "--judge-model",
        judge_model,
        "--results-path",
        str(RAW_PATH),
        "--summary-path",
        str(RAW_SUMMARY_PATH),
    ]

    print("=" * 100)
    print("Creating 5 structured observability traces for C.5")
    print("=" * 100)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    raw_rows = load_jsonl(RAW_PATH)
    samples = [
        normalize_trace(row, index)
        for index, row in enumerate(raw_rows[:5], start=1)
    ]
    write_jsonl(SAMPLES_PATH, samples)
    save_json(PRETTY_SAMPLES_PATH, samples)
    save_json(
        SUMMARY_PATH,
        {
            "generated_from": str(RAW_PATH),
            "sample_count": len(samples),
            "output_path": str(SAMPLES_PATH),
            "pretty_output_path": str(PRETTY_SAMPLES_PATH),
            "includes": [
                "timestamps",
                "answer_model",
                "judge_model",
                "token_usage",
                "tool_calls",
                "retrieved_chunk_ids",
                "final_json_answer",
                "judge_scores",
                "state_trace",
            ],
        },
    )

    print("=" * 100)
    print(f"Saved observability samples to {SAMPLES_PATH}")
    print(f"Saved pretty observability samples to {PRETTY_SAMPLES_PATH}")
    print(f"Saved observability summary to {SUMMARY_PATH}")
    print("=" * 100)


if __name__ == "__main__":
    main()
