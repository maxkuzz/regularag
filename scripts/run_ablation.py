import argparse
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

from src.agents.multi_agent import run_multi_agent
from src.evaluation.judge import judge_answer
from src.evaluation.metrics import evaluate_row, summarize_rows
from src.llm.model_config import ModelConfig
from src.llm.usage import reset_usage, summarize_usage


QUESTIONS_PATH = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
RESULTS_PATH = PROJECT_ROOT / "data" / "eval" / "ablation_results_limit3.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "data" / "eval" / "ablation_summary_limit3.json"


ABLATION_VARIANTS = [
    {
        "name": "Plny system",
        "retrieval_mode": "hybrid",
        "use_reranker": True,
        "disable_critic": False,
        "structured_output": True,
    },
    {
        "name": "bez rerankera",
        "retrieval_mode": "hybrid",
        "use_reranker": False,
        "disable_critic": False,
        "structured_output": True,
    },
    {
        "name": "bez hybridu (len huste)",
        "retrieval_mode": "dense",
        "use_reranker": True,
        "disable_critic": False,
        "structured_output": True,
    },
    {
        "name": "bez self-checku/kritika",
        "retrieval_mode": "hybrid",
        "use_reranker": True,
        "disable_critic": True,
        "structured_output": True,
    },
    {
        "name": "bez struktur. vystupu",
        "retrieval_mode": "hybrid",
        "use_reranker": True,
        "disable_critic": False,
        "structured_output": False,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run C.3 ablation study on the S3 multi-agent pipeline."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of questions. Omit to run all questions.",
    )
    parser.add_argument("--answer-model", default=os.getenv("OLLAMA_MODEL", "ministral-3:8b-cloud"))
    parser.add_argument("--judge-model", default=os.getenv("OLLAMA_JUDGE_MODEL", "ministral-3:14b-cloud"))
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--results-path", type=Path, default=RESULTS_PATH)
    parser.add_argument("--summary-path", type=Path, default=SUMMARY_PATH)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def index_chunks_by_id(chunks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(chunk["chunk_id"]): chunk
        for chunk in chunks
        if chunk.get("chunk_id")
    }


def collect_cited_evidence(
    answer: dict[str, Any] | None,
    chunks_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    evidence = []

    for citation in (answer or {}).get("citations", []):
        chunk = chunks_by_id.get(str(citation.get("chunk_id")))

        if chunk:
            evidence.append(
                {
                    "doc_id": chunk.get("doc_id"),
                    "chunk_id": chunk.get("chunk_id"),
                    "trusted": chunk.get("trusted"),
                    "text": chunk.get("text", "")[:2500],
                }
            )

    return evidence


def set_variant_environment(variant: dict[str, Any]) -> None:
    os.environ["REGULARAG_RETRIEVAL_MODE"] = str(variant["retrieval_mode"])
    os.environ["REGULARAG_USE_RERANKER"] = "1" if variant["use_reranker"] else "0"


def run_variant_question(
    *,
    variant: dict[str, Any],
    question_item: dict[str, Any],
    answer_config: ModelConfig,
    judge_config: ModelConfig,
    chunks_by_id: dict[str, dict[str, Any]],
    skip_judge: bool,
    debug: bool,
) -> dict[str, Any]:
    set_variant_environment(variant)
    started = time.perf_counter()
    answer = None
    tool_calls: list[dict[str, Any]] = []
    iterations = None
    run_details: dict[str, Any] = {}
    judge = None
    judge_usage = None
    error = None
    reset_usage()

    try:
        run = run_multi_agent(
            question=question_item["question"],
            config=answer_config,
            debug=debug,
            disable_critic=bool(variant["disable_critic"]),
            structured_output=bool(variant["structured_output"]),
        )
        answer = run.answer.model_dump()
        tool_calls = run.tool_calls
        iterations = run.iterations
        run_details = {
            "final_state": run.final_state,
            "plans": [item.model_dump() for item in run.plans],
            "execution_results": [item.model_dump() for item in run.execution_results],
            "critic_verdicts": [item.model_dump() for item in run.critic_verdicts],
            "state_transitions": [item.model_dump() for item in run.state_transitions],
        }
    except Exception as exc:
        error = str(exc)

    latency_seconds = time.perf_counter() - started
    answer_usage = summarize_usage()
    metrics = evaluate_row(
        question_item=question_item,
        answer=answer,
        tool_calls=tool_calls,
    )

    if not skip_judge and answer is not None:
        reset_usage()

        try:
            judge = judge_answer(
                question_item=question_item,
                answer=answer,
                cited_evidence=collect_cited_evidence(answer, chunks_by_id),
                tool_calls=tool_calls,
                config=judge_config,
            ).model_dump()
        except Exception as exc:
            judge = {"error": str(exc)}

        judge_usage = summarize_usage()

    return {
        "id": question_item["id"],
        "type": question_item.get("type"),
        "question": question_item["question"],
        "expected_tools": question_item.get("expected_tools", []),
        "should_abstain": question_item.get("should_abstain"),
        "expected_answer_points": question_item.get("expected_answer_points", []),
        "expected_citation_doc_ids": question_item.get("expected_citation_doc_ids", []),
        "variant": variant["name"],
        "variant_config": variant,
        "answer_model": answer_config.name,
        "judge_model": None if skip_judge else judge_config.name,
        "answer": answer,
        "tool_calls": tool_calls,
        "iterations": iterations,
        "run_details": run_details,
        "latency_seconds": latency_seconds,
        "usage": answer_usage,
        "metrics": metrics,
        "judge": judge,
        "judge_usage": judge_usage,
        "error": error,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def format_score(value: Any) -> str:
    if value is None:
        return "N/A"

    if isinstance(value, (int, float)):
        return f"{value:.3f}"

    return str(value)


def format_number(value: Any, suffix: str = "") -> str:
    if value is None:
        return "N/A"

    if isinstance(value, (int, float)):
        return f"{value:.2f}{suffix}"

    return str(value)


def print_ablation_table(summary: dict[str, Any]) -> None:
    rows = []

    for variant_name, data in summary["variants"].items():
        rows.append(
            [
                variant_name,
                format_score(data["judge"]["groundedness"]),
                format_score(data["judge"]["relevance"]),
                format_number(data["average_total_tokens"]),
                format_number(data["average_latency_seconds"], "s"),
                f"{data['answered']}/{data['abstained']}",
            ]
        )

    headers = [
        "Variant",
        "Pravdivost",
        "Relevancia",
        "Naklady",
        "Latencia",
        "Ans/Abs",
    ]
    widths = [
        max(len(str(row[index])) for row in [headers, *rows])
        for index in range(len(headers))
    ]
    border = "+-" + "-+-".join("-" * width for width in widths) + "-+"

    print("\n" + "=" * 100)
    print("C.3 ABLATION STUDY SUMMARY")
    print("=" * 100)
    print(border)
    print(
        "| "
        + " | ".join(
            str(headers[index]).ljust(widths[index])
            for index in range(len(headers))
        )
        + " |"
    )
    print(border)

    for row in rows:
        print(
            "| "
            + " | ".join(
                str(row[index]).ljust(widths[index])
                for index in range(len(row))
            )
            + " |"
        )

    print(border)
    print("Naklady = average answer-pipeline tokens. Judge tokens are evaluation overhead.")
    print("Pravdivost = judge groundedness/faithfulness score.")
    print("=" * 100 + "\n")


def main() -> None:
    args = parse_args()

    if not args.skip_judge and args.answer_model == args.judge_model:
        raise ValueError("The judge model must differ from the evaluated answer model.")

    results_path = (
        args.results_path
        if args.results_path.is_absolute()
        else PROJECT_ROOT / args.results_path
    )
    summary_path = (
        args.summary_path
        if args.summary_path.is_absolute()
        else PROJECT_ROOT / args.summary_path
    )

    questions = load_jsonl(QUESTIONS_PATH)
    chunks_by_id = index_chunks_by_id(load_jsonl(CHUNKS_PATH))

    if args.limit is not None:
        questions = questions[: args.limit]

    if results_path.exists():
        results_path.unlink()

    answer_config = ModelConfig(name=args.answer_model)
    judge_config = ModelConfig(name=args.judge_model)
    rows_by_variant: dict[str, list[dict[str, Any]]] = {}

    for variant in ABLATION_VARIANTS:
        rows_by_variant[variant["name"]] = []

        for item in questions:
            print("=" * 100)
            print(f"{variant['name']} | {item['id']} | {item['question']}")
            row = run_variant_question(
                variant=variant,
                question_item=item,
                answer_config=answer_config,
                judge_config=judge_config,
                chunks_by_id=chunks_by_id,
                skip_judge=args.skip_judge,
                debug=args.debug,
            )
            append_jsonl(results_path, row)
            rows_by_variant[variant["name"]].append(row)
            print(
                json.dumps(
                    {
                        "variant": row["variant"],
                        "id": row["id"],
                        "answer": row["answer"],
                        "metrics": row["metrics"],
                        "judge": row["judge"],
                        "latency_seconds": row["latency_seconds"],
                        "usage": row["usage"],
                        "error": row["error"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )

    summary = {
        "answer_model": args.answer_model,
        "judge_model": None if args.skip_judge else args.judge_model,
        "questions": len(questions),
        "variants": {
            variant_name: summarize_rows(rows)
            for variant_name, rows in rows_by_variant.items()
        },
        "variant_configs": ABLATION_VARIANTS,
        "results_path": str(results_path),
    }
    save_json(summary_path, summary)
    print_ablation_table(summary)


if __name__ == "__main__":
    main()
