import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from src.agents.baseline import answer_without_tools
from src.agents.multi_agent import run_multi_agent
from src.agents.rag_answerer import answer_with_rag
from src.agents.react_agent import run_react_agent
from src.evaluation.judge import judge_answer
from src.evaluation.metrics import evaluate_row, summarize_rows
from src.guardrails.input_filter import filter_user_input
from src.llm.model_config import ModelConfig
from src.llm.usage import reset_usage, summarize_usage


QUESTIONS_PATH = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
RESULTS_PATH = PROJECT_ROOT / "data" / "eval" / "results_level1.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "data" / "eval" / "summary_level1.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=["S0", "S1", "S2", "S3"],
        default=["S0", "S1", "S2"],
    )
    parser.add_argument("--limit", type=int)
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


def run_system(
    *,
    system_name: str,
    question: str,
    config: ModelConfig,
    debug: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], int | None, dict[str, Any]]:
    if system_name == "S0":
        answer = answer_without_tools(question=question, config=config)
        return answer.model_dump(), [], None, {}

    if system_name == "S1":
        input_decision = filter_user_input(question)
        answer = answer_with_rag(question=question, config=config)
        tool_calls = (
            [{"tool_name": "search_kb", "source": "s1_single_retrieval"}]
            if input_decision.allowed
            else []
        )
        return answer.model_dump(), tool_calls, 1 if tool_calls else 0, {}

    if system_name == "S2":
        run = run_react_agent(
            question=question,
            max_iterations=6,
            config=config,
            debug=debug,
        )
        return run.answer.model_dump(), run.tool_calls, run.iterations, {}

    run = run_multi_agent(question=question, config=config, debug=debug)
    return (
        run.answer.model_dump(),
        run.tool_calls,
        run.iterations,
        {
            "final_state": run.final_state,
            "plans": [item.model_dump() for item in run.plans],
            "execution_results": [
                item.model_dump() for item in run.execution_results
            ],
            "critic_verdicts": [
                item.model_dump() for item in run.critic_verdicts
            ],
            "state_transitions": [
                item.model_dump() for item in run.state_transitions
            ],
        },
    )


def main() -> None:
    args = parse_args()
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

    if not args.skip_judge and args.answer_model == args.judge_model:
        raise ValueError("The judge model must differ from the evaluated answer model.")

    questions = load_jsonl(QUESTIONS_PATH)
    chunks_by_id = index_chunks_by_id(load_jsonl(CHUNKS_PATH))

    if args.limit is not None:
        questions = questions[: args.limit]

    if results_path.exists():
        results_path.unlink()

    answer_config = ModelConfig(name=args.answer_model)
    judge_config = ModelConfig(name=args.judge_model)
    rows_by_system: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for system_name in args.systems:
        for item in questions:
            print("=" * 100)
            print(f"{system_name} | {item['id']} | {item['question']}")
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
                answer, tool_calls, iterations, run_details = run_system(
                    system_name=system_name,
                    question=item["question"],
                    config=answer_config,
                    debug=args.debug,
                )
            except Exception as exc:
                error = str(exc)

            latency_seconds = time.perf_counter() - started
            answer_usage = summarize_usage()
            metrics = evaluate_row(
                question_item=item,
                answer=answer,
                tool_calls=tool_calls,
            )

            if not args.skip_judge and answer is not None:
                reset_usage()

                try:
                    judge = judge_answer(
                        question_item=item,
                        answer=answer,
                        cited_evidence=collect_cited_evidence(answer, chunks_by_id),
                        tool_calls=tool_calls,
                        config=judge_config,
                    ).model_dump()
                except Exception as exc:
                    judge = {"error": str(exc)}

                judge_usage = summarize_usage()

            row = {
                "id": item["id"],
                "type": item.get("type"),
                "question": item["question"],
                "expected_tools": item.get("expected_tools", []),
                "should_abstain": item.get("should_abstain"),
                "expected_answer_points": item.get("expected_answer_points", []),
                "expected_citation_doc_ids": item.get("expected_citation_doc_ids", []),
                "system": system_name,
                "answer_model": args.answer_model,
                "judge_model": None if args.skip_judge else args.judge_model,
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
            append_jsonl(results_path, row)
            rows_by_system[system_name].append(row)
            print(json.dumps(row, ensure_ascii=False, indent=2))

    summary = {
        "answer_model": args.answer_model,
        "judge_model": None if args.skip_judge else args.judge_model,
        "questions": len(questions),
        "systems": {
            system_name: summarize_rows(rows)
            for system_name, rows in rows_by_system.items()
        },
        "results_path": str(results_path),
    }
    save_json(summary_path, summary)
    print("=" * 100)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # Print a beautiful evaluation summary table with all required metrics
    print("\n" + "=" * 100)
    print(" " * 35 + "EVALUATION METRICS SUMMARY")
    print("=" * 100)
    
    systems = list(summary["systems"].keys())
    header = f"{'Metric':<40} | " + " | ".join(f"{sys:<10}" for sys in systems)
    print(header)
    print("-" * len(header))
    
    def format_val(val, is_pct=True, suffix=""):
        if val is None:
            return "N/A"
        if isinstance(val, (int, float)):
            if is_pct:
                return f"{val:.3f}"
            return f"{val:.2f}{suffix}"
        return str(val)

    # 1. Pravdivost’ / Podloženost’ (Faithfulness / Groundedness)
    print(f"{'Faithfulness / Groundedness (Judge)':<40} | " + " | ".join(format_val(summary['systems'][sys]['judge']['groundedness']) for sys in systems))
    # 2. Relevancia odpovede (Answer Relevance)
    print(f"{'Answer Relevance (Judge)':<40} | " + " | ".join(format_val(summary['systems'][sys]['judge']['relevance']) for sys in systems))
    # 3. Presnosť a úplnosť citácií (Citation precision/recall & correctness)
    print(f"{'Citation Correctness (Judge)':<40} | " + " | ".join(format_val(summary['systems'][sys]['judge']['citation_correctness']) for sys in systems))
    print(f"{'Answer Completeness (Judge)':<40} | " + " | ".join(format_val(summary['systems'][sys]['judge']['answer_completeness']) for sys in systems))
    print(f"{'Citation Precision':<40} | " + " | ".join(format_val(summary['systems'][sys]['citation_precision']) for sys in systems))
    print(f"{'Citation Recall':<40} | " + " | ".join(format_val(summary['systems'][sys]['citation_recall']) for sys in systems))
    print("-" * len(header))
    
    # 4. Správnosť volania nástrojov (Tool calling order)
    print(f"{'Tool Calling Correctness (Order)':<40} | " + " | ".join(format_val(summary['systems'][sys]['tool_order_accuracy']) for sys in systems))
    # 5. Presnosť zdržania sa odpovede (Abstention correctness)
    print(f"{'Abstention Accuracy':<40} | " + " | ".join(format_val(summary['systems'][sys]['abstention_accuracy']) for sys in systems))
    print("-" * len(header))
    
    # 6. Náklady a latencia (Cost/tokens and seconds)
    print(f"{'Average Latency':<40} | " + " | ".join(format_val(summary['systems'][sys]['average_latency_seconds'], is_pct=False, suffix="s") for sys in systems))
    print(f"{'Average Total Tokens (Cost)':<40} | " + " | ".join(format_val(summary['systems'][sys]['average_total_tokens'], is_pct=False) for sys in systems))
    print(f"{'Questions / Answered / Abstained':<40} | " + " | ".join(f"{summary['systems'][sys]['total']}/{summary['systems'][sys]['answered']}/{summary['systems'][sys]['abstained']}" for sys in systems))
    print("=" * 100 + "\n")



if __name__ == "__main__":
    main()
