import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from src.agents.multi_agent import run_multi_agent
from src.agents.react_agent import run_react_agent
from src.llm.model_config import ModelConfig
from src.llm.usage import reset_usage, summarize_usage


DEFAULT_QUESTIONS = [
    "What are penalties under the AI Act?",
    (
        "If a company has worldwide annual turnover of 120,000,000 EUR, "
        "what is the maximum AI Act fine for prohibited AI practices?"
    ),
    "What fine did the AI Act impose on Company X in 2026?",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", action="append", dest="questions")
    parser.add_argument("--model", default="ministral-3:8b-cloud")
    parser.add_argument("--system", choices=["S2", "S3"], default="S2")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = args.questions or DEFAULT_QUESTIONS
    config = ModelConfig(name=args.model)

    for question in questions:
        print("=" * 100)
        print("QUESTION:", question)
        reset_usage()
        if args.system == "S3":
            run = run_multi_agent(question=question, config=config, debug=args.debug)
        else:
            run = run_react_agent(
                question=question,
                max_iterations=6,
                config=config,
                debug=args.debug,
            )
        print(
            json.dumps(
                {
                    "answer": run.answer.model_dump(),
                    "tool_calls": run.tool_calls,
                    "iterations": run.iterations,
                    "final_state": getattr(run, "final_state", None),
                    "state_transitions": [
                        item.model_dump()
                        for item in getattr(run, "state_transitions", [])
                    ],
                    "critic_verdicts": [
                        item.model_dump()
                        for item in getattr(run, "critic_verdicts", [])
                    ],
                    "usage": summarize_usage(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
