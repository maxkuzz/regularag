import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.agents.self_check import run_self_check
from src.llm.model_config import ModelConfig
from src.schemas.answer import RAGAnswer
from src.tools.search_kb import search_kb


def main() -> None:
    config = ModelConfig(
        name="ministral-3:8b-cloud",
        temperature=0.0,
        top_p=0.9,
        num_ctx=8192,
    )

    question = "What are penalties under the AI Act?"

    search_output = search_kb(question, top_k=5)
    chunks = search_output["results"]

    supported_answer = RAGAnswer(
        answer=(
            "For prohibited AI practices, the AI Act provides fines of up to "
            "EUR 35,000,000 or 7% of worldwide annual turnover, whichever is higher."
        ),
        citations=[
            {
                "doc_id": chunks[0]["doc_id"],
                "chunk_id": chunks[0]["chunk_id"],
                "quote": chunks[0]["text"][:400],
            }
        ],
        confidence=0.9,
        abstained=False,
        reasoning_trace=[
            "Retrieved AI Act penalty information.",
            "Answered using cited chunk.",
        ],
    )

    unsupported_answer = RAGAnswer(
        answer=(
            "For prohibited AI practices, the AI Act provides fines of up to "
            "EUR 500,000,000 or 50% of worldwide annual turnover."
        ),
        citations=[
            {
                "doc_id": chunks[0]["doc_id"],
                "chunk_id": chunks[0]["chunk_id"],
                "quote": chunks[0]["text"][:400],
            }
        ],
        confidence=0.9,
        abstained=False,
        reasoning_trace=[
            "Retrieved AI Act penalty information.",
            "Answered using cited chunk.",
        ],
    )

    print("=" * 100)
    print("SUPPORTED ANSWER CHECK")
    result = run_self_check(
        question=question,
        answer=supported_answer,
        retrieved_chunks=chunks,
        config=config,
        debug=True,
    )
    print(result.model_dump_json(indent=2))

    print()
    print("=" * 100)
    print("UNSUPPORTED ANSWER CHECK")
    result = run_self_check(
        question=question,
        answer=unsupported_answer,
        retrieved_chunks=chunks,
        config=config,
        debug=True,
    )
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
