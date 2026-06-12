import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.agents.rag_answerer import answer_with_rag
from src.llm.model_config import ModelConfig


def main() -> None:
    question = "Can an AI system used to screen job applications be classified as high-risk under the AI Act?"

    config = ModelConfig(
        name="ministral-3:8b-cloud",
        temperature=0.0,
        top_p=0.9,
        num_ctx=8192,
    )

    answer = answer_with_rag(
        question=question,
        top_k=5,
        min_top_score=0.25,
        config=config,
    )

    print(answer.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
