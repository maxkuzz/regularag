import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.schemas.answer import RAGAnswer


def main() -> None:
    answer = RAGAnswer(
        answer="The AI Act prohibits certain AI practices under Article 5.",
        citations=[
            {
                "doc_id": "eu_ai_act_official",
                "chunk_id": "eu_ai_act_official_chunk_0161",
                "quote": "The following AI practices shall be prohibited:",
            }
        ],
        confidence=0.91,
        abstained=False,
        reasoning_trace=[
            "Searched the knowledge base.",
            "Selected official EU AI Act source.",
            "Generated answer from cited chunk.",
        ],
    )

    print(answer.model_dump_json(indent=2))


if __name__ == "__main__":
    main()