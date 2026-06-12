import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.llm.model_config import ModelConfig
from src.llm.ollama_client import ollama_chat_text


def main() -> None:
    config = ModelConfig(
        name="ministral-3:8b-cloud",
        temperature=0.0,
        top_p=0.9,
        num_ctx=8192,
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Return exactly one JSON object. No markdown. "
                "Schema: {\"step_type\":\"tool_call\",\"thought\":\"...\","
                "\"tool_call\":{\"tool_name\":\"search_kb\",\"arguments\":{\"query\":\"...\",\"top_k\":5}},"
                "\"final_answer\":null}"
            ),
        },
        {
            "role": "user",
            "content": "Question: What are penalties under the AI Act?",
        },
    ]

    content = ollama_chat_text(messages, config=config, debug=True)

    print("CONTENT:")
    print(repr(content))
    print()

    parsed = json.loads(content)
    print(json.dumps(parsed, indent=2))


if __name__ == "__main__":
    main()
