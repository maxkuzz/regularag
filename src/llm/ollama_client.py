from __future__ import annotations

import os
import time
from typing import Any

from dotenv import load_dotenv
from ollama import Client

from src.llm.model_config import ModelConfig
from src.llm.usage import record_usage
import json


load_dotenv()


class OllamaClientError(RuntimeError):
    pass


def _get_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    """
    Works with both object-like and dict-like Ollama responses.
    """
    if isinstance(obj, dict):
        return obj.get(name, default)

    return getattr(obj, name, default)


def _extract_native_tool_call_as_react_json(response: Any) -> str | None:
    """
    Ollama Cloud models may return native tool_calls with empty message.content.

    Convert the first native tool call to our ReActStep JSON format:
    {
      "step_type": "tool_call",
      "thought": "...",
      "tool_call": {
        "tool_name": "...",
        "arguments": {...}
      },
      "final_answer": null
    }
    """
    message = _get_attr_or_key(response, "message")

    if message is None:
        return None

    tool_calls = _get_attr_or_key(message, "tool_calls")

    if not tool_calls:
        return None

    first_call = tool_calls[0]
    function = _get_attr_or_key(first_call, "function")

    if function is None:
        return None

    tool_name = _get_attr_or_key(function, "name")
    arguments = _get_attr_or_key(function, "arguments", {})

    if not tool_name:
        return None

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}

    react_step = {
        "step_type": "tool_call",
        "thought": f"The model requested the {tool_name} tool.",
        "tool_call": {
            "tool_name": tool_name,
            "arguments": arguments or {},
        },
        "final_answer": None,
    }

    return json.dumps(react_step, ensure_ascii=False)

def get_ollama_client() -> Client:
    api_key = os.getenv("OLLAMA_API_KEY")
    host = os.getenv("OLLAMA_HOST", "https://api.ollama.com")

    if not api_key:
        raise OllamaClientError(
            "OLLAMA_API_KEY is not set. Add it to .env or environment variables."
        )

    return Client(
        host=host,
        headers={
            "Authorization": f"Bearer {api_key}",
        },
    )


def get_default_config() -> ModelConfig:
    return ModelConfig(
        name=os.getenv("OLLAMA_MODEL", "ministral-3:8b-cloud")
    )


def _extract_message_content(response: Any) -> str:
    """
    Works with both dict-like and object-like Ollama responses.

    If message.content is empty but Ollama returned native tool_calls,
    convert the first tool call to a ReActStep JSON string.
    """
    if isinstance(response, dict):
        message = response.get("message", {})
        content = message.get("content", "")

        if content:
            return content

        tool_calls = message.get("tool_calls")

        if tool_calls:
            return _extract_native_tool_call_as_react_json(response) or ""

        return ""

    if hasattr(response, "message"):
        message = response.message

        if isinstance(message, dict):
            content = message.get("content", "")

            if content:
                return content

            if message.get("tool_calls"):
                return _extract_native_tool_call_as_react_json(response) or ""

            return ""

        if hasattr(message, "content"):
            content = message.content or ""

            if content:
                return content

        if hasattr(message, "tool_calls") and message.tool_calls:
            return _extract_native_tool_call_as_react_json(response) or ""

    return ""


def ollama_chat_json(
    messages: list[dict[str, str]],
    config: ModelConfig | None = None,
    debug: bool = False,
) -> str:
    """
    Calls Ollama and asks for JSON output.

    The returned string must later be json.loads(...) + Pydantic validated.
    """
    config = config or get_default_config()
    client = get_ollama_client()

    started = time.perf_counter()
    try:
        response = client.chat(
            model=config.name,
            messages=messages,
            options=config.to_options(),
            format="json",
            think=False,
            stream=False,
        )
    except Exception as exc:
        raise OllamaClientError(
            f"Ollama JSON chat failed for model {config.name}: {exc}"
        ) from exc
    record_usage(
        model=config.name,
        call_type="json",
        prompt_tokens=_get_attr_or_key(response, "prompt_eval_count", 0),
        completion_tokens=_get_attr_or_key(response, "eval_count", 0),
        latency_seconds=time.perf_counter() - started,
    )

    if debug:
        print("\nFULL OLLAMA RESPONSE:")
        print(response)

    content = _extract_message_content(response)

    if content is None:
        return ""

    return str(content).strip()

def ollama_chat_text(
    messages: list[dict[str, str]],
    config: ModelConfig | None = None,
    debug: bool = False,
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """
    Calls Ollama without JSON mode.

    Used for ReAct step generation when format='json' returns empty responses.
    The caller must still validate the output with json.loads + Pydantic.
    """
    config = config or get_default_config()
    client = get_ollama_client()

    request: dict[str, Any] = {
        "model": config.name,
        "messages": messages,
        "options": config.to_options(),
        "think": False,
        "stream": False,
    }

    if tools:
        request["tools"] = tools

    started = time.perf_counter()
    try:
        response = client.chat(**request)
    except Exception as exc:
        raise OllamaClientError(
            f"Ollama text chat failed for model {config.name}: {exc}"
        ) from exc
    record_usage(
        model=config.name,
        call_type="text_with_tools" if tools else "text",
        prompt_tokens=_get_attr_or_key(response, "prompt_eval_count", 0),
        completion_tokens=_get_attr_or_key(response, "eval_count", 0),
        latency_seconds=time.perf_counter() - started,
    )

    if debug:
        print("\nFULL OLLAMA RESPONSE:")
        print(response)

    content = _extract_message_content(response)

    if content is None:
        return ""

    return str(content).strip()
