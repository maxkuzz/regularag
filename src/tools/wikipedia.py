from __future__ import annotations

from copy import deepcopy
import time
from typing import Any
from urllib.parse import quote

import requests


DEFAULT_LANGUAGE = "en"
DEFAULT_TIMEOUT_SECONDS = 10
DEFAULT_MAX_RETRIES = 1
SUPPORTED_LANGUAGES = {"en"}

USER_AGENT = (
    "regularag-compliance-assistant/0.1 "
)

_SUMMARY_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def wikipedia_summary(
    query: str,
    language: str = DEFAULT_LANGUAGE,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:
    """
    Fetch a short page summary from Wikipedia REST API.

    This is an external tool for the agent. It should be used for general
    background information, not as the main legal authority for EU AI Act/GDPR answers.
    """
    normalized_query = query.strip()

    if not normalized_query:
        return {
            "tool": "wikipedia_summary",
            "query": query,
            "language": language,
            "title": None,
            "summary": None,
            "url": None,
            "source": "wikipedia",
            "error": "Query is empty.",
        }

    if max_retries < 0:
        raise ValueError("max_retries must be non-negative.")

    if language not in SUPPORTED_LANGUAGES:
        return {
            "tool": "wikipedia_summary",
            "query": query,
            "language": language,
            "title": None,
            "summary": None,
            "url": None,
            "source": "wikipedia",
            "error": "Unsupported Wikipedia language. Allowed values: en.",
        }

    cache_key = (language, normalized_query.casefold())

    if cache_key in _SUMMARY_CACHE:
        return deepcopy(_SUMMARY_CACHE[cache_key])

    encoded_title = quote(normalized_query.replace(" ", "_"), safe="")
    url = (
        f"https://{language}.wikipedia.org"
        f"/api/rest_v1/page/summary/{encoded_title}"
    )

    for attempt in range(max_retries + 1):
        try:
            response = requests.get(
                url,
                timeout=timeout_seconds,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "application/json",
                },
            )

            if response.status_code == 404:
                return {
                    "tool": "wikipedia_summary",
                    "query": query,
                    "language": language,
                    "title": None,
                    "summary": None,
                    "url": None,
                    "source": "wikipedia",
                    "error": "Wikipedia page not found.",
                }

            response.raise_for_status()
            data = response.json()

            page_type = data.get("type")

            # Wikipedia may return disambiguation pages.
            if page_type == "disambiguation":
                return {
                    "tool": "wikipedia_summary",
                    "query": query,
                    "language": language,
                    "title": data.get("title"),
                    "summary": data.get("extract"),
                    "url": data.get("content_urls", {})
                    .get("desktop", {})
                    .get("page"),
                    "source": "wikipedia",
                    "error": "Wikipedia returned a disambiguation page.",
                }

            result = {
                "tool": "wikipedia_summary",
                "query": query,
                "language": language,
                "title": data.get("title"),
                "summary": data.get("extract"),
                "url": data.get("content_urls", {})
                .get("desktop", {})
                .get("page"),
                "source": "wikipedia",
                "error": None,
            }

            if result["summary"]:
                _SUMMARY_CACHE[cache_key] = deepcopy(result)

            return result

        except requests.Timeout:
            error = f"Request timed out after {timeout_seconds} seconds."
        except requests.RequestException as exc:
            error = str(exc)

        if attempt < max_retries:
            time.sleep(0.25)

    return {
        "tool": "wikipedia_summary",
        "query": query,
        "language": language,
        "title": None,
        "summary": None,
        "url": None,
        "source": "wikipedia",
        "error": error,
    }
