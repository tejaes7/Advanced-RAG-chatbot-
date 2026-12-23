"""Shared Google GenAI client and retry helpers for Gemini calls."""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Everything that can go wrong between us and Google.
LLM_ERRORS = (errors.APIError, httpx2.TransportError)


def create_gemini_client(api_key: str, *, timeout_seconds: int = 30) -> genai.Client:
    """Create a configured `google.genai.Client`."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_seconds * 1000),
    )


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, errors.APIError):
        return exc.code in {429, 500, 502, 503, 504}
    return isinstance(exc, (TimeoutError, ConnectionError, httpx2.TransportError))


# When a limit is hit, Google says how long to wait. Longer than this is not worth waiting for.
MAX_WAIT_SECONDS = 90.0


def _requested_wait(exc: Exception) -> float | None:
    """Seconds Google asks us to wait, 0 if it does not say, None if waiting will not help."""
    body = exc.details if isinstance(exc, errors.APIError) and isinstance(exc.details, dict) else {}
    wait = 0.0
    for item in body.get("error", {}).get("details", []):
        if "PerDay" in json.dumps(item.get("violations", [])):
            return None  # the daily limit is used up
        if str(item.get("retryDelay", "")).endswith("s"):
            wait = float(item["retryDelay"][:-1])
    return wait if wait <= MAX_WAIT_SECONDS else None


def explain(exc: Exception) -> str:
    """What went wrong, in words for the person who asked. Leaves out Google's internal details."""
    if isinstance(exc, httpx2.TransportError):
        return "Gemini could not be reached. Check your internet connection."
    if not _is_retryable_error(exc):
        return f"Gemini refused the call (error {exc.code}). Check GEMINI_API_KEY and LLM_MODEL in .env."
    if _requested_wait(exc) is None:
        return "Today's free Gemini calls are used up. They come back at midnight Pacific time."
    return "Gemini is busy. Try again in a minute."


def call_with_retries(
    fn: Callable[[], str],
    *,
    max_retries: int = 3,
    base_delay_seconds: float = 1.0,
) -> str:
    """Execute a Gemini call with exponential backoff and jitter on transient failures."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            asked = _requested_wait(exc)
            if attempt >= max_retries or not _is_retryable_error(exc) or asked is None:
                raise
            delay = max(asked, base_delay_seconds * (2**attempt)) + random.uniform(0.0, 0.5)
            logger.warning(
                "Gemini is busy or over its limit (%s); trying again in %.0f s (%d/%d)",
                getattr(exc, "code", type(exc).__name__),
                delay,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)
            attempt += 1


def generate_structured(
    client: genai.Client,
    *,
    model: str,
    system_instruction: str,
    contents: str,
    schema_cls: type[T],
    max_retries: int = 3,
) -> T:
    """Call Gemini and parse a structured JSON response against a Pydantic model."""
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_json_schema=schema_cls.model_json_schema(),
    )

    def _invoke() -> str:
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        if not response.text:
            raise RuntimeError("Gemini returned an empty response body")
        return response.text

    raw_json = call_with_retries(_invoke, max_retries=max_retries)
    return schema_cls.model_validate_json(raw_json)
