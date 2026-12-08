"""Configurable LLM client with timeout, bounded retries and Pydantic validation.

Every structured call goes through :func:`call_structured`, which:
  * returns immediately with ``error="no_api_key"`` when no key is configured,
  * enforces a request timeout and up to ``LLM_MAX_RETRIES`` retries with
    exponential backoff,
  * extracts the JSON object from the raw completion (fences are tolerated) and
    validates it against the requested Pydantic schema.

Callers never see exceptions for expected failures: they get an
:class:`LLMResult` with ``data is None`` and a ``error`` string, which the graph
turns into fallback mode.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Optional, Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from config import Config

T = TypeVar("T", bound=BaseModel)

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_FENCE = re.compile(r"```(?:json)?", re.IGNORECASE)

_model_cache: Any = None


@dataclass
class LLMResult:
    """Outcome of a single structured LLM call."""

    data: Optional[BaseModel] = None
    raw: str = ""
    latency: float = 0.0
    tokens: int = 0
    attempts: int = 0
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.data is not None


def llm_configured() -> bool:
    """True when an API key is present, i.e. the LLM path can be attempted."""
    return bool(Config.LLM_API_KEY)


def get_chat_model() -> Any:
    """Build (and cache) the LangChain chat model. Raises on bad config."""
    global _model_cache
    if _model_cache is not None:
        return _model_cache
    from langchain_openai import ChatOpenAI

    kwargs: dict[str, Any] = {
        "model": Config.LLM_MODEL,
        "api_key": Config.LLM_API_KEY,
        "temperature": Config.LLM_TEMPERATURE,
        "timeout": Config.LLM_TIMEOUT,
        "max_retries": 0,  # we own the retry policy
    }
    if Config.LLM_BASE_URL:
        kwargs["base_url"] = Config.LLM_BASE_URL
    _model_cache = ChatOpenAI(**kwargs)
    return _model_cache


def reset_model_cache() -> None:
    """Clear the cached model (used by tests to inject a fake/monkeypatched LLM)."""
    global _model_cache
    _model_cache = None


def _extract_json(text: str) -> str:
    """Strip markdown fences and return the outermost JSON object."""
    cleaned = _FENCE.sub("", text or "").strip()
    match = _JSON_OBJECT.search(cleaned)
    return match.group(0) if match else cleaned


def _token_count(response: Any) -> int:
    """Best-effort total token count from a LangChain response."""
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict) and usage.get("total_tokens"):
        return int(usage["total_tokens"])
    meta = getattr(response, "response_metadata", None) or {}
    token_usage = meta.get("token_usage") or {}
    return int(token_usage.get("total_tokens", 0))


def call_structured(
    system: str,
    user: str,
    schema: Type[T],
    *,
    max_retries: Optional[int] = None,
) -> LLMResult:
    """Call the LLM and validate its JSON output against ``schema``."""
    if not llm_configured():
        return LLMResult(error="no_api_key")

    try:
        model = get_chat_model()
    except Exception as exc:  # pragma: no cover - misconfiguration
        return LLMResult(error=f"model_init_error: {type(exc).__name__}: {exc}")

    retries = Config.LLM_MAX_RETRIES if max_retries is None else max_retries
    messages = [SystemMessage(content=system), HumanMessage(content=user)]

    started = time.perf_counter()
    last_error: Optional[str] = None
    tokens = 0

    for attempt in range(retries + 1):
        try:
            response = model.invoke(messages)
            raw = response.content if isinstance(response.content, str) else str(response.content)
            tokens += _token_count(response)
            data = schema.model_validate_json(_extract_json(raw))
            return LLMResult(
                data=data,
                raw=raw,
                latency=time.perf_counter() - started,
                tokens=tokens,
                attempts=attempt + 1,
            )
        except ValidationError as exc:
            last_error = f"invalid_json: {exc.error_count()} validation error(s)"
        except json.JSONDecodeError:
            last_error = "invalid_json: could not decode JSON"
        except Exception as exc:  # timeouts, rate limits, connection errors
            last_error = f"{type(exc).__name__}: {str(exc)[:180]}"
        if attempt < retries:
            time.sleep(0.5 * (2 ** attempt))

    return LLMResult(
        latency=time.perf_counter() - started,
        tokens=tokens,
        attempts=retries + 1,
        error=last_error or "unknown_error",
    )
