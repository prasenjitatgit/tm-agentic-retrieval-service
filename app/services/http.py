"""Shared HTTP client and helpers for outbound model calls.

The helpers log every external call in the structured format required by
the spec, capturing target URL, method, status code, latency, and
(LLM-only) the ``assistant-id`` header plus truncated request/response
bodies.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

import httpx

from app.core.config import get_settings

_log = logging.getLogger(__name__)


def _truncate_for_log(value: Any, max_chars: int = 500) -> Any:
    if isinstance(value, str) and len(value) > max_chars:
        return value[:max_chars] + f"... <truncated {len(value) - max_chars} chars>"
    return value


def get_http_client(timeout: Optional[float] = None) -> httpx.Client:
    """Build a synchronous HTTP client with sane defaults."""
    settings = get_settings()
    return httpx.Client(
        timeout=timeout if timeout is not None else settings.http_timeout_seconds,
        headers={"User-Agent": "tm-agentic-retrieval-service/0.1"},
    )


def log_api_call(
    *,
    target_url: str,
    http_method: str,
    response_status_code: int,
    response_time_ms: float,
    message: str = "External API call completed",
) -> None:
    _log.info(
        message,
        extra={
            "target_url": target_url,
            "http_method": http_method,
            "response_status_code": response_status_code,
            "response_time_ms": round(response_time_ms, 2),
        },
    )


def log_llm_call(
    *,
    target_url: str,
    http_method: str,
    response_status_code: int,
    response_time_ms: float,
    request_body: Any,
    response_body: Any,
    message: str,
) -> None:
    settings = get_settings()
    _log.info(
        message,
        extra={
            "target_url": target_url,
            "http_method": http_method,
            "header": {"assistant-id": settings.assistant_id},
            "response_status_code": response_status_code,
            "response_time_ms": round(response_time_ms, 2),
            "request_body": _truncate_for_log(request_body),
            "response_body": _truncate_for_log(response_body),
        },
    )


def llm_headers(api_key: Optional[str] = None) -> dict[str, str]:
    """Headers attached to outbound LLM/model calls.

    The API key is added to the request as ``Authorization: Bearer <key>``
    but is **never** included in the logged headers (per spec: log only the
    ``assistant-id``). The :func:`log_llm_call` helper logs only the
    assistant-id so this is enforced at the boundary.
    """
    settings = get_settings()
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "assistant-id": settings.assistant_id,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def measure() -> "Timer":
    return Timer()


class Timer:
    """Tiny helper: ``with measure() as t: ...; t.elapsed_ms``."""

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        self.elapsed_ms = 0.0
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
