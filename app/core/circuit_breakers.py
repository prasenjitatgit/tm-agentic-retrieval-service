"""Centrally configured pybreaker circuit breakers.

Every outbound LLM/model call goes through one of these. Dedicated breakers
let a single misbehaving upstream isolate itself without taking down the
rest of the pipeline.
"""
from __future__ import annotations

import logging

import pybreaker

from app.core.config import get_settings

_log = logging.getLogger(__name__)


class _LoggingListener(pybreaker.CircuitBreakerListener):
    """Emit structured logs whenever a breaker changes state or fails."""

    def __init__(self, name: str) -> None:
        self._name = name

    def state_change(self, cb, old_state, new_state):  # type: ignore[override]
        _log.warning(
            "circuit_breaker_state_change",
            extra={
                "breaker": self._name,
                "from_state": getattr(old_state, "name", str(old_state)),
                "to_state": getattr(new_state, "name", str(new_state)),
                "fail_counter": cb.fail_counter,
            },
        )

    def failure(self, cb, exc):  # type: ignore[override]
        _log.warning(
            "circuit_breaker_failure_recorded",
            extra={
                "breaker": self._name,
                "fail_counter": cb.fail_counter,
                "exception": f"{type(exc).__name__}: {exc}",
            },
        )


def _make_breaker(name: str) -> pybreaker.CircuitBreaker:
    settings = get_settings()
    return pybreaker.CircuitBreaker(
        fail_max=settings.cb_fail_max,
        reset_timeout=settings.cb_reset_timeout,
        name=name,
        listeners=[_LoggingListener(name)],
    )


embedding_breaker: pybreaker.CircuitBreaker = _make_breaker("embedding")
reranker_breaker: pybreaker.CircuitBreaker = _make_breaker("reranker")
answer_synthesis_breaker: pybreaker.CircuitBreaker = _make_breaker("answer_synthesis")


__all__ = [
    "embedding_breaker",
    "reranker_breaker",
    "answer_synthesis_breaker",
]
