"""Centralized retry handler node.

Any node that fails records ``failed_node`` + last-error metadata onto the
graph state and routes here. We then either:

- bump ``no_of_retries`` and route back to the failed node (if retryable
  and budget remains), or
- route to ``error_handler`` to emit a standardized error response.

We deliberately keep the retry decision out of individual nodes so the
policy is centralized and inspectable in one place.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from app.core.config import get_settings
from app.pipeline.state import PipelineState

_log = logging.getLogger(__name__)

NODE_NAME = "retry_handler"


def make(_deps=None):
    def retry_handler_node(state: PipelineState) -> dict[str, Any]:
        settings = get_settings()
        failed_node = state.get("failed_node")
        attempts = state.get("no_of_retries", 0)
        retryable = state.get("last_error_retryable", True)
        reason = state.get("last_error_message", "<unknown>")

        if not failed_node:
            _log.info(
                "retry_handler_no_failed_node_passthrough",
                extra={"processing_stage": NODE_NAME},
            )
            return {}

        if not retryable or attempts >= settings.max_retries:
            _log.info(
                "retries_exhausted_or_non_retryable",
                extra={
                    "processing_stage": NODE_NAME,
                    "failed_node": failed_node,
                    "attempt_number": attempts,
                    "max_retries": settings.max_retries,
                    "retryable": retryable,
                    "reason": reason,
                },
            )
            return {"terminate": False}

        # Bump retry counter, apply backoff before letting the graph
        # re-enter the failed node.
        new_attempts = attempts + 1
        delay = settings.retry_base_delay_seconds * (2 ** (new_attempts - 1))
        _log.info(
            "scheduling_retry",
            extra={
                "processing_stage": NODE_NAME,
                "failed_node": failed_node,
                "attempt_number": new_attempts,
                "delay_before_retry_seconds": delay,
                "reason": reason,
            },
        )
        # Best-effort sleep; in async contexts LangGraph treats node bodies
        # as blocking work which is acceptable for short backoffs.
        time.sleep(delay)
        return {
            "no_of_retries": new_attempts,
            # Clear the failure marker so the retried node has a clean slate;
            # if it fails again it will set failed_node anew.
            "failed_node": None,
        }

    return retry_handler_node


def route_after_retry(state: PipelineState) -> str:
    """Conditional edge function: where to go after retry_handler?

    Returns either the failed-node name (to retry) or ``"error_handler"``
    (to surface a standardized error).
    """
    settings = get_settings()
    # If the retry handler decided to retry, it cleared `failed_node` and
    # bumped `no_of_retries`. We use the *cached* failure stage to redirect.
    if state.get("failed_node"):
        # Retry was NOT scheduled (either non-retryable or exhausted) — the
        # failed_node is still set => go to error_handler.
        return "error_handler"

    # The retry handler scheduled a retry: it cleared failed_node and bumped
    # no_of_retries. We need to know the original failing stage to redirect.
    pending = state.get("last_error_service") or ""
    attempts = state.get("no_of_retries", 0)
    if attempts == 0 or attempts > settings.max_retries:
        return "error_handler"

    return {
        "embedding": "query_embedder",
        "answer_synthesis": "answer_generator",
        # Search legs handle their own internal fallbacks; if they routed
        # here, they're effectively terminal (BothSearchesFailedError).
        "hybrid_search": "error_handler",
        "vector_search": "error_handler",
        "bm25_search": "error_handler",
        "reranker": "answer_generator",  # rerank already bypassed; continue
        "semantic_cache": "semantic_search",
    }.get(pending, "error_handler")
