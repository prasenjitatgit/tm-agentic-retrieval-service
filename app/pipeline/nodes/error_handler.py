"""Centralized error handler.

When retries are exhausted or the failure is non-retryable, this node
produces:

- a *templated fallback answer* (so the API can still return 200 with an
  answer) iff the failing stage is the LLM synthesis, OR
- a standardized error payload that the API layer surfaces as a 5xx
  response otherwise.

The graceful fallback for the answer-synthesis case follows the spec:
"LLM fails -> Trigger retry -> Fallback to templated answer".
"""
from __future__ import annotations

import logging
from typing import Any

from app.core.correlation import get_correlation_id
from app.pipeline.state import PipelineState

_log = logging.getLogger(__name__)

NODE_NAME = "error_handler"

TEMPLATED_ANSWER = (
    "We're temporarily unable to synthesize an answer for your question. "
    "Please try again in a few moments."
)


def make(_deps=None):
    def error_handler_node(state: PipelineState) -> dict[str, Any]:
        failed_node = state.get("failed_node") or "unknown"
        upstream = state.get("last_error_service") or "pipeline"
        attempts = state.get("no_of_retries", 0) + 1
        last_error = state.get("last_error_message") or "unknown error"

        # Special case: LLM synthesis -> templated fallback answer.
        if upstream == "answer_synthesis":
            _log.warning(
                "answer_synthesis_failed_returning_templated_answer",
                extra={
                    "processing_stage": NODE_NAME,
                    "attempts": attempts,
                    "last_error": last_error,
                },
            )
            return {
                "answer": TEMPLATED_ANSWER,
                "used_templated_answer": True,
                "terminate": True,
            }

        payload = {
            "error_code": _error_code_for(failed_node, upstream, state),
            "message": _human_message(upstream, attempts),
            "upstream_service": upstream,
            "attempts": attempts,
            "last_error": last_error,
            "correlation_id": get_correlation_id(),
        }
        _log.error(
            "error_handler_emitting_failure_payload",
            extra={
                "processing_stage": NODE_NAME,
                "error_payload": payload,
            },
        )
        return {"error_payload": payload, "terminate": True}

    return error_handler_node


def _error_code_for(failed_node: str, upstream: str, state: PipelineState) -> str:
    if upstream == "hybrid_search":
        return "BOTH_SEARCHES_FAILED"
    last_type = state.get("last_error_type") or ""
    if last_type:
        return last_type.upper().replace("ERROR", "_FAILURE").strip("_")
    return "UPSTREAM_FAILURE"


def _human_message(upstream: str, attempts: int) -> str:
    pretty = {
        "embedding": "Embedding API",
        "answer_synthesis": "Answer Synthesis API",
        "reranker": "Reranker API",
        "vector_search": "Vector Search",
        "bm25_search": "BM25 Search",
        "hybrid_search": "Hybrid Search",
        "semantic_cache": "Semantic Cache",
    }.get(upstream, upstream)
    return f"{pretty} unreachable after {attempts} attempts"
