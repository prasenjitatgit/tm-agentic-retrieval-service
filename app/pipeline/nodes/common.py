"""Shared helpers for LangGraph nodes."""
from __future__ import annotations

import logging
from typing import Any

from app.core.exceptions import PipelineError

_log = logging.getLogger(__name__)


def record_error(
    node_name: str,
    exc: BaseException,
    *,
    upstream_service: str | None = None,
    retryable: bool | None = None,
) -> dict[str, Any]:
    """Build the partial state update used by failing nodes."""
    if isinstance(exc, PipelineError):
        upstream_service = upstream_service or exc.upstream_service
        retryable = retryable if retryable is not None else exc.retryable
        message = exc.last_error
    else:
        upstream_service = upstream_service or "pipeline"
        retryable = True if retryable is None else retryable
        message = f"{type(exc).__name__}: {exc}"

    _log.error(
        "pipeline_node_error",
        extra={
            "failed_node": node_name,
            "upstream_service": upstream_service,
            "retryable": retryable,
            "processing_stage": node_name,
            "exception": message,
        },
        exc_info=exc,
    )

    return {
        "failed_node": node_name,
        "last_error_message": message,
        "last_error_type": type(exc).__name__,
        "last_error_service": upstream_service,
        "last_error_retryable": bool(retryable),
    }
