"""Context variables for the current request's correlation/trace identifiers.

These are used by the structured JSON logger so every log entry produced
during a request automatically carries the correlation context, without the
caller having to pass identifiers explicitly.
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import Optional

correlation_id_ctx: ContextVar[Optional[str]] = ContextVar(
    "correlation_id", default=None
)
trace_id_ctx: ContextVar[Optional[str]] = ContextVar("trace_id", default=None)
parent_span_id_ctx: ContextVar[Optional[str]] = ContextVar(
    "parent_span_id", default=None
)
endpoint_ctx: ContextVar[Optional[str]] = ContextVar("endpoint", default=None)


def set_correlation_context(
    *,
    correlation_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    parent_span_id: Optional[str] = None,
    endpoint: Optional[str] = None,
) -> None:
    """Populate correlation context vars for the current async task."""
    if correlation_id is not None:
        correlation_id_ctx.set(correlation_id)
    if trace_id is not None:
        trace_id_ctx.set(trace_id)
    if parent_span_id is not None:
        parent_span_id_ctx.set(parent_span_id)
    if endpoint is not None:
        endpoint_ctx.set(endpoint)


def get_correlation_id() -> Optional[str]:
    return correlation_id_ctx.get()


def get_trace_id() -> Optional[str]:
    return trace_id_ctx.get()


def get_parent_span_id() -> Optional[str]:
    return parent_span_id_ctx.get()


def get_endpoint() -> Optional[str]:
    return endpoint_ctx.get()
