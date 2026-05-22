"""FastAPI middleware that establishes correlation/trace context per request."""
from __future__ import annotations

import logging
import time
import uuid
from typing import Awaitable, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.correlation import set_correlation_context

_log = logging.getLogger(__name__)


class CorrelationMiddleware(BaseHTTPMiddleware):
    """Populates correlation context vars and adds them to the response."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        correlation_id = (
            request.headers.get("X-Correlation-ID")
            or request.headers.get("x-correlation-id")
            or str(uuid.uuid4())
        )
        trace_id = request.headers.get("trace_id") or request.headers.get("Trace-Id")
        parent_span_id = request.headers.get("parent_span_id") or request.headers.get(
            "Parent-Span-Id"
        )

        set_correlation_context(
            correlation_id=correlation_id,
            trace_id=trace_id,
            parent_span_id=parent_span_id,
            endpoint=request.url.path,
        )

        start = time.perf_counter()
        _log.info(
            "request_received",
            extra={
                "http_method": request.method,
                "client_host": getattr(request.client, "host", None),
                "user_agent": request.headers.get("user-agent"),
            },
        )

        response = await call_next(request)

        response.headers["X-Correlation-ID"] = correlation_id
        if trace_id:
            response.headers["trace_id"] = trace_id

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _log.info(
            "request_completed",
            extra={
                "http_method": request.method,
                "response_status_code": response.status_code,
                "response_time_ms": round(elapsed_ms, 2),
            },
        )
        return response
