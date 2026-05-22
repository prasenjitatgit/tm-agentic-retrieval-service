"""Structured JSON logging.

Plain text logging is forbidden by the spec. Every log entry is emitted as a
pretty-printed JSON object that includes the base fields (timestamp,
correlation_id, log_level, service_name, endpoint, message) plus any extra
fields supplied via ``logger.<level>("...", extra={...})``.

A request middleware is responsible for populating the correlation context;
this logger merely renders it.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Mapping

from app.core.config import get_settings
from app.core.correlation import (
    get_correlation_id,
    get_endpoint,
    get_parent_span_id,
    get_trace_id,
)

# Reserved attributes on a stdlib LogRecord; anything outside of this set was
# attached by the caller via ``extra=...`` and is therefore considered
# structured payload that should be merged into the JSON output.
_RESERVED_RECORD_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
    }
)


def _truncate(value: Any, max_chars: int = 500) -> Any:
    """Best-effort truncation of large string payloads to keep logs sane."""
    if isinstance(value, str) and len(value) > max_chars:
        return value[:max_chars] + f"... <truncated {len(value) - max_chars} chars>"
    if isinstance(value, Mapping):
        return {k: _truncate(v, max_chars) for k, v in value.items()}
    if isinstance(value, list):
        return [_truncate(v, max_chars) for v in value]
    return value


class JsonFormatter(logging.Formatter):
    """Renders a LogRecord into pretty-printed JSON per the spec."""

    def __init__(self, service_name: str, pretty: bool = True):
        super().__init__()
        self.service_name = service_name
        self.pretty = pretty

    def format(self, record: logging.LogRecord) -> str:  # noqa: D401
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "correlation_id": get_correlation_id(),
            "log_level": record.levelname,
            "service_name": self.service_name,
            "endpoint": get_endpoint(),
            "message": record.getMessage(),
        }

        trace_id = get_trace_id()
        if trace_id:
            payload["trace_id"] = trace_id
        parent_span_id = get_parent_span_id()
        if parent_span_id:
            payload["parent_span_id"] = parent_span_id

        for key, value in record.__dict__.items():
            if key in _RESERVED_RECORD_KEYS or key.startswith("_"):
                continue
            if key in payload:
                continue
            payload[key] = _truncate(value)

        if record.exc_info:
            payload["stack_trace"] = self.formatException(record.exc_info)

        if self.pretty:
            return json.dumps(payload, default=str, indent=2, sort_keys=False)
        return json.dumps(payload, default=str, sort_keys=False)


def configure_logging() -> None:
    """Install the JSON formatter on the root logger.

    Idempotent — safe to call multiple times (e.g. during tests).
    """
    settings = get_settings()
    root = logging.getLogger()
    root.setLevel(settings.log_level.upper())

    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(JsonFormatter(service_name=settings.service_name, pretty=True))
    root.addHandler(handler)

    for noisy in ("uvicorn.access", "uvicorn.error"):
        logging.getLogger(noisy).handlers = [handler]
        logging.getLogger(noisy).propagate = False


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
