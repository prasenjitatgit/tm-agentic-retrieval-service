"""Langfuse client wrapper.

We deliberately keep the Langfuse integration optional and best-effort:
the pipeline must succeed even if Langfuse is misconfigured or
unreachable. When ``LANGFUSE_ENABLED`` is false, this module returns
no-op span objects so callers can use the same context-manager API in
production and tests.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from app.core.config import get_settings

_log = logging.getLogger(__name__)

try:  # pragma: no cover - optional dependency import
    from langfuse import Langfuse  # type: ignore
except Exception:  # noqa: BLE001
    Langfuse = None  # type: ignore[assignment]


_client: Optional[Any] = None


def get_langfuse() -> Optional[Any]:
    global _client
    settings = get_settings()
    if not settings.langfuse_enabled or Langfuse is None:
        return None
    if _client is not None:
        return _client
    try:
        _client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    except Exception as exc:  # noqa: BLE001
        _log.warning(
            "langfuse_init_failed",
            extra={"exception": f"{type(exc).__name__}: {exc}"},
        )
        _client = None
    return _client


class _NoopSpan:
    def update(self, **_kwargs: Any) -> None: ...
    def end(self) -> None: ...

    def __enter__(self) -> "_NoopSpan":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.end()


@contextmanager
def langfuse_span(
    name: str,
    *,
    trace_id: Optional[str],
    parent_span_id: Optional[str],
    metadata: Optional[dict[str, Any]] = None,
    input_value: Any = None,
) -> Iterator[Any]:
    """Context manager that yields a Langfuse span (or no-op).

    Per spec, ``trace_id`` and ``parent_span_id`` from the inbound request
    headers are used to attach this pipeline execution as a child span of
    the upstream caller's trace.
    """
    client = get_langfuse()
    if client is None or not trace_id:
        yield _NoopSpan()
        return

    span: Any = _NoopSpan()
    try:
        # Langfuse v2 API: create a span attached to an existing trace.
        span = client.span(
            trace_id=trace_id,
            parent_observation_id=parent_span_id,
            name=name,
            metadata=metadata or {},
            input=input_value,
        )
        yield span
    except Exception as exc:  # noqa: BLE001
        _log.warning(
            "langfuse_span_failed",
            extra={"name": name, "exception": f"{type(exc).__name__}: {exc}"},
        )
        yield _NoopSpan()
    finally:
        try:
            span.end()
        except Exception:  # noqa: BLE001 - best-effort
            pass
