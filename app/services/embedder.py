"""Client for the embedding model (``llama-nemotron-embed-1b-v2``).

Wrapped with the dedicated ``embedding_breaker`` circuit breaker. Failures
raise :class:`EmbeddingError` preserving the original cause for the logs.
"""
from __future__ import annotations

import logging
from typing import List

import httpx

from app.core.circuit_breakers import embedding_breaker
from app.core.config import get_settings
from app.core.exceptions import EmbeddingError
from app.services.http import (
    get_http_client,
    llm_headers,
    log_llm_call,
    measure,
)

_log = logging.getLogger(__name__)


class EmbeddingClient:
    """Thin wrapper that returns a vector for a single query string."""

    def __init__(self, http_client: httpx.Client | None = None) -> None:
        self._http = http_client
        self._owns_client = http_client is None

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = get_http_client()
        return self._http

    @embedding_breaker
    def embed(self, query: str) -> List[float]:
        """Return the embedding vector for ``query``.

        Sends a payload compatible with NVIDIA's embeddings v1 API:

        ``{model, input: [str], input_type, encoding_format, truncate}``

        which is also accepted by OpenAI-style endpoints (they ignore the
        extra fields). Set ``EMBEDDING_INPUT_TYPE=""`` in the env to omit
        the NVIDIA-only fields entirely if your gateway rejects them.

        Raises :class:`EmbeddingError` on any I/O / HTTP failure. The
        circuit breaker decorator wraps this call so repeated failures will
        open the breaker.
        """
        settings = get_settings()
        body: dict = {
            "model": settings.embedding_model,
            "input": [query],
        }
        if settings.embedding_input_type:
            body["input_type"] = settings.embedding_input_type
        if settings.embedding_encoding_format:
            body["encoding_format"] = settings.embedding_encoding_format
        if settings.embedding_truncate:
            body["truncate"] = settings.embedding_truncate

        resp: httpx.Response | None = None
        try:
            with measure() as t:
                resp = self._client().post(
                    settings.embedding_api_url,
                    json=body,
                    headers=llm_headers(api_key=settings.embedding_api_key),
                )
            log_llm_call(
                target_url=settings.embedding_api_url,
                http_method="POST",
                response_status_code=resp.status_code,
                response_time_ms=t.elapsed_ms,
                request_body=body,
                response_body=_safe_json(resp),
                message=f"Invoked {settings.embedding_model} embedder",
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            upstream_body = _safe_json(exc.response) if exc.response is not None else None
            _log.error(
                "embedding_call_failed",
                extra={
                    "target_url": settings.embedding_api_url,
                    "response_status_code": exc.response.status_code if exc.response else None,
                    "upstream_response": upstream_body,
                    "exception": f"{type(exc).__name__}: {exc}",
                },
                exc_info=exc,
            )
            raise EmbeddingError(
                f"Embedding API {exc.response.status_code if exc.response else '?'}: "
                f"{upstream_body}",
                cause=exc,
            ) from exc
        except httpx.HTTPError as exc:
            _log.error(
                "embedding_call_failed",
                extra={
                    "target_url": settings.embedding_api_url,
                    "exception": f"{type(exc).__name__}: {exc}",
                },
                exc_info=exc,
            )
            raise EmbeddingError(
                f"Embedding API call failed: {exc}", cause=exc
            ) from exc

        try:
            embedding = data["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as exc:
            raise EmbeddingError(
                f"Malformed embedding response: {data}", cause=exc
            ) from exc

        if not isinstance(embedding, list):
            raise EmbeddingError(f"Embedding is not a list: {type(embedding)}")

        result = [float(v) for v in embedding]

        # Truncate to configured dimension if the model returns more
        # (e.g. Matryoshka models may return 2048 for input_type=query
        # while the DB stores 1024-dim vectors from ingestion).
        if len(result) > settings.embedding_dim:
            _log.info(
                "embedding_truncated",
                extra={
                    "original_dim": len(result),
                    "truncated_to": settings.embedding_dim,
                },
            )
            result = result[: settings.embedding_dim]

        return result

    def close(self) -> None:
        if self._owns_client and self._http is not None:
            self._http.close()
            self._http = None


def _safe_json(resp: httpx.Response):
    try:
        return resp.json()
    except Exception:  # noqa: BLE001 - response body might be non-JSON on error
        return {"text": resp.text}
