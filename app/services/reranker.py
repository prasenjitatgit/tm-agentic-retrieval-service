"""Local cross-encoder reranker.

The reranker model (``ms-marco-MiniLM-L-6-v2``, 22M params) is loaded
**in-process** via ``sentence-transformers``' :class:`CrossEncoder`. No
HTTP call is made; the model is either downloaded from HuggingFace on
first use or loaded from a local directory if ``rerank_model`` points to
one.

Even though the call is local, we still wrap it with the dedicated
``reranker_breaker`` circuit breaker so transient model load / inference
failures (OOM, missing weights, CUDA driver hiccup, …) don't cascade into
the rest of the pipeline — failures fall back to ``fused_results[:5]``
per the spec.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, List, Optional

from app.core.circuit_breakers import reranker_breaker
from app.core.config import get_settings
from app.core.exceptions import RerankerError
from app.pipeline.types import ScoredChunk

_log = logging.getLogger(__name__)


# Module-level singleton so the heavy model is loaded only once per process.
_model_lock = threading.Lock()
_model_singleton: Optional[Any] = None
_loaded_model_name: Optional[str] = None


def _load_cross_encoder():
    """Lazily import + load the local CrossEncoder model."""
    global _model_singleton, _loaded_model_name
    settings = get_settings()
    with _model_lock:
        if _model_singleton is not None and _loaded_model_name == settings.rerank_model:
            return _model_singleton
        try:
            # Import here so unit tests that mock the client don't pay
            # the multi-second import cost of torch / sentence-transformers.
            from sentence_transformers import CrossEncoder  # type: ignore
        except ImportError as exc:  # pragma: no cover - dep is required at runtime
            raise RerankerError(
                "sentence-transformers is not installed; cannot load local reranker.",
                cause=exc,
            ) from exc

        _log.info(
            "reranker_model_loading",
            extra={
                "model": settings.rerank_model,
                "device": settings.rerank_device,
                "max_length": settings.rerank_max_length,
            },
        )
        t0 = time.perf_counter()
        try:
            model = CrossEncoder(
                settings.rerank_model,
                device=settings.rerank_device,
                max_length=settings.rerank_max_length,
            )
        except Exception as exc:  # noqa: BLE001
            raise RerankerError(
                f"Failed to load local reranker model "
                f"{settings.rerank_model!r}: {exc}",
                cause=exc,
            ) from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _log.info(
            "reranker_model_loaded",
            extra={
                "model": settings.rerank_model,
                "load_time_ms": round(elapsed_ms, 2),
            },
        )
        _model_singleton = model
        _loaded_model_name = settings.rerank_model
        return _model_singleton


class RerankerClient:
    """Local cross-encoder reranker.

    Parameters
    ----------
    model:
        Optional pre-loaded CrossEncoder instance. If ``None`` the module
        singleton is lazily loaded on first call (using the
        ``rerank_model`` / ``rerank_device`` settings).
    """

    def __init__(self, model: Optional[Any] = None) -> None:
        self._model = model

    def _get_model(self):
        if self._model is None:
            self._model = _load_cross_encoder()
        return self._model

    @reranker_breaker
    def rerank(
        self, query: str, chunks: List[ScoredChunk], top_n: int
    ) -> List[ScoredChunk]:
        if not chunks:
            return []

        settings = get_settings()
        pairs = [(query, c.content) for c in chunks]
        t0 = time.perf_counter()
        try:
            model = self._get_model()
            scores = model.predict(pairs, show_progress_bar=False)
            scores_list = [float(s) for s in scores]
        except RerankerError:
            raise
        except Exception as exc:  # noqa: BLE001
            _log.error(
                "reranker_inference_failed",
                extra={
                    "model": settings.rerank_model,
                    "device": settings.rerank_device,
                    "exception": f"{type(exc).__name__}: {exc}",
                },
                exc_info=exc,
            )
            raise RerankerError(
                f"Local reranker inference failed: {exc}", cause=exc
            ) from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        _log.info(
            f"Invoked {settings.rerank_model} reranker successfully",
            extra={
                "model": settings.rerank_model,
                "device": settings.rerank_device,
                "input_pairs": len(pairs),
                "response_time_ms": round(elapsed_ms, 2),
            },
        )

        ranked = sorted(
            zip(chunks, scores_list), key=lambda pair: pair[1], reverse=True
        )[:top_n]

        return [
            ScoredChunk(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                content=c.content,
                page_no=c.page_no,
                score=float(s),
                source="rerank",
            )
            for c, s in ranked
        ]

    def close(self) -> None:
        # The shared model singleton is intentionally left alive across
        # requests — releasing it here would force a costly reload.
        return None
