"""Node 3a: semantic (vector) search.

Failure handling note
---------------------
Per the contextual fallback matrix, a failure of *just* the vector leg must
not kill the pipeline. We therefore record the failure on state but
*do not* mark ``failed_node`` (which would re-route through the retry
handler). The hybrid-search gate downstream resolves the combined state.
"""
from __future__ import annotations

import logging
from typing import Any

from app.core.config import get_settings
from app.pipeline.dependencies import PipelineDependencies
from app.pipeline.state import PipelineState

_log = logging.getLogger(__name__)

NODE_NAME = "semantic_search"


def make(deps: PipelineDependencies):
    def semantic_search_node(state: PipelineState) -> dict[str, Any]:
        settings = get_settings()
        embedding = state.get("query_embedding") or []
        try:
            with deps.session_factory() as session:
                searcher = deps.vector_search(session)
                results = searcher.search(
                    embedding, top_k=settings.hybrid_topk_per_leg
                )
            _log.info(
                "semantic_search_succeeded",
                extra={
                    "processing_stage": NODE_NAME,
                    "result_count": len(results),
                },
            )
            return {"vector_results": results, "vector_failed": False}
        except Exception as exc:  # noqa: BLE001 - fallback to BM25-only
            _log.warning(
                "semantic_search_failed_falling_back_to_bm25",
                extra={
                    "processing_stage": NODE_NAME,
                    "exception": f"{type(exc).__name__}: {exc}",
                },
                exc_info=exc,
            )
            return {
                "vector_results": [],
                "vector_failed": True,
            }

    return semantic_search_node
