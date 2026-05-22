"""Node 3b: BM25 keyword search."""
from __future__ import annotations

import logging
from typing import Any

from app.core.config import get_settings
from app.pipeline.dependencies import PipelineDependencies
from app.pipeline.state import PipelineState

_log = logging.getLogger(__name__)

NODE_NAME = "keyword_search"


def make(deps: PipelineDependencies):
    def keyword_search_node(state: PipelineState) -> dict[str, Any]:
        settings = get_settings()
        query = state["query"]
        try:
            with deps.session_factory() as session:
                searcher = deps.bm25_search(session)
                results = searcher.search(query, top_k=settings.hybrid_topk_per_leg)
            _log.info(
                "bm25_search_succeeded",
                extra={
                    "processing_stage": NODE_NAME,
                    "result_count": len(results),
                },
            )
            return {"bm25_results": results, "bm25_failed": False}
        except Exception as exc:  # noqa: BLE001 - fallback to vector-only
            _log.warning(
                "bm25_search_failed_falling_back_to_vector",
                extra={
                    "processing_stage": NODE_NAME,
                    "exception": f"{type(exc).__name__}: {exc}",
                },
                exc_info=exc,
            )
            return {
                "bm25_results": [],
                "bm25_failed": True,
            }

    return keyword_search_node
