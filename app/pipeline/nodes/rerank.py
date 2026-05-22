"""Node 5: Cross-encoder rerank.

Per the fallback matrix, a reranker failure must NOT abort the pipeline.
Instead, the rerank step is bypassed and downstream consumers fall back to
``fused_results[:5]``.
"""
from __future__ import annotations

import logging
from typing import Any

from app.core.config import get_settings
from app.pipeline.dependencies import PipelineDependencies
from app.pipeline.state import PipelineState

_log = logging.getLogger(__name__)

NODE_NAME = "rerank"


def make(deps: PipelineDependencies):
    def rerank_node(state: PipelineState) -> dict[str, Any]:
        settings = get_settings()
        fused = state.get("fused_results") or []
        if not fused:
            return {"reranked_results": [], "rerank_skipped": True}

        try:
            reranked = deps.reranker.rerank(
                state["query"], fused, top_n=settings.rerank_topn
            )
            _log.info(
                "rerank_succeeded",
                extra={
                    "processing_stage": NODE_NAME,
                    "input_count": len(fused),
                    "output_count": len(reranked),
                },
            )
            return {"reranked_results": reranked, "rerank_skipped": False}
        except Exception as exc:  # noqa: BLE001 - bypass on failure
            _log.warning(
                "rerank_failed_bypassing",
                extra={
                    "processing_stage": NODE_NAME,
                    "exception": f"{type(exc).__name__}: {exc}",
                },
                exc_info=exc,
            )
            fallback = fused[: settings.rerank_topn]
            return {
                "reranked_results": fallback,
                "rerank_skipped": True,
                "last_error_message": f"{type(exc).__name__}: {exc}",
                "last_error_service": "reranker",
            }

    return rerank_node
