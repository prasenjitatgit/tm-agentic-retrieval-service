"""Node 4: Reciprocal Rank Fusion of vector + BM25 results.

If both legs failed, we record :class:`BothSearchesFailedError` and route
to the error handler (per fallback matrix).
"""
from __future__ import annotations

import logging
from typing import Any, Iterable, List

from app.core.config import get_settings
from app.core.exceptions import BothSearchesFailedError
from app.pipeline.nodes.common import record_error
from app.pipeline.state import PipelineState
from app.pipeline.types import ScoredChunk

_log = logging.getLogger(__name__)

NODE_NAME = "rrf_generation"


def reciprocal_rank_fusion(
    *ranked_lists: Iterable[ScoredChunk],
    k: int,
    top_n: int,
) -> List[ScoredChunk]:
    """Standard RRF: score(d) = sum_i 1 / (k + rank_i(d))."""
    fused: dict[str, dict[str, Any]] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            entry = fused.setdefault(
                chunk.chunk_id,
                {"chunk": chunk, "score": 0.0},
            )
            entry["score"] += 1.0 / (k + rank)

    ranked = sorted(fused.values(), key=lambda e: e["score"], reverse=True)
    out: List[ScoredChunk] = []
    for entry in ranked[:top_n]:
        base: ScoredChunk = entry["chunk"]
        out.append(
            ScoredChunk(
                chunk_id=base.chunk_id,
                doc_id=base.doc_id,
                content=base.content,
                page_no=base.page_no,
                score=float(entry["score"]),
                source="fused",
            )
        )
    return out


def make(_deps=None):  # deps unused; kept for symmetry with other nodes
    def rrf_node(state: PipelineState) -> dict[str, Any]:
        settings = get_settings()
        vector_results = state.get("vector_results") or []
        bm25_results = state.get("bm25_results") or []
        vector_failed = state.get("vector_failed", False)
        bm25_failed = state.get("bm25_failed", False)

        if vector_failed and bm25_failed:
            exc = BothSearchesFailedError(
                "Both vector and BM25 searches failed; cannot retrieve any chunks."
            )
            return record_error(NODE_NAME, exc)

        try:
            fused = reciprocal_rank_fusion(
                vector_results,
                bm25_results,
                k=settings.rrf_k,
                top_n=settings.hybrid_topk_per_leg,
            )
            _log.info(
                "rrf_completed",
                extra={
                    "processing_stage": NODE_NAME,
                    "vector_count": len(vector_results),
                    "bm25_count": len(bm25_results),
                    "fused_count": len(fused),
                    "vector_failed": vector_failed,
                    "bm25_failed": bm25_failed,
                },
            )
            return {"fused_results": fused}
        except Exception as exc:  # noqa: BLE001
            return record_error(NODE_NAME, exc)

    return rrf_node
