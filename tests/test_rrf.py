"""Unit tests for the Reciprocal Rank Fusion implementation."""
from __future__ import annotations

from app.pipeline.nodes.rrf_generation import reciprocal_rank_fusion
from app.pipeline.types import ScoredChunk


def _chunk(cid: str, content: str = "x", source: str = "vector") -> ScoredChunk:
    return ScoredChunk(
        chunk_id=cid, doc_id=f"d-{cid}", content=content, score=0.0, source=source
    )


def test_rrf_fuses_two_disjoint_lists():
    vector = [_chunk("v1"), _chunk("v2"), _chunk("v3")]
    bm25 = [_chunk("b1", source="bm25"), _chunk("b2", source="bm25")]

    fused = reciprocal_rank_fusion(vector, bm25, k=60, top_n=10)
    ids = [c.chunk_id for c in fused]

    assert set(ids) == {"v1", "v2", "v3", "b1", "b2"}
    assert all(c.source == "fused" for c in fused)


def test_rrf_ranks_shared_chunks_higher():
    # A chunk appearing in BOTH lists should beat singletons.
    shared = _chunk("shared")
    vector = [shared, _chunk("v2"), _chunk("v3")]
    bm25 = [shared, _chunk("b2", source="bm25")]

    fused = reciprocal_rank_fusion(vector, bm25, k=60, top_n=5)
    assert fused[0].chunk_id == "shared"
    # Shared score = 2/(60+1)
    expected = 2.0 / 61.0
    assert abs(fused[0].score - expected) < 1e-9


def test_rrf_respects_top_n():
    lists = [
        [_chunk(f"a{i}") for i in range(10)],
        [_chunk(f"b{i}", source="bm25") for i in range(10)],
    ]
    fused = reciprocal_rank_fusion(*lists, k=60, top_n=5)
    assert len(fused) == 5
