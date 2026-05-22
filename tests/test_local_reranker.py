"""Tests for the local cross-encoder reranker.

We inject a fake CrossEncoder via ``RerankerClient(model=fake)`` so the
tests do not download/load any real model. A separate test exercises the
lazy-load path by stubbing :func:`_load_cross_encoder`.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.core.exceptions import RerankerError
from app.pipeline.types import ScoredChunk
from app.services import reranker as reranker_module
from app.services.reranker import RerankerClient


def _make_chunks(n: int = 3) -> list[ScoredChunk]:
    return [
        ScoredChunk(
            chunk_id=f"c{i}",
            doc_id="d",
            content=f"content {i}",
            page_no=i,
            score=0.0,
            source="fused",
        )
        for i in range(n)
    ]


def test_reranker_returns_top_n_sorted_by_score():
    fake_model = MagicMock()
    # Out-of-order scores so we can see the sort actually happens.
    fake_model.predict.return_value = [0.10, 0.95, 0.50]

    client = RerankerClient(model=fake_model)
    out = client.rerank("query", _make_chunks(3), top_n=2)

    assert [c.chunk_id for c in out] == ["c1", "c2"]
    assert out[0].score == pytest.approx(0.95)
    assert out[0].source == "rerank"


def test_reranker_with_empty_chunks_returns_empty():
    client = RerankerClient(model=MagicMock())
    assert client.rerank("query", [], top_n=5) == []


def test_reranker_wraps_inference_error_as_reranker_error():
    fake_model = MagicMock()
    fake_model.predict.side_effect = RuntimeError("CUDA OOM")
    client = RerankerClient(model=fake_model)

    with pytest.raises(RerankerError) as ei:
        client.rerank("query", _make_chunks(2), top_n=1)
    assert "CUDA OOM" in str(ei.value)


def test_reranker_lazy_loads_model_singleton(monkeypatch):
    """When no model is injected, the client lazily calls _load_cross_encoder."""
    reranker_module._model_singleton = None
    reranker_module._loaded_model_name = None

    fake_model = MagicMock()
    fake_model.predict.return_value = [0.42]

    def _fake_loader():
        return fake_model

    monkeypatch.setattr(reranker_module, "_load_cross_encoder", _fake_loader)

    client = RerankerClient(model=None)
    out = client.rerank("q", _make_chunks(1), top_n=1)
    assert out[0].score == pytest.approx(0.42)
    fake_model.predict.assert_called_once()


def test_reranker_top_n_truncates():
    fake_model = MagicMock()
    fake_model.predict.return_value = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    client = RerankerClient(model=fake_model)
    out = client.rerank("q", _make_chunks(6), top_n=3)
    assert len(out) == 3
    assert [c.chunk_id for c in out] == ["c0", "c1", "c2"]
