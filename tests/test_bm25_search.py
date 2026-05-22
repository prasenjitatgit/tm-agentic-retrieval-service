"""Unit tests for the BM25 service using a tiny in-memory corpus."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.core.exceptions import KeywordSearchError
from app.services.bm25_search import BM25SearchService


def _fake_session(corpus):
    session = MagicMock()
    execution = MagicMock()
    mapping_result = MagicMock()
    mapping_result.all.return_value = corpus
    execution.mappings.return_value = mapping_result
    session.execute.return_value = execution
    return session


def test_bm25_returns_relevant_chunks_first():
    corpus = [
        {"chunk_id": "a", "doc_id": "d1", "content": "leave policy maternity benefits", "page_no": 1},
        {"chunk_id": "b", "doc_id": "d1", "content": "purchase order workflow", "page_no": 2},
        {"chunk_id": "c", "doc_id": "d2", "content": "annual leave entitlement", "page_no": 3},
    ]
    svc = BM25SearchService(_fake_session(corpus))
    results = svc.search("leave policy", top_k=5)
    ids = [r.chunk_id for r in results]
    assert "a" in ids
    assert ids[0] in {"a", "c"}  # both have 'leave'


def test_bm25_returns_empty_for_no_match():
    corpus = [{"chunk_id": "a", "doc_id": "d", "content": "completely unrelated", "page_no": 1}]
    svc = BM25SearchService(_fake_session(corpus))
    results = svc.search("xyznotword", top_k=5)
    assert results == []


def test_bm25_rejects_empty_query():
    svc = BM25SearchService(_fake_session([]))
    with pytest.raises(KeywordSearchError):
        svc.search("   ", top_k=5)
