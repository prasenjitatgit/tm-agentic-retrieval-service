"""Tests for the contextual fallback matrix and retry/error handling."""
from __future__ import annotations

from app.core.exceptions import (
    AnswerSynthesisError,
    EmbeddingError,
    KeywordSearchError,
    RerankerError,
    VectorSearchError,
)
from app.pipeline.graph import build_graph


def _initial(query: str = "test query"):
    return {
        "query": query,
        "no_of_retries": 0,
        "cache_hit": False,
        "vector_failed": False,
        "bm25_failed": False,
        "rerank_skipped": False,
        "used_templated_answer": False,
        "terminate": False,
        "failed_node": None,
    }


def test_vector_failure_falls_back_to_bm25_only(deps, fake_vector_search):
    fake_vector_search.search.side_effect = VectorSearchError("pgvector dead")

    graph = build_graph(deps)
    state = graph.invoke(_initial())

    assert state.get("error_payload") is None
    assert state["vector_failed"] is True
    assert state["bm25_failed"] is False
    assert state["answer"] == "Synthesized answer from context."


def test_bm25_failure_falls_back_to_vector_only(deps, fake_bm25_search):
    fake_bm25_search.search.side_effect = KeywordSearchError("BM25 borked")

    graph = build_graph(deps)
    state = graph.invoke(_initial())

    assert state.get("error_payload") is None
    assert state["bm25_failed"] is True
    assert state["vector_failed"] is False
    assert state["answer"] == "Synthesized answer from context."


def test_both_searches_failing_routes_to_error_handler(
    deps, fake_vector_search, fake_bm25_search
):
    fake_vector_search.search.side_effect = VectorSearchError("pgvector dead")
    fake_bm25_search.search.side_effect = KeywordSearchError("BM25 borked")

    graph = build_graph(deps)
    state = graph.invoke(_initial())

    payload = state.get("error_payload")
    assert payload is not None
    assert payload["error_code"] == "BOTH_SEARCHES_FAILED"
    assert payload["upstream_service"] == "hybrid_search"


def test_reranker_failure_bypasses_rerank(deps, fake_reranker, fake_synthesizer):
    fake_reranker.rerank.side_effect = RerankerError("rerank gateway 502")

    graph = build_graph(deps)
    state = graph.invoke(_initial())

    assert state.get("error_payload") is None
    assert state["rerank_skipped"] is True
    # We still synthesized an answer using the fused fallback context.
    fake_synthesizer.synthesize.assert_called_once()


def test_llm_failure_retries_then_templated_answer(deps, fake_synthesizer):
    fake_synthesizer.synthesize.side_effect = AnswerSynthesisError("LLM timeout")

    graph = build_graph(deps)
    state = graph.invoke(_initial())

    # 1 original attempt + 3 retries = 4 total invocations
    assert fake_synthesizer.synthesize.call_count == 4
    assert state["used_templated_answer"] is True
    assert "temporarily unable" in state["answer"].lower()
    # No surfaced error payload because we returned a templated answer.
    assert state.get("error_payload") is None


def test_embedding_failure_emits_error_payload(deps, fake_embedder):
    fake_embedder.embed.side_effect = EmbeddingError("embed model 503")

    graph = build_graph(deps)
    state = graph.invoke(_initial())

    payload = state.get("error_payload")
    assert payload is not None
    assert payload["upstream_service"] == "embedding"
    # 1 original + 3 retries  -> attempts == 4
    assert payload["attempts"] == 4
    assert "embed model 503" in payload["last_error"]


def test_retry_handler_respects_max_retries(deps, fake_embedder):
    fake_embedder.embed.side_effect = EmbeddingError("embed boom")

    graph = build_graph(deps)
    state = graph.invoke(_initial())

    # Original attempt + 3 retries before giving up.
    assert fake_embedder.embed.call_count == 4
    assert state["no_of_retries"] == 3
    assert state.get("error_payload") is not None
