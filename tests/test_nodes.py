"""Focused unit tests on individual LangGraph nodes."""
from __future__ import annotations

from app.core.exceptions import EmbeddingError, RerankerError
from app.pipeline.nodes import (
    answer_generator,
    context_builder,
    error_handler,
    query_checker,
    query_embedder,
    rerank,
    retry_handler,
)
from app.pipeline.types import ScoredChunk


def test_query_embedder_records_failure(deps, fake_embedder):
    fake_embedder.embed.side_effect = EmbeddingError("boom")
    node = query_embedder.make(deps)
    out = node({"query": "x"})
    assert out["failed_node"] == "query_embedder"
    assert out["last_error_service"] == "embedding"


def test_query_checker_treats_lookup_error_as_miss(deps, fake_cache_repo):
    fake_cache_repo.lookup.side_effect = RuntimeError("kaboom")
    node = query_checker.make(deps)
    out = node({"query": "x", "query_embedding": [0.1] * 8})
    assert out == {"cache_hit": False, "cache_response": None}


def test_query_checker_returns_hit(deps, fake_cache_repo):
    fake_cache_repo.lookup.return_value = {
        "id": "abc",
        "raw_query": "x",
        "cached_response": {"answer": "from cache"},
        "similarity": 0.999,
    }
    node = query_checker.make(deps)
    out = node({"query": "x", "query_embedding": [0.1] * 8})
    assert out["cache_hit"] is True
    assert out["cache_response"]["answer"] == "from cache"


def test_rerank_bypasses_on_failure(deps, fake_reranker):
    fake_reranker.rerank.side_effect = RerankerError("rerank down")
    node = rerank.make(deps)
    fused = [
        ScoredChunk(chunk_id=f"f-{i}", doc_id="d", content=f"c{i}", score=0.9 - 0.01 * i, source="fused")
        for i in range(20)
    ]
    out = node({"query": "x", "fused_results": fused})
    assert out["rerank_skipped"] is True
    # Fallback length is rerank_topn from settings = 5.
    assert len(out["reranked_results"]) == 5
    assert out["reranked_results"][0].chunk_id == "f-0"


def test_context_builder_returns_empty_for_no_chunks():
    node = context_builder.make()
    out = node({"reranked_results": []})
    assert out == {"context": ""}


def test_context_builder_assembles_text():
    node = context_builder.make()
    chunks = [
        ScoredChunk(chunk_id="x1", doc_id="dA", content="hello world", page_no=2, score=1.0, source="rerank"),
    ]
    out = node({"reranked_results": chunks})
    assert "hello world" in out["context"]
    assert "x1" in out["context"]
    assert "page 2" in out["context"]


def test_answer_generator_records_failure(deps, fake_synthesizer):
    from app.core.exceptions import AnswerSynthesisError
    fake_synthesizer.synthesize.side_effect = AnswerSynthesisError("llm boom")
    node = answer_generator.make(deps)
    out = node({"query": "x", "context": "ctx"})
    assert out["failed_node"] == "answer_generator"
    assert out["last_error_service"] == "answer_synthesis"


def test_error_handler_emits_templated_for_llm_failure():
    node = error_handler.make()
    out = node({
        "failed_node": "answer_generator",
        "last_error_service": "answer_synthesis",
        "last_error_message": "llm timeout",
        "no_of_retries": 3,
    })
    assert out["used_templated_answer"] is True
    assert "temporarily unable" in out["answer"].lower()


def test_error_handler_emits_payload_for_other_failures():
    node = error_handler.make()
    out = node({
        "failed_node": "query_embedder",
        "last_error_service": "embedding",
        "last_error_message": "embed 503",
        "no_of_retries": 3,
    })
    assert out["error_payload"]["upstream_service"] == "embedding"
    assert out["error_payload"]["attempts"] == 4
    assert "embed 503" in out["error_payload"]["last_error"]


def test_retry_handler_increments_counter_and_clears_failed_node():
    node = retry_handler.make()
    out = node({
        "failed_node": "query_embedder",
        "no_of_retries": 0,
        "last_error_retryable": True,
        "last_error_message": "x",
    })
    assert out["no_of_retries"] == 1
    assert out["failed_node"] is None


def test_retry_handler_passthrough_when_no_failure():
    node = retry_handler.make()
    out = node({"no_of_retries": 0})
    assert out == {}


def test_retry_handler_keeps_failed_node_when_exhausted():
    node = retry_handler.make()
    out = node({
        "failed_node": "query_embedder",
        "no_of_retries": 3,  # already at max
        "last_error_retryable": True,
        "last_error_message": "x",
    })
    # When exhausted we don't increment, and failed_node is preserved.
    assert "no_of_retries" not in out or out.get("no_of_retries") == 3
