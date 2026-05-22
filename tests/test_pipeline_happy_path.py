"""End-to-end tests of the LangGraph pipeline (happy path + cache hit)."""
from __future__ import annotations

from app.pipeline.graph import build_graph


def _initial(query: str = "What is the leave policy?"):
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


def test_happy_path_produces_synthesized_answer(deps, fake_synthesizer):
    graph = build_graph(deps)
    state = graph.invoke(_initial())

    assert state.get("error_payload") is None
    assert state["answer"] == "Synthesized answer from context."
    assert state["used_templated_answer"] is False
    assert state.get("rerank_skipped") is False
    fake_synthesizer.synthesize.assert_called_once()


def test_cache_hit_short_circuits(deps, fake_cache_repo, fake_synthesizer):
    fake_cache_repo.lookup.return_value = {
        "id": "cached-id",
        "raw_query": "What is the leave policy?",
        "cached_response": {"answer": "Cached leave policy answer."},
        "similarity": 0.99,
    }

    graph = build_graph(deps)
    state = graph.invoke(_initial())

    assert state["answer"] == "Cached leave policy answer."
    # Synthesizer must NOT be called on cache hit.
    fake_synthesizer.synthesize.assert_not_called()


def test_output_formatter_inserts_into_cache_on_synthesis(
    deps, fake_cache_repo, fake_synthesizer
):
    fake_cache_repo.lookup.return_value = None  # miss
    graph = build_graph(deps)
    graph.invoke(_initial())

    fake_synthesizer.synthesize.assert_called_once()
    fake_cache_repo.insert.assert_called_once()
    kwargs = fake_cache_repo.insert.call_args.kwargs
    assert kwargs["raw_query"] == "What is the leave policy?"
    assert kwargs["cached_response"]["answer"] == "Synthesized answer from context."
