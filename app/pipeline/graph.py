"""LangGraph definition for the resilient hybrid-search RAG pipeline.

Graph topology
--------------

::

                          START
                            |
                            v
                   +-----------------+
                   |  query_embedder |--fail--> retry_handler
                   +-----------------+               |
                            |                       v
                            v                  (re-enter or
                   +-----------------+          error_handler)
                   |  query_checker  |
                   +-----------------+
                       |          \\
                  cache_hit       cache_miss
                       |              \\
                       |          +----+----+
                       |          v         v
                       |   semantic_search  keyword_search
                       |          \\        /
                       |           +------+
                       |              |
                       |              v
                       |       rrf_generation --fail--> retry_handler
                       |              |
                       |              v
                       |          rerank
                       |              |
                       |              v
                       |       context_builder
                       |              |
                       |              v
                       |      answer_generator --fail--> retry_handler
                       |              |
                       +--------------+
                                      |
                                      v
                              output_formatter
                                      |
                                      v
                                     END
"""
from __future__ import annotations

import logging
from typing import Callable

from langgraph.graph import END, START, StateGraph

from app.pipeline.dependencies import PipelineDependencies
from app.pipeline.nodes import (
    answer_generator,
    context_builder,
    error_handler,
    keyword_search,
    output_formatter,
    query_checker,
    query_embedder,
    rerank,
    retry_handler,
    rrf_generation,
    semantic_search,
)
from app.pipeline.state import PipelineState

_log = logging.getLogger(__name__)


def _route_after_query_embedder(state: PipelineState) -> str:
    return "retry_handler" if state.get("failed_node") else "query_checker"


def _route_after_query_checker(state: PipelineState) -> list[str]:
    if state.get("cache_hit"):
        return ["output_formatter"]
    return ["semantic_search", "keyword_search"]


def _route_after_rrf(state: PipelineState) -> str:
    return "retry_handler" if state.get("failed_node") else "rerank"


def _route_after_answer(state: PipelineState) -> str:
    return "retry_handler" if state.get("failed_node") else "output_formatter"


def _route_after_retry(state: PipelineState) -> str:
    return retry_handler.route_after_retry(state)


def build_graph(deps: PipelineDependencies) -> Callable:
    """Compile and return the LangGraph pipeline ready for invocation."""
    g = StateGraph(PipelineState)

    g.add_node("query_embedder", query_embedder.make(deps))
    g.add_node("query_checker", query_checker.make(deps))
    g.add_node("semantic_search", semantic_search.make(deps))
    g.add_node("keyword_search", keyword_search.make(deps))
    g.add_node("rrf_generation", rrf_generation.make())
    g.add_node("rerank", rerank.make(deps))
    g.add_node("context_builder", context_builder.make())
    g.add_node("answer_generator", answer_generator.make(deps))
    g.add_node("output_formatter", output_formatter.make(deps))
    g.add_node("retry_handler", retry_handler.make())
    g.add_node("error_handler", error_handler.make())

    g.add_edge(START, "query_embedder")

    g.add_conditional_edges(
        "query_embedder",
        _route_after_query_embedder,
        {"retry_handler": "retry_handler", "query_checker": "query_checker"},
    )

    g.add_conditional_edges(
        "query_checker",
        _route_after_query_checker,
        ["semantic_search", "keyword_search", "output_formatter"],
    )

    g.add_edge("semantic_search", "rrf_generation")
    g.add_edge("keyword_search", "rrf_generation")

    g.add_conditional_edges(
        "rrf_generation",
        _route_after_rrf,
        {"retry_handler": "retry_handler", "rerank": "rerank"},
    )

    g.add_edge("rerank", "context_builder")
    g.add_edge("context_builder", "answer_generator")

    g.add_conditional_edges(
        "answer_generator",
        _route_after_answer,
        {"retry_handler": "retry_handler", "output_formatter": "output_formatter"},
    )

    g.add_conditional_edges(
        "retry_handler",
        _route_after_retry,
        {
            "query_embedder": "query_embedder",
            "answer_generator": "answer_generator",
            "semantic_search": "semantic_search",
            "error_handler": "error_handler",
        },
    )

    g.add_edge("output_formatter", END)
    g.add_edge("error_handler", END)

    return g.compile()
