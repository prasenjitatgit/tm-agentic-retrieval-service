"""LangGraph state container for the retrieval pipeline.

LangGraph uses ``TypedDict`` for state. We use ``total=False`` so individual
nodes can return partial updates that LangGraph then merges into the
canonical state object on each step.
"""
from __future__ import annotations

from typing import Any, List, Optional, TypedDict

from app.pipeline.types import ScoredChunk


class PipelineState(TypedDict, total=False):
    # Request context
    query: str
    correlation_id: Optional[str]
    trace_id: Optional[str]
    parent_span_id: Optional[str]

    # Cache flow
    cache_hit: bool
    cache_response: Optional[dict[str, Any]]

    # Embedding
    query_embedding: List[float]

    # Hybrid search legs
    vector_results: List[ScoredChunk]
    bm25_results: List[ScoredChunk]
    vector_failed: bool
    bm25_failed: bool

    # Fusion / rerank
    fused_results: List[ScoredChunk]
    reranked_results: List[ScoredChunk]
    rerank_skipped: bool

    # Synthesis
    context: str
    answer: str
    used_templated_answer: bool

    # Retry / error machinery
    failed_node: Optional[str]
    no_of_retries: int
    last_error_message: Optional[str]
    last_error_type: Optional[str]
    last_error_service: Optional[str]
    last_error_retryable: bool
    error_payload: Optional[dict[str, Any]]
    terminate: bool
