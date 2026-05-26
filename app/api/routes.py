"""FastAPI routes for ``/v1/retrieval/query``."""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from app.models.schemas import ErrorResponse, QueryRequest, QueryResponse
from app.pipeline.dependencies import PipelineDependencies
from app.pipeline.runner import run_pipeline

_log = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["retrieval"])


def get_pipeline_dependencies(request: Request) -> Optional[PipelineDependencies]:
    """Resolve a pipeline-dependencies override from the FastAPI app state.

    Tests inject a fully-faked ``PipelineDependencies`` onto
    ``app.state.pipeline_dependencies``; production leaves it ``None`` so
    the runner builds the real one.
    """
    return getattr(request.app.state, "pipeline_dependencies", None)


@router.post(
    "/retrieval/query",
    response_model=QueryResponse,
    responses={
        502: {"model": ErrorResponse, "description": "Upstream failure"},
        503: {"model": ErrorResponse, "description": "Service unavailable"},
    },
)
def retrieval_query(
    body: QueryRequest,
    deps: Optional[PipelineDependencies] = Depends(get_pipeline_dependencies),
    trace_id: Optional[str] = Header(default=None),
    parent_span_id: Optional[str] = Header(default=None),
    x_correlation_id: Optional[str] = Header(default=None, alias="X-Correlation-ID"),
) -> JSONResponse:
    """Run the resilient hybrid-search RAG pipeline for ``body.query``."""
    _log.info(
        "retrieval_query_received",
        extra={
            "query_chars": len(body.query),
            "has_trace_id": bool(trace_id),
            "has_parent_span_id": bool(parent_span_id),
        },
    )

    result = run_pipeline(
        query=body.query,
        correlation_id=x_correlation_id,
        trace_id=trace_id,
        parent_span_id=parent_span_id,
        deps=deps,
    )

    if result.is_error:
        payload = result.error_payload or {}
        # Map terminal pipeline failures to 502 Bad Gateway since the
        # ultimate cause is an upstream dependency.
        return JSONResponse(status_code=502, content=payload)

    return JSONResponse(
        status_code=200,
        content={"answer": result.answer},
    )


@router.post("/retrieval/debug")
def retrieval_debug(
    body: QueryRequest,
    deps: Optional[PipelineDependencies] = Depends(get_pipeline_dependencies),
) -> JSONResponse:
    """Debug endpoint: returns full pipeline state for diagnosis."""
    from app.pipeline.runner import run_pipeline, build_default_dependencies, build_graph, PipelineState

    deps = deps or build_default_dependencies()
    graph = build_graph(deps)

    initial: PipelineState = {
        "query": body.query,
        "correlation_id": "debug",
        "trace_id": None,
        "parent_span_id": None,
        "no_of_retries": 0,
        "cache_hit": False,
        "vector_failed": False,
        "bm25_failed": False,
        "rerank_skipped": False,
        "used_templated_answer": False,
        "terminate": False,
        "failed_node": None,
    }

    final_state = graph.invoke(initial)

    # Summarize results for readability
    debug_info = {
        "query": final_state.get("query"),
        "embedding_dim": len(final_state.get("query_embedding") or []),
        "cache_hit": final_state.get("cache_hit"),
        "vector_failed": final_state.get("vector_failed"),
        "bm25_failed": final_state.get("bm25_failed"),
        "vector_result_count": len(final_state.get("vector_results") or []),
        "bm25_result_count": len(final_state.get("bm25_results") or []),
        "fused_result_count": len(final_state.get("fused_results") or []),
        "rerank_skipped": final_state.get("rerank_skipped"),
        "reranked_result_count": len(final_state.get("reranked_results") or []),
        "context_chars": len(final_state.get("context") or ""),
        "context_preview": (final_state.get("context") or "")[:1000],
        "answer": final_state.get("answer"),
        "error_payload": final_state.get("error_payload"),
        "failed_node": final_state.get("failed_node"),
        "last_error_message": final_state.get("last_error_message"),
        "no_of_retries": final_state.get("no_of_retries"),
    }
    return JSONResponse(status_code=200, content=debug_info)


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}
