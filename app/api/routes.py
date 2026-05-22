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


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}
