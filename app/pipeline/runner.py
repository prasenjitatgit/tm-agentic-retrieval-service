"""Pipeline runner: assembles dependencies, invokes the graph, post-processes."""
from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from sqlalchemy.orm import Session

from app.db.session import session_scope
from app.pipeline.dependencies import PipelineDependencies
from app.pipeline.graph import build_graph
from app.pipeline.state import PipelineState
from app.services.answer_synthesis import AnswerSynthesisClient
from app.services.embedder import EmbeddingClient
from app.services.reranker import RerankerClient
from app.tracing.langfuse_client import langfuse_span

_log = logging.getLogger(__name__)


@contextmanager
def _default_session_factory() -> Iterator[Session]:
    with session_scope() as session:
        yield session


def build_default_dependencies(
    *,
    session_factory=None,
    embedder: Optional[EmbeddingClient] = None,
    reranker: Optional[RerankerClient] = None,
    synthesizer: Optional[AnswerSynthesisClient] = None,
) -> PipelineDependencies:
    return PipelineDependencies(
        embedder=embedder or EmbeddingClient(),
        reranker=reranker or RerankerClient(),
        synthesizer=synthesizer or AnswerSynthesisClient(),
        session_factory=session_factory or _default_session_factory,
    )


class PipelineResult:
    """Wraps the LangGraph terminal state for callers."""

    def __init__(self, state: dict[str, Any]):
        self._state = state

    @property
    def state(self) -> dict[str, Any]:
        return self._state

    @property
    def is_error(self) -> bool:
        return self._state.get("error_payload") is not None

    @property
    def error_payload(self) -> Optional[dict[str, Any]]:
        return self._state.get("error_payload")

    @property
    def answer(self) -> str:
        return self._state.get("answer", "")


def run_pipeline(
    *,
    query: str,
    correlation_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    parent_span_id: Optional[str] = None,
    deps: Optional[PipelineDependencies] = None,
) -> PipelineResult:
    """Execute the LangGraph pipeline end-to-end for a single query."""
    deps = deps or build_default_dependencies()
    graph = build_graph(deps)

    initial: PipelineState = {
        "query": query,
        "correlation_id": correlation_id,
        "trace_id": trace_id,
        "parent_span_id": parent_span_id,
        "no_of_retries": 0,
        "cache_hit": False,
        "vector_failed": False,
        "bm25_failed": False,
        "rerank_skipped": False,
        "used_templated_answer": False,
        "terminate": False,
        "failed_node": None,
    }

    _log.info(
        "pipeline_invocation_start",
        extra={"query_chars": len(query)},
    )

    with langfuse_span(
        "retrieval_pipeline",
        trace_id=trace_id,
        parent_span_id=parent_span_id,
        metadata={"correlation_id": correlation_id},
        input_value={"query": query},
    ) as span:
        final_state = graph.invoke(initial)
        try:
            span.update(
                output={
                    "answer": final_state.get("answer"),
                    "error": final_state.get("error_payload"),
                }
            )
        except Exception:  # noqa: BLE001 - best-effort
            pass

    _log.info(
        "pipeline_invocation_complete",
        extra={
            "has_error": bool(final_state.get("error_payload")),
            "used_templated_answer": bool(final_state.get("used_templated_answer")),
            "retries": final_state.get("no_of_retries", 0),
        },
    )

    return PipelineResult(dict(final_state))
