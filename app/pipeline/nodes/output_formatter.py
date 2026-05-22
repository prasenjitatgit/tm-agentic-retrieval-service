"""Node 8: output formatter.

Yields the final synthesized payload to the caller and (on success)
persists the (query, response) mapping back into the semantic cache so
subsequent identical / near-identical queries hit the cache.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any

from app.pipeline.dependencies import PipelineDependencies
from app.pipeline.state import PipelineState

_log = logging.getLogger(__name__)

NODE_NAME = "output_formatter"


def make(deps: PipelineDependencies):
    def output_formatter_node(state: PipelineState) -> dict[str, Any]:
        # Cache-hit short-circuit -- response was already produced upstream
        # and stored on the state. Nothing to persist.
        if state.get("cache_hit"):
            cached = state.get("cache_response") or {}
            answer = cached.get("answer") or cached.get("response") or ""
            _log.info(
                "output_from_cache",
                extra={"processing_stage": NODE_NAME, "answer_chars": len(answer)},
            )
            return {"answer": answer, "terminate": True}

        answer = state.get("answer", "")
        embedding = state.get("query_embedding") or []
        used_templated = state.get("used_templated_answer", False)

        # Persist successfully-synthesized non-templated answers only.
        if answer and not used_templated and embedding:
            try:
                with deps.session_factory() as session:
                    repo = deps.cache_repository(session)
                    doc_id = _derive_doc_id(state)
                    repo.insert(
                        raw_query=state["query"],
                        query_embedding=embedding,
                        cached_response={"answer": answer},
                        doc_id=doc_id,
                    )
                _log.info(
                    "cache_insert_success",
                    extra={"processing_stage": NODE_NAME},
                )
            except Exception as exc:  # noqa: BLE001 - cache insert is best-effort
                _log.warning(
                    "cache_insert_failed",
                    extra={
                        "processing_stage": NODE_NAME,
                        "exception": f"{type(exc).__name__}: {exc}",
                    },
                    exc_info=exc,
                )

        _log.info(
            "output_emitted",
            extra={
                "processing_stage": NODE_NAME,
                "answer_chars": len(answer),
                "used_templated_answer": used_templated,
            },
        )
        return {"answer": answer, "terminate": True}

    return output_formatter_node


def _derive_doc_id(state: PipelineState) -> uuid.UUID:
    """Pick a representative doc_id for the cache row.

    Uses the first reranked chunk's ``doc_id`` if available; otherwise a
    deterministic UUID5 from the query so repeated identical inputs produce
    consistent rows.
    """
    reranked = state.get("reranked_results") or []
    if reranked:
        try:
            return uuid.UUID(str(reranked[0].doc_id))
        except (ValueError, AttributeError, TypeError):
            return uuid.uuid5(uuid.NAMESPACE_DNS, str(reranked[0].doc_id))
    return uuid.uuid5(uuid.NAMESPACE_DNS, state.get("query", ""))
