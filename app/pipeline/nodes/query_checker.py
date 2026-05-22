"""Node 2: semantic cache lookup (query checker)."""
from __future__ import annotations

import logging
from typing import Any

from app.pipeline.dependencies import PipelineDependencies
from app.pipeline.state import PipelineState

_log = logging.getLogger(__name__)

NODE_NAME = "query_checker"


def make(deps: PipelineDependencies):
    def query_checker_node(state: PipelineState) -> dict[str, Any]:
        embedding = state.get("query_embedding")
        if not embedding:
            return {"cache_hit": False, "cache_response": None}

        try:
            with deps.session_factory() as session:
                repo = deps.cache_repository(session)
                hit = repo.lookup(embedding)
        except Exception as exc:  # noqa: BLE001
            # Cache failures must NOT kill the pipeline. Log and treat as miss.
            _log.warning(
                "cache_lookup_failed_treating_as_miss",
                extra={"exception": f"{type(exc).__name__}: {exc}"},
                exc_info=exc,
            )
            return {"cache_hit": False, "cache_response": None}

        if hit is None:
            _log.info("cache_miss", extra={"processing_stage": NODE_NAME})
            return {"cache_hit": False, "cache_response": None}

        _log.info(
            "cache_hit",
            extra={
                "processing_stage": NODE_NAME,
                "similarity": hit.get("similarity"),
            },
        )
        return {"cache_hit": True, "cache_response": hit["cached_response"]}

    return query_checker_node


__all__ = ["make", "NODE_NAME"]
