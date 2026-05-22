"""Node 6: build the LLM context from the top reranked chunks."""
from __future__ import annotations

import logging
from typing import Any

from app.services.answer_synthesis import build_context
from app.pipeline.state import PipelineState

_log = logging.getLogger(__name__)

NODE_NAME = "context_builder"


def make(_deps=None):
    def context_builder_node(state: PipelineState) -> dict[str, Any]:
        chunks = state.get("reranked_results") or []
        context = build_context(chunks)
        _log.info(
            "context_built",
            extra={
                "processing_stage": NODE_NAME,
                "chunk_count": len(chunks),
                "context_chars": len(context),
            },
        )
        return {"context": context}

    return context_builder_node
