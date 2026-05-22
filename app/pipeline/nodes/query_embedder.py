"""Node 1: query embedder."""
from __future__ import annotations

import logging
from typing import Any

from app.pipeline.dependencies import PipelineDependencies
from app.pipeline.nodes.common import record_error
from app.pipeline.state import PipelineState

_log = logging.getLogger(__name__)

NODE_NAME = "query_embedder"


def make(deps: PipelineDependencies):
    def query_embedder_node(state: PipelineState) -> dict[str, Any]:
        query = state["query"]
        try:
            embedding = deps.embedder.embed(query)
            _log.info(
                "query_embedded",
                extra={
                    "processing_stage": NODE_NAME,
                    "embedding_dim": len(embedding),
                },
            )
            return {
                "query_embedding": embedding,
                "failed_node": None,
                "last_error_message": None,
                "last_error_type": None,
                "last_error_service": None,
            }
        except Exception as exc:  # noqa: BLE001 - intentional broad catch
            return record_error(NODE_NAME, exc, upstream_service="embedding")

    return query_embedder_node
