"""Node 7: invoke the answer-synthesis LLM."""
from __future__ import annotations

import logging
from typing import Any

from app.pipeline.dependencies import PipelineDependencies
from app.pipeline.nodes.common import record_error
from app.pipeline.state import PipelineState

_log = logging.getLogger(__name__)

NODE_NAME = "answer_generator"


def make(deps: PipelineDependencies):
    def answer_generator_node(state: PipelineState) -> dict[str, Any]:
        try:
            answer = deps.synthesizer.synthesize(
                state["query"],
                state.get("context", ""),
            )
            _log.info(
                "answer_generated",
                extra={
                    "processing_stage": NODE_NAME,
                    "answer_chars": len(answer),
                },
            )
            return {
                "answer": answer,
                "used_templated_answer": False,
                "failed_node": None,
                "last_error_message": None,
                "last_error_type": None,
                "last_error_service": None,
            }
        except Exception as exc:  # noqa: BLE001
            return record_error(NODE_NAME, exc, upstream_service="answer_synthesis")

    return answer_generator_node
