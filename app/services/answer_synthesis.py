"""Client for the answer synthesis model (``llama-3.1-nemotron-nano-vl-8b-v1``)."""
from __future__ import annotations

import logging
from typing import List

import httpx

from app.core.circuit_breakers import answer_synthesis_breaker
from app.core.config import get_settings
from app.core.exceptions import AnswerSynthesisError
from app.pipeline.types import ScoredChunk
from app.services.http import (
    get_http_client,
    llm_headers,
    log_llm_call,
    measure,
)

_log = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are a precise enterprise retrieval assistant. Answer the user's question "
    "using ONLY the provided context. The context may contain structured data records — "
    "read them carefully to extract values. If multiple records match, sum or aggregate "
    "as the question requires. "
    "IMPORTANT: Respond with ONLY the final answer in 1-3 sentences. Do NOT show your "
    "reasoning steps, calculations, or thought process. Just give the direct answer. "
    "If the answer is not present in the context, respond with "
    "'I do not have enough information to answer that.'"
)


def build_context(chunks: List[ScoredChunk]) -> str:
    """Concatenate top-N chunks into a single context string."""
    parts: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        page = f" (page {chunk.page_no})" if chunk.page_no is not None else ""
        parts.append(
            f"[{i}] chunk_id={chunk.chunk_id} doc_id={chunk.doc_id}{page}\n"
            f"{chunk.content.strip()}"
        )
    return "\n\n".join(parts)


class AnswerSynthesisClient:
    """Calls the LLM to synthesize a final answer from query + context."""

    def __init__(self, http_client: httpx.Client | None = None) -> None:
        self._http = http_client
        self._owns_client = http_client is None

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = get_http_client()
        return self._http

    @answer_synthesis_breaker
    def synthesize(self, query: str, context: str) -> str:
        settings = get_settings()
        body = {
            "model": settings.answer_synthesis_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Question: {query}\n\n"
                        f"Context:\n{context}\n\n"
                        "Answer:"
                    ),
                },
            ],
            "temperature": 0.1,
            "max_tokens": 4096,
        }
        try:
            with measure() as t:
                resp = self._client().post(
                    settings.answer_synthesis_api_url,
                    json=body,
                    headers=llm_headers(api_key=settings.answer_synthesis_api_key),
                )
            log_llm_call(
                target_url=settings.answer_synthesis_api_url,
                http_method="POST",
                response_status_code=resp.status_code,
                response_time_ms=t.elapsed_ms,
                request_body=body,
                response_body=_safe_json(resp),
                message=f"Invoked {settings.answer_synthesis_model} for answer synthesis",
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            _log.error(
                "answer_synthesis_call_failed",
                extra={
                    "target_url": settings.answer_synthesis_api_url,
                    "exception": f"{type(exc).__name__}: {exc}",
                },
                exc_info=exc,
            )
            raise AnswerSynthesisError(
                f"Answer synthesis API call failed: {exc}", cause=exc
            ) from exc

        try:
            message = data["choices"][0]["message"]
            answer = message.get("content") or ""
            # Reasoning models may put the answer in reasoning_content
            # when content is empty
            if not answer.strip():
                answer = message.get("reasoning_content") or ""
            _log.info(
                "answer_synthesis_raw_response",
                extra={
                    "content": (message.get("content") or "")[:200],
                    "reasoning_content": (message.get("reasoning_content") or "")[:200],
                    "message_keys": list(message.keys()),
                },
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise AnswerSynthesisError(
                f"Malformed answer synthesis response: {data}", cause=exc
            ) from exc

        if not isinstance(answer, str) or not answer.strip():
            raise AnswerSynthesisError("Empty answer returned from synthesis model")

        return answer.strip()

    def close(self) -> None:
        if self._owns_client and self._http is not None:
            self._http.close()
            self._http = None


def _safe_json(resp: httpx.Response):
    try:
        return resp.json()
    except Exception:  # noqa: BLE001
        return {"text": resp.text}
