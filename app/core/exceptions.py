"""Domain-level exceptions used across the retrieval pipeline.

These exception classes are the contract between the LangGraph nodes and the
centralized ``retry_handler`` / ``error_handler``. They preserve the original
error message and underlying cause so logs can show the real upstream
failure (per spec: "DO NOT mask with error 503 ...").
"""
from __future__ import annotations

from typing import Optional


class PipelineError(Exception):
    """Base class for all retrieval-pipeline errors.

    Attributes
    ----------
    upstream_service: short identifier for the failing stage, e.g.
        ``"embedding"``, ``"vector_search"``, ``"bm25_search"``,
        ``"reranker"``, ``"answer_synthesis"``, ``"semantic_cache"``.
    retryable: hint to the retry handler.
    error_code: machine-readable error code surfaced via the API.
    """

    error_code: str = "PIPELINE_ERROR"

    def __init__(
        self,
        message: str,
        *,
        upstream_service: str = "pipeline",
        retryable: bool = True,
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.upstream_service = upstream_service
        self.retryable = retryable
        self.cause = cause

    @property
    def last_error(self) -> str:
        """Human-readable form of the underlying cause, or this error."""
        if self.cause is not None:
            return f"{type(self.cause).__name__}: {self.cause}"
        return f"{type(self).__name__}: {self}"


class EmbeddingError(PipelineError):
    error_code = "EMBEDDING_FAILURE"

    def __init__(self, message: str, *, cause: Optional[BaseException] = None) -> None:
        super().__init__(
            message, upstream_service="embedding", retryable=True, cause=cause
        )


class VectorSearchError(PipelineError):
    error_code = "VECTOR_SEARCH_FAILURE"

    def __init__(self, message: str, *, cause: Optional[BaseException] = None) -> None:
        super().__init__(
            message, upstream_service="vector_search", retryable=True, cause=cause
        )


class KeywordSearchError(PipelineError):
    error_code = "KEYWORD_SEARCH_FAILURE"

    def __init__(self, message: str, *, cause: Optional[BaseException] = None) -> None:
        super().__init__(
            message, upstream_service="bm25_search", retryable=True, cause=cause
        )


class RerankerError(PipelineError):
    error_code = "RERANKER_FAILURE"

    def __init__(self, message: str, *, cause: Optional[BaseException] = None) -> None:
        super().__init__(
            message, upstream_service="reranker", retryable=True, cause=cause
        )


class AnswerSynthesisError(PipelineError):
    error_code = "ANSWER_SYNTHESIS_FAILURE"

    def __init__(self, message: str, *, cause: Optional[BaseException] = None) -> None:
        super().__init__(
            message, upstream_service="answer_synthesis", retryable=True, cause=cause
        )


class CacheError(PipelineError):
    error_code = "CACHE_FAILURE"

    def __init__(self, message: str, *, cause: Optional[BaseException] = None) -> None:
        super().__init__(
            message, upstream_service="semantic_cache", retryable=False, cause=cause
        )


class BothSearchesFailedError(PipelineError):
    """Special terminal state: both vector and BM25 searches failed."""

    error_code = "BOTH_SEARCHES_FAILED"

    def __init__(self, message: str, *, cause: Optional[BaseException] = None) -> None:
        super().__init__(
            message, upstream_service="hybrid_search", retryable=False, cause=cause
        )
