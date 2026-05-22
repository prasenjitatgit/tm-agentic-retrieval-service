"""Dependency container that pipeline nodes use to reach services / DB.

Nodes don't construct their collaborators directly; they receive a fully
assembled :class:`PipelineDependencies` through a closure, which makes them
trivially testable by injecting fakes.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Callable

from sqlalchemy.orm import Session

from app.services.answer_synthesis import AnswerSynthesisClient
from app.services.bm25_search import BM25SearchService
from app.services.cache import SemanticCacheRepository
from app.services.embedder import EmbeddingClient
from app.services.reranker import RerankerClient
from app.services.vector_search import VectorSearchService

SessionContextFactory = Callable[[], AbstractContextManager[Session]]


@dataclass
class PipelineDependencies:
    """Bundle of collaborators a LangGraph pipeline run uses."""

    embedder: EmbeddingClient
    reranker: RerankerClient
    synthesizer: AnswerSynthesisClient
    session_factory: SessionContextFactory

    def cache_repository(self, session: Session) -> SemanticCacheRepository:
        return SemanticCacheRepository(session)

    def vector_search(self, session: Session) -> VectorSearchService:
        return VectorSearchService(session)

    def bm25_search(self, session: Session) -> BM25SearchService:
        return BM25SearchService(session)
