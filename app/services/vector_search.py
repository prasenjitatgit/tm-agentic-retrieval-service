"""Dense vector search backed by PostgreSQL + pgvector.

Uses pgvector's ``<=>`` operator (cosine distance) on the ``embeddings``
table joined with ``document_chunks``.
"""
from __future__ import annotations

import logging
from typing import List, Sequence

from sqlalchemy import bindparam, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.exceptions import VectorSearchError
from app.pipeline.types import ScoredChunk

_log = logging.getLogger(__name__)


class VectorSearchService:
    """Find the top-K nearest document chunks by cosine similarity."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def search(self, query_embedding: Sequence[float], top_k: int) -> List[ScoredChunk]:
        if not query_embedding:
            raise VectorSearchError("Empty query embedding")

        sql = text(
            """
            SELECT
                dc.chunk_id::text  AS chunk_id,
                dc.doc_id          AS doc_id,
                dc.content         AS content,
                dc.page_no         AS page_no,
                1 - (e.vector <=> CAST(:q AS vector)) AS score
            FROM embeddings e
            JOIN document_chunks dc ON dc.chunk_id = e.chunk_id
            ORDER BY e.vector <=> CAST(:q AS vector) ASC
            LIMIT :limit
            """
        ).bindparams(
            bindparam("q", value=list(query_embedding)),
            bindparam("limit", value=int(top_k)),
        )

        _log.info(
            "vector_search.execute",
            extra={
                "method_signature": "VectorSearchService.search(query_embedding: Sequence[float], top_k: int) -> List[ScoredChunk]",
                "top_k": top_k,
            },
        )

        try:
            rows = self._session.execute(sql).mappings().all()
        except SQLAlchemyError as exc:
            raise VectorSearchError(
                f"Vector search query failed: {exc}", cause=exc
            ) from exc

        return [
            ScoredChunk(
                chunk_id=str(row["chunk_id"]),
                doc_id=str(row["doc_id"]),
                content=row["content"],
                page_no=row["page_no"],
                score=float(row["score"]),
                source="vector",
            )
            for row in rows
        ]
