"""Semantic cache repository backed by the ``query_response_cache`` table.

Lookups use cosine similarity against the stored 1536-dim embedding. The
service embedding model emits 1024-dim vectors per spec; we resize to fit
the cache table (pad / truncate) so the SDD's distinct dimensions are
preserved without breaking the persisted schema.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any, Optional, Sequence

from sqlalchemy import bindparam, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import CacheError

_log = logging.getLogger(__name__)

CACHE_EMBEDDING_DIM = 1536


def _resize_to_cache_dim(vector: Sequence[float]) -> list[float]:
    """Pad or truncate to the cache table's fixed dimensionality."""
    vec = list(vector)
    if len(vec) == CACHE_EMBEDDING_DIM:
        return vec
    if len(vec) > CACHE_EMBEDDING_DIM:
        return vec[:CACHE_EMBEDDING_DIM]
    return vec + [0.0] * (CACHE_EMBEDDING_DIM - len(vec))


class SemanticCacheRepository:
    """CRUD over ``query_response_cache``."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def lookup(
        self,
        query_embedding: Sequence[float],
        threshold: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Return the best active cache hit if its similarity >= threshold.

        Uses pgvector cosine distance: similarity = 1 - distance.
        """
        if threshold is None:
            threshold = get_settings().cache_sim_threshold

        embedding = _resize_to_cache_dim(query_embedding)
        sql = text(
            """
            SELECT
                id::text            AS id,
                raw_query           AS raw_query,
                cached_response     AS cached_response,
                1 - (query_embedding <=> CAST(:q AS vector)) AS similarity
            FROM query_response_cache
            WHERE is_active = TRUE
            ORDER BY query_embedding <=> CAST(:q AS vector) ASC
            LIMIT 1
            """
        ).bindparams(bindparam("q", value=embedding))

        _log.info(
            "cache.lookup",
            extra={
                "method_signature": "SemanticCacheRepository.lookup(query_embedding: Sequence[float], threshold: Optional[float]) -> Optional[dict]",
                "threshold": threshold,
            },
        )

        try:
            row = self._session.execute(sql).mappings().first()
        except SQLAlchemyError as exc:
            raise CacheError(f"Cache lookup failed: {exc}", cause=exc) from exc

        if row is None:
            return None

        similarity = float(row["similarity"]) if row["similarity"] is not None else 0.0
        if similarity < threshold:
            return None

        cached = row["cached_response"]
        return {
            "id": row["id"],
            "raw_query": row["raw_query"],
            "cached_response": cached,
            "similarity": similarity,
        }

    def insert(
        self,
        *,
        raw_query: str,
        query_embedding: Sequence[float],
        cached_response: dict[str, Any],
        doc_id: uuid.UUID | str,
        created_by: str = "retrieval-service",
    ) -> str:
        """Persist a new (query, response) mapping. Returns the new id."""
        embedding = _resize_to_cache_dim(query_embedding)
        new_id = uuid.uuid4()
        if isinstance(doc_id, str):
            try:
                doc_id_value: uuid.UUID = uuid.UUID(doc_id)
            except ValueError:
                doc_id_value = uuid.uuid5(uuid.NAMESPACE_DNS, doc_id)
        else:
            doc_id_value = doc_id

        sql = text(
            """
            INSERT INTO query_response_cache (
                id, raw_query, query_embedding, cached_response,
                doc_id, is_active, created_by, updated_by
            ) VALUES (
                :id, :raw_query, CAST(:q AS vector), CAST(:cached AS jsonb),
                :doc_id, TRUE, :created_by, :updated_by
            )
            """
        ).bindparams(
            bindparam("id", value=new_id),
            bindparam("raw_query", value=raw_query),
            bindparam("q", value=embedding),
            bindparam("cached", value=__import__("json").dumps(cached_response)),
            bindparam("doc_id", value=doc_id_value),
            bindparam("created_by", value=created_by),
            bindparam("updated_by", value=created_by),
        )

        _log.info(
            "cache.insert",
            extra={
                "method_signature": "SemanticCacheRepository.insert(raw_query: str, query_embedding: Sequence[float], cached_response: dict, doc_id: UUID|str, created_by: str) -> str"
            },
        )

        try:
            self._session.execute(sql)
            self._session.commit()
        except SQLAlchemyError as exc:
            self._session.rollback()
            raise CacheError(f"Cache insert failed: {exc}", cause=exc) from exc

        return str(new_id)
