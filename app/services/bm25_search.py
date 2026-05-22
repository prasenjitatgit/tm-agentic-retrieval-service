"""BM25 sparse keyword search.

The corpus is sourced from ``document_chunks`` and the BM25 index is built
in-memory using ``rank_bm25``. For very large corpora this would be backed
by Postgres' ``ts_rank`` or a dedicated search engine — the contract is
identical so swapping implementations is straightforward.
"""
from __future__ import annotations

import logging
import re
from typing import List

from rank_bm25 import BM25Okapi
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.exceptions import KeywordSearchError
from app.pipeline.types import ScoredChunk

_log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text_value: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text_value)]


class BM25SearchService:
    """In-memory BM25 keyword search over the document_chunks table."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def _load_corpus(self) -> list[dict]:
        sql = text(
            """
            SELECT
                chunk_id::text AS chunk_id,
                doc_id         AS doc_id,
                content        AS content,
                page_no        AS page_no
            FROM document_chunks
            """
        )
        _log.info(
            "bm25_search.load_corpus",
            extra={
                "method_signature": "BM25SearchService._load_corpus() -> list[dict]"
            },
        )
        try:
            rows = self._session.execute(sql).mappings().all()
        except SQLAlchemyError as exc:
            raise KeywordSearchError(
                f"Failed to load BM25 corpus: {exc}", cause=exc
            ) from exc
        return [dict(r) for r in rows]

    def search(self, query: str, top_k: int) -> List[ScoredChunk]:
        if not query or not query.strip():
            raise KeywordSearchError("Empty query passed to BM25 search")

        try:
            corpus = self._load_corpus()
            if not corpus:
                return []

            tokenized_corpus = [_tokenize(row["content"]) for row in corpus]
            tokenized_query = _tokenize(query)
            if not tokenized_query:
                return []

            bm25 = BM25Okapi(tokenized_corpus)
            scores = bm25.get_scores(tokenized_query)

            ranked = sorted(
                zip(corpus, scores), key=lambda pair: pair[1], reverse=True
            )[:top_k]

            return [
                ScoredChunk(
                    chunk_id=str(row["chunk_id"]),
                    doc_id=str(row["doc_id"]),
                    content=row["content"],
                    page_no=row["page_no"],
                    score=float(score),
                    source="bm25",
                )
                for row, score in ranked
                if score > 0
            ]
        except KeywordSearchError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise KeywordSearchError(f"BM25 search failed: {exc}", cause=exc) from exc
