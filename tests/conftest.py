"""Pytest configuration and shared fixtures.

The tests are completely DB-free: ``session_factory`` is a context manager
returning a Mock session, and the search / cache repositories are stubbed
out at the dependency level. Model clients are fully mocked.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator
from unittest.mock import MagicMock

import pytest

# Set test-friendly env BEFORE importing app modules so settings are seeded.
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("LOG_LEVEL", "WARNING")
os.environ.setdefault("MAX_RETRIES", "3")
os.environ.setdefault("RETRY_BASE_DELAY_SECONDS", "0.001")  # keep tests fast
os.environ.setdefault("LANGFUSE_ENABLED", "false")

from app.core.config import get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.pipeline.dependencies import PipelineDependencies  # noqa: E402
from app.pipeline.types import ScoredChunk  # noqa: E402


@pytest.fixture(autouse=True)
def _refresh_settings_cache():
    get_settings.cache_clear()
    configure_logging()
    # Reset the lazy reranker model singleton so tests don't leak.
    from app.services import reranker as _reranker_module
    _reranker_module._model_singleton = None
    _reranker_module._loaded_model_name = None
    yield
    get_settings.cache_clear()


@pytest.fixture
def fake_session_factory():
    """Yields a context-managed Mock SQLAlchemy session."""
    @contextmanager
    def factory() -> Iterator[Any]:
        yield MagicMock(name="Session")

    return factory


@pytest.fixture
def fake_embedder():
    embedder = MagicMock()
    embedder.embed.return_value = [0.1] * 1024
    return embedder


@pytest.fixture
def fake_reranker():
    reranker = MagicMock()

    def _passthrough(query, chunks, top_n):
        return [
            ScoredChunk(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                content=c.content,
                page_no=c.page_no,
                score=1.0 / (i + 1),
                source="rerank",
            )
            for i, c in enumerate(chunks[:top_n])
        ]

    reranker.rerank.side_effect = _passthrough
    return reranker


@pytest.fixture
def fake_synthesizer():
    synth = MagicMock()
    synth.synthesize.return_value = "Synthesized answer from context."
    return synth


@pytest.fixture
def fake_cache_repo():
    repo = MagicMock()
    repo.lookup.return_value = None  # default: cache miss
    repo.insert.return_value = "00000000-0000-0000-0000-000000000001"
    return repo


@pytest.fixture
def fake_vector_search():
    svc = MagicMock()
    svc.search.return_value = [
        ScoredChunk(
            chunk_id=f"v-{i}",
            doc_id=f"doc-{i}",
            content=f"vector content {i}",
            page_no=i,
            score=1.0 - 0.01 * i,
            source="vector",
        )
        for i in range(20)
    ]
    return svc


@pytest.fixture
def fake_bm25_search():
    svc = MagicMock()
    svc.search.return_value = [
        ScoredChunk(
            chunk_id=f"b-{i}",
            doc_id=f"doc-{i}",
            content=f"bm25 content {i}",
            page_no=i,
            score=10.0 - 0.5 * i,
            source="bm25",
        )
        for i in range(20)
    ]
    return svc


@pytest.fixture
def deps(
    fake_session_factory,
    fake_embedder,
    fake_reranker,
    fake_synthesizer,
    fake_cache_repo,
    fake_vector_search,
    fake_bm25_search,
):
    """Fully-faked PipelineDependencies wired for fast, deterministic tests."""
    pd = PipelineDependencies(
        embedder=fake_embedder,
        reranker=fake_reranker,
        synthesizer=fake_synthesizer,
        session_factory=fake_session_factory,
    )

    # Override the lazy session-bound factories on the dataclass with simple
    # closures returning our pre-built mocks.
    pd.cache_repository = lambda session: fake_cache_repo  # type: ignore[assignment]
    pd.vector_search = lambda session: fake_vector_search  # type: ignore[assignment]
    pd.bm25_search = lambda session: fake_bm25_search  # type: ignore[assignment]

    return pd
