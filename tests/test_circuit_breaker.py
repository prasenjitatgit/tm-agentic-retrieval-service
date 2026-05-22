"""Verify pybreaker is wired around the model clients."""
from __future__ import annotations

import httpx
import pybreaker
import pytest
import respx

from app.core import circuit_breakers
from app.services.embedder import EmbeddingClient


@pytest.fixture(autouse=True)
def _reset_breakers():
    for cb in (
        circuit_breakers.embedding_breaker,
        circuit_breakers.reranker_breaker,
        circuit_breakers.answer_synthesis_breaker,
    ):
        cb.close()
    yield
    for cb in (
        circuit_breakers.embedding_breaker,
        circuit_breakers.reranker_breaker,
        circuit_breakers.answer_synthesis_breaker,
    ):
        cb.close()


@respx.mock
def test_breaker_opens_after_repeated_failures(monkeypatch):
    from app.core.config import get_settings

    circuit_breakers.embedding_breaker.fail_max = 3

    respx.post(get_settings().embedding_api_url).mock(
        return_value=httpx.Response(500, json={"err": "x"})
    )
    client = EmbeddingClient(http_client=httpx.Client())

    # Trip the breaker.
    for _ in range(3):
        with pytest.raises(Exception):
            client.embed("q")

    # 4th call: breaker is OPEN so we should get CircuitBreakerError, NOT a
    # fresh HTTP failure.
    with pytest.raises(pybreaker.CircuitBreakerError):
        client.embed("q")

    client.close()
