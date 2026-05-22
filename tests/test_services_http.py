"""Tests for HTTP-bound service clients using respx to mock httpx."""
from __future__ import annotations

import httpx
import pytest
import respx

from app.core.config import get_settings
from app.core.exceptions import AnswerSynthesisError, EmbeddingError
from app.services.answer_synthesis import AnswerSynthesisClient
from app.services.embedder import EmbeddingClient


def _embedding_url() -> str:
    return get_settings().embedding_api_url


def _synthesis_url() -> str:
    return get_settings().answer_synthesis_api_url


@respx.mock
def test_embedder_returns_vector_on_success():
    respx.post(_embedding_url()).mock(
        return_value=httpx.Response(200, json={"data": [{"embedding": [0.1] * 1024}]})
    )
    client = EmbeddingClient(http_client=httpx.Client())
    vec = client.embed("hello")
    assert len(vec) == 1024
    assert vec[0] == 0.1
    client.close()


@respx.mock
def test_embedder_attaches_bearer_token_when_key_set(monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-secret-key")
    get_settings.cache_clear()

    route = respx.post(_embedding_url()).mock(
        return_value=httpx.Response(200, json={"data": [{"embedding": [0.0] * 4}]})
    )
    client = EmbeddingClient(http_client=httpx.Client())
    client.embed("hi")

    auth = route.calls.last.request.headers.get("Authorization")
    assert auth == "Bearer test-secret-key"
    assistant_id = route.calls.last.request.headers.get("assistant-id")
    assert assistant_id == "retrieval-service-assistant"
    client.close()


@respx.mock
def test_embedder_raises_embedding_error_on_5xx():
    respx.post(_embedding_url()).mock(
        return_value=httpx.Response(500, json={"error": "boom"})
    )
    client = EmbeddingClient(http_client=httpx.Client())
    with pytest.raises(EmbeddingError):
        client.embed("hello")
    client.close()


@respx.mock
def test_embedder_raises_on_malformed_response():
    respx.post(_embedding_url()).mock(
        return_value=httpx.Response(200, json={"unexpected": "shape"})
    )
    client = EmbeddingClient(http_client=httpx.Client())
    with pytest.raises(EmbeddingError):
        client.embed("hello")
    client.close()


@respx.mock
def test_answer_synthesis_returns_content():
    respx.post(_synthesis_url()).mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"content": "the answer"}}]},
        )
    )
    client = AnswerSynthesisClient(http_client=httpx.Client())
    answer = client.synthesize("q", "ctx")
    assert answer == "the answer"
    client.close()


@respx.mock
def test_answer_synthesis_attaches_bearer_token_when_key_set(monkeypatch):
    monkeypatch.setenv("ANSWER_SYNTHESIS_API_KEY", "synth-secret")
    get_settings.cache_clear()

    route = respx.post(_synthesis_url()).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}]}
        )
    )
    client = AnswerSynthesisClient(http_client=httpx.Client())
    client.synthesize("q", "ctx")
    auth = route.calls.last.request.headers.get("Authorization")
    assert auth == "Bearer synth-secret"
    client.close()


@respx.mock
def test_answer_synthesis_raises_on_empty_content():
    respx.post(_synthesis_url()).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": ""}}]}
        )
    )
    client = AnswerSynthesisClient(http_client=httpx.Client())
    with pytest.raises(AnswerSynthesisError):
        client.synthesize("q", "ctx")
    client.close()
