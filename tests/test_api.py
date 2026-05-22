"""Integration tests for the FastAPI endpoint."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.exceptions import AnswerSynthesisError, EmbeddingError
from app.main import create_app


def _client(deps):
    app = create_app()
    app.state.pipeline_dependencies = deps
    return TestClient(app)


def test_endpoint_returns_200_with_answer(deps):
    client = _client(deps)
    resp = client.post(
        "/v1/retrieval/query",
        json={"query": "Tell me about onboarding"},
        headers={
            "trace_id": "trace-abc",
            "parent_span_id": "span-xyz",
            "X-Correlation-ID": "550e8400-e29b-41d4-a716-446655440000",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body == {"answer": "Synthesized answer from context."}
    assert resp.headers.get("X-Correlation-ID") == "550e8400-e29b-41d4-a716-446655440000"
    assert resp.headers.get("trace_id") == "trace-abc"


def test_endpoint_generates_correlation_id_when_missing(deps):
    client = _client(deps)
    resp = client.post("/v1/retrieval/query", json={"query": "anything"})
    assert resp.status_code == 200
    assert resp.headers.get("X-Correlation-ID") is not None


def test_endpoint_validates_empty_query(deps):
    client = _client(deps)
    resp = client.post("/v1/retrieval/query", json={"query": ""})
    assert resp.status_code == 422


def test_endpoint_returns_templated_answer_on_llm_failure(deps, fake_synthesizer):
    fake_synthesizer.synthesize.side_effect = AnswerSynthesisError("llm timeout")
    client = _client(deps)
    resp = client.post("/v1/retrieval/query", json={"query": "foo?"})
    assert resp.status_code == 200
    assert "temporarily unable" in resp.json()["answer"].lower()


def test_endpoint_returns_error_payload_when_pipeline_fails(deps, fake_embedder):
    fake_embedder.embed.side_effect = EmbeddingError("embed gateway down")
    client = _client(deps)
    resp = client.post(
        "/v1/retrieval/query",
        json={"query": "irrelevant"},
        headers={"X-Correlation-ID": "abc-correl-id"},
    )
    assert resp.status_code == 502
    body = resp.json()
    assert body["upstream_service"] == "embedding"
    assert body["attempts"] >= 1
    assert "embed gateway down" in body["last_error"]
    assert body["correlation_id"] == "abc-correl-id"


def test_health_endpoint(deps):
    client = _client(deps)
    resp = client.get("/v1/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
