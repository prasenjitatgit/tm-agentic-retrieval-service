"""Tests for the structured JSON logger."""
from __future__ import annotations

import io
import json
import logging

from app.core.correlation import set_correlation_context
from app.core.logging import JsonFormatter, configure_logging


def test_json_formatter_produces_valid_pretty_printed_json():
    formatter = JsonFormatter("retriever-pipeline", pretty=True)
    record = logging.LogRecord(
        name="x", level=logging.INFO, pathname="x", lineno=1,
        msg="hello", args=None, exc_info=None,
    )
    out = formatter.format(record)
    assert "\n" in out  # pretty-printed -> has newlines
    payload = json.loads(out)
    assert payload["message"] == "hello"
    assert payload["service_name"] == "retriever-pipeline"
    assert payload["log_level"] == "INFO"
    assert "timestamp" in payload


def test_json_formatter_carries_correlation_context():
    set_correlation_context(
        correlation_id="cid-1",
        trace_id="tid-1",
        parent_span_id="psid-1",
        endpoint="/v1/retrieval/query",
    )
    formatter = JsonFormatter("svc", pretty=False)
    record = logging.LogRecord(
        name="x", level=logging.WARNING, pathname="x", lineno=1,
        msg="msg", args=None, exc_info=None,
    )
    payload = json.loads(formatter.format(record))
    assert payload["correlation_id"] == "cid-1"
    assert payload["trace_id"] == "tid-1"
    assert payload["parent_span_id"] == "psid-1"
    assert payload["endpoint"] == "/v1/retrieval/query"


def test_json_formatter_merges_extra_payload():
    formatter = JsonFormatter("svc", pretty=False)
    record = logging.LogRecord(
        name="x", level=logging.INFO, pathname="x", lineno=1,
        msg="api_call", args=None, exc_info=None,
    )
    record.target_url = "http://models.internal/embed"
    record.http_method = "POST"
    record.response_status_code = 200
    record.response_time_ms = 112.5

    payload = json.loads(formatter.format(record))
    assert payload["target_url"] == "http://models.internal/embed"
    assert payload["response_status_code"] == 200
    assert payload["response_time_ms"] == 112.5


def test_configure_logging_emits_json(capsys):
    configure_logging()
    logging.getLogger().setLevel(logging.DEBUG)
    logging.getLogger("test").warning("structured", extra={"k": "v"})
    out = capsys.readouterr().out
    assert out
    assert "{" in out and "}" in out
    assert "structured" in out
    assert '"k": "v"' in out


def test_long_string_payload_truncated():
    formatter = JsonFormatter("svc", pretty=False)
    record = logging.LogRecord(
        name="x", level=logging.INFO, pathname="x", lineno=1,
        msg="big", args=None, exc_info=None,
    )
    record.request_body = "x" * 2000
    payload = json.loads(formatter.format(record))
    assert "truncated" in payload["request_body"]
