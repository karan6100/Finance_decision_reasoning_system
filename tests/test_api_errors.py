"""Tests for the /analyze error handlers.

The real pipeline is replaced with a fake (monkeypatch), so no LLM is called
and no Groq tokens are used. Each test forces one failure and checks the
HTTP status, the ErrorResponse body, and the x-request-id header.
"""

import httpx
import groq
import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client():
    # raise_server_exceptions=False: without it, TestClient re-raises
    # unhandled errors in the test instead of returning the 500 response.
    return TestClient(app, raise_server_exceptions=False)


def assert_error_shape(response, expected_code):
    """Checks shared by every error response."""
    assert response.status_code == expected_code
    body = response.json()
    assert body["status"] == "failed"
    assert "x-request-id" in response.headers
    assert body["request_id"] == response.headers["x-request-id"]
    return body


def test_validator_unavailable_returns_503(client, monkeypatch):
    # fake pipeline: returns a state that build_response maps to ValidatorUnavailable
    def fake_pipeline(query, request_id):
        return {
            "route": "allow_reasoning",
            "validation_meta": {"status": "validator_unavailable"},
            "final_response": "We couldn't verify this answer right now.",
        }

    # patch the name where main.py USES it, not where it's defined
    monkeypatch.setattr("api.main.run_finance_pipeline", fake_pipeline)

    response = client.post("/analyze", json={"query": "Should I buy index funds?"})

    assert_error_shape(response, 503)


def test_groq_rate_limit_returns_503_with_retry_after(client, monkeypatch):
    req = httpx.Request("POST", "https://api.groq.com")
    resp = httpx.Response(429, headers={"retry-after": "7"}, request=req)

    def fake_pipeline(query, request_id):
        raise groq.RateLimitError("rate limited", response=resp, body=None)

    monkeypatch.setattr("api.main.run_finance_pipeline", fake_pipeline)

    response = client.post("/analyze", json={"query": "Should I buy index funds?"})

    assert_error_shape(response, 503)
    assert response.headers["retry-after"] == "7"

def test_invalid_retry_after_is_dropped(client, monkeypatch):
    """A non-numeric Retry-After from the provider is not passed on (untrusted input)."""
    req = httpx.Request("POST", "https://api.groq.com")
    resp = httpx.Response(429, headers={"retry-after": "abc"}, request=req)

    def fake_pipeline(query, request_id):
        raise groq.RateLimitError("rate limited", response=resp, body=None)

    monkeypatch.setattr("api.main.run_finance_pipeline", fake_pipeline)

    response = client.post("/analyze", json={"query": "Should I buy index funds?"})

    assert_error_shape(response, 503)
    assert "retry-after" not in response.headers


def test_groq_timeout_returns_503_without_retry_after(client, monkeypatch):
    """A timeout has no provider response, so there is no Retry-After to copy."""

    def fake_pipeline(query, request_id):
        raise groq.APITimeoutError(request=httpx.Request("POST", "https://api.groq.com"))

    monkeypatch.setattr("api.main.run_finance_pipeline", fake_pipeline)

    response = client.post("/analyze", json={"query": "Should I buy index funds?"})

    assert_error_shape(response, 503)
    assert "retry-after" not in response.headers


def test_unmappable_state_returns_500(client, monkeypatch):
    """A state build_response can't map raises UnexpectedPipelineError, which becomes a 500."""

    def fake_pipeline(query, request_id):
        # no validation_meta: matches no row of the mapping table
        return {"route": "allow_reasoning", "final_response": "some text"}

    monkeypatch.setattr("api.main.run_finance_pipeline", fake_pipeline)

    response = client.post("/analyze", json={"query": "Should I buy index funds?"})

    assert_error_shape(response, 500)


def test_unhandled_exception_returns_500_without_leaking(client, monkeypatch):
    """The catch-all handler returns a generic 500 and never exposes the exception text."""

    def fake_pipeline(query, request_id):
        raise ValueError("We couldn't verify an answer right now. Please try again shortly.")

    monkeypatch.setattr("api.main.run_finance_pipeline", fake_pipeline)

    response = client.post("/analyze", json={"query": "Should I buy index funds?"})

    assert_error_shape(response, 500)
    assert "We couldn't verify an answer right now. Please try again shortly." not in response.text
