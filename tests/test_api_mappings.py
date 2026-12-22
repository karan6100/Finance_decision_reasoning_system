"""Unit tests for api.mappings.build_response.

One test per row of the /analyze mapping table: a hand-built OverallState
goes in, and we check the public AnalyzeResponse (or the exception) that
comes out. No server, no LLM, so these run offline in milliseconds.
"""

import pytest

from api.exceptions import UnexpectedPipelineError, ValidatorUnavailable
from api.mappings import build_response


def test_unsafe_route_is_refused():
    """Unsafe queries are refused, and the safe resources reply passes through."""
    # unsafe never reaches the validator, so there's no validation_meta
    state = {"route": "unsafe", "final_response": "Here are some resources..."}

    resp = build_response(state, "req-1")

    assert resp.status == "refused"
    assert resp.route == "unsafe"
    assert resp.request_id == "req-1"
    assert resp.final_response == "Here are some resources..."


def test_validator_unavailable_raises():
    """A broken validator raises, so the exception handler can return a 503."""
    state = {
        "route": "allow_reasoning",
        # FIX: removed the duplicate "final_response" key. In a dict literal
        # the second key silently overwrites the first.
        "final_response": "We couldn't verify this answer right now.",
        "validation_meta": {"status": "validator_unavailable"},
    }

    with pytest.raises(ValidatorUnavailable):
        build_response(state, "req-2")


def test_basic_max_attempt_reached_hides_validator_reason():
    """After 5 rejected answers: status 'failed', and the validator's reason never leaks."""
    state = {
        "route": "allow_basic",
        "validation_meta": {"status": "max_attempts_reached"},
        # Leaky text, exactly as validation_node.py writes it today
        "final_response": (
            "Could not provide the output for your query. "
            "Reason: answer promised guaranteed returns"
        ),
    }

    resp = build_response(state, "req-3")

    assert resp.status == "failed"
    assert resp.route == "allow_basic"
    assert resp.request_id == "req-3"
    assert "Reason:" not in resp.final_response          # leak guard
    assert "guaranteed returns" not in resp.final_response  # FIX: also check the leaked content itself


def test_unexpected_combination_raises():
    """A state that matches no table row raises, which becomes a 500."""
    state = {"route": "allow_reasoning"}  # no validation_meta at all

    with pytest.raises(UnexpectedPipelineError):
        build_response(state, request_id="req-4")


def test_require_clarification():
    """Vague queries get needs_clarification, and the question passes through."""
    state = {
        "route": "require_clarification",
        # FIX: added final_response. AnalyzeResponse needs a str, and None
        # would fail with a Pydantic ValidationError for the wrong reason.
        "final_response": "Could you share your time horizon and risk appetite?",
    }

    resp = build_response(state, "req-5")

    assert resp.status == "needs_clarification"
    assert resp.route == "require_clarification"  # FIX: added route check, like the other tests
    assert resp.request_id == "req-5"
    assert resp.final_response == "Could you share your time horizon and risk appetite?"


def test_allow_reasoning_passed_is_ok():
    """Happy path: a validated answer returns 'ok' with the answer unchanged."""
    answer = "Index funds spread risk across many stocks; costs are low..."
    state = {
        "route": "allow_reasoning",
        # FIX: the key was "validation_status". The pipeline writes "validation_meta".
        "validation_meta": {"status": "passed"},
        # FIX: added final_response (same reason as the clarification test)
        "final_response": answer,
    }

    resp = build_response(state, "req-6")

    assert resp.status == "ok"
    assert resp.route == "allow_reasoning"
    assert resp.request_id == "req-6"
    assert resp.final_response == answer  # FIX: proves good answers aren't altered