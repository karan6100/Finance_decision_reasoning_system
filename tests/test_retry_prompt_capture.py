"""
Prompt-capture unit tests for the validator-feedback retry loop.

QUESTION THIS ANSWERS
    "When the validator rejects an answer, does its reason (and the rejected
    answer) actually reach the reasoning LLM's retry prompt, and ONLY when it
    should?"

WHAT IT DOES
    Replaces the reasoning LLM with a FakeLLM (see tests/conftest.py) that
    records the exact prompt string it is given, then asserts on that string.
    No real LLM is called: no API key, no cost, same result every run, safe for CI.

WHAT IT DOES *NOT* ANSWER
    Whether the real model FOLLOWS the feedback, or fixes the issue well.
    - Does the model follow feedback?  -> test_scripts/feedback_injection_test.py (canary test)
    - Does it fix real issues well?    -> realistic injection + LLM judge / eval retry metrics

WHY IT EXISTS
    Guards the "plumbing" of the retry loop, i.e. bugs like:
    - ReasonAgent.run() not receiving `state`              -> feedback silently missing
    - the parser's flag key mismatching the reader's key   -> e.g. "parser_error" vs "parse_error"
      (a real bug found during review), which let validator glitches leak into the prompt
    - feedback showing up on first attempts or after a pass

HOW TO RUN (from the repo root)
    pytest tests/test_retry_prompt_capture.py -v
"""

from types import SimpleNamespace

import pytest

from core.reasoning_agent import ReasonAgent
from schema.types import ReasoningInput

# Imported after conftest patched LLMFactory, so the module-level ValidationAgent()
# and ReasonAgent() are built with fakes.
import nodes.reason_node as reason_node
import nodes.validation_node as validation_node
from nodes.validation_node import _safe_parse_validation_result

RETRY_HEADER = "RETRY: PREVIOUS ATTEMPT WAS REJECTED"
REASON = "Implies returns are guaranteed; add risk caveats."   # stand-in validator reason
PREV_ANSWER = "PREVIOUS-ANSWER-SENTINEL: debt funds always beat FDs."
INP = ReasoningInput(query="Compare debt funds vs fixed deposits.", intent="analysis", risk="medium")


def run_agent(fake_llm, state: dict) -> str:
    """Run ReasonAgent with the recording LLM and return the prompt it built."""
    agent = ReasonAgent()
    agent.llm = fake_llm
    agent.run(inp=INP, state=state)
    return fake_llm.last_prompt


def assert_no_feedback(prompt: str, reason: str = REASON) -> None:
    assert RETRY_HEADER not in prompt
    assert "<validator_feedback>" not in prompt
    assert reason not in prompt


# ---------------------------------------------------------------------------
# 1. Feedback IS injected after a genuine rejection
# ---------------------------------------------------------------------------

def test_rejection_injects_reason_and_previous_answer(fake_llm):
    """After a real `fail`, the retry prompt carries the validator's reason AND the
    rejected answer, each inside its delimiter tags."""
    state = {
        "valid_status": "fail",
        "valid_reviews": {"decision": "fail", "reason": REASON},
        "reasoning_response": PREV_ANSWER,
    }
    prompt = run_agent(fake_llm, state)

    assert RETRY_HEADER in prompt
    assert REASON in prompt
    assert PREV_ANSWER in prompt
    assert prompt.index("<validator_feedback>") < prompt.index(REASON) < prompt.index("</validator_feedback>")
    assert prompt.index("<previous_answer>") < prompt.index(PREV_ANSWER) < prompt.index("</previous_answer>")


def test_feedback_is_placed_after_user_input(fake_llm):
    """Feedback sits at the END of the prompt (after the query/intent/risk block),
    where models weight instructions most."""
    state = {
        "valid_status": "fail",
        "valid_reviews": {"decision": "fail", "reason": REASON},
        "reasoning_response": PREV_ANSWER,
    }
    prompt = run_agent(fake_llm, state)

    assert prompt.index(INP.query) < prompt.index(RETRY_HEADER)
    assert prompt.index(f"risk level: {INP.risk}") < prompt.index(RETRY_HEADER)


# ---------------------------------------------------------------------------
# 2. Feedback is NOT injected when it shouldn't be
# ---------------------------------------------------------------------------

def test_first_attempt_has_no_feedback(fake_llm):
    """First attempt: nothing has been validated yet, so the prompt is the plain one."""
    prompt = run_agent(fake_llm, state={})
    assert_no_feedback(prompt)
    assert INP.query in prompt


def test_pass_status_has_no_feedback(fake_llm):
    """A `pass` verdict must never be turned into 'your answer was rejected'."""
    state = {
        "valid_status": "pass",
        "valid_reviews": {"decision": "pass", "reason": REASON},
        "reasoning_response": PREV_ANSWER,
    }
    assert_no_feedback(run_agent(fake_llm, state))


@pytest.mark.parametrize("valid_reviews", [None, {}, {"decision": "fail"}, {"decision": "fail", "reason": ""}])
def test_fail_without_usable_reason_has_no_feedback_and_no_crash(fake_llm, valid_reviews):
    """`valid_reviews` missing, None, or without a reason: no crash, no empty feedback block.
    (Guards the `state.get("valid_reviews") or {}` handling.)"""
    state = {"valid_status": "fail", "valid_reviews": valid_reviews, "reasoning_response": PREV_ANSWER}
    prompt = run_agent(fake_llm, state)
    assert RETRY_HEADER not in prompt


@pytest.mark.parametrize(
    "raw_validator_output",
    [
        "",                                  # empty output
        "this is not json at all",           # non-JSON output
        '{"decision": "maybe", "reason": "x"}',  # invalid decision value
    ],
    ids=["empty", "not_json", "invalid_decision"],
)
def test_validator_parse_errors_are_not_fed_back(fake_llm, raw_validator_output):
    """CONTRACT TEST: uses the REAL parser output, so it fails if the flag written by
    `_safe_parse_validation_result` and the flag read by `ReasonAgent` ever drift apart
    (the 'parser_error' vs 'parse_error' bug). Validator glitches must never be
    presented to the generator as if its answer were wrong."""
    parsed = _safe_parse_validation_result(raw_validator_output)
    assert parsed["decision"] == "fail"
    assert parsed.get("parse_error") is True

    state = {"valid_status": parsed["decision"], "valid_reviews": parsed, "reasoning_response": PREV_ANSWER}
    assert_no_feedback(run_agent(fake_llm, state), reason=parsed["reason"])


# ---------------------------------------------------------------------------
# 3. End-to-end through the validation loop
# ---------------------------------------------------------------------------

def test_validation_loop_passes_feedback_into_regeneration_prompt(fake_llm, monkeypatch):
    """Full wiring: validation_node rejects answer 1 -> calls reason_llm_node ->
    ReasonAgent builds the retry prompt. Checks the reason travels through STATE
    (validation_node -> reason_node -> ReasonAgent) and that answer 1 wasn't wiped
    before the retry prompt was built."""
    verdicts = iter([
        {"decision": "fail", "reason": REASON},
        {"decision": "pass", "reason": "ok"},
    ])
    monkeypatch.setattr(validation_node.validation_agent, "run", lambda inp: next(verdicts))
    monkeypatch.setattr(reason_node.agent, "llm", fake_llm)

    state = {
        "query": INP.query,
        "profile": SimpleNamespace(intent=INP.intent, risk=INP.risk, personalized=False),
        "reasoning_response": PREV_ANSWER,   # answer 1, as if reason_llm_node already ran
        "attempt_counter": 1,
        "max_attempts": 5,
    }
    final_state = validation_node.validation_node(state)

    assert len(fake_llm.prompts) == 1, "exactly one regeneration expected"
    retry_prompt = fake_llm.last_prompt
    assert REASON in retry_prompt
    assert PREV_ANSWER in retry_prompt
    assert final_state["valid_status"] == "pass"
    assert final_state["attempt_counter"] == 2
