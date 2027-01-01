"""
Loop-control unit tests for the validation retry loop (`nodes/validation_node.py`).

QUESTION THIS ANSWERS
    "Does the retry loop make the right CONTROL-FLOW decisions: when to stop, when
    to re-validate the same answer, when to regenerate, and how many LLM calls it
    spends doing so?"

WHAT IT DOES
    Runs the REAL `validation_node` loop with:
    - a scripted fake validator that returns raw strings (valid JSON, invalid JSON,
      empty output), so the REAL parser `_safe_parse_validation_result` runs too;
    - the REAL `reason_llm_node` / `basic_agent_node` + agents, but with a fake LLM
      that returns numbered answers ("answer-2", "answer-3", ...).
    It then counts validator calls and regenerations and checks the final status
    in `validation_meta["status"]`:
        passed                -> answer accepted; `final` NOT set, summarizer runs next
        max_attempts_reached  -> every answer rejected; `final` = True
        validator_unavailable -> validator output unparseable too often; `final` = True
    No real LLM is called: no API key, no cost, same result every run, safe for CI.

    Sections: 1. happy paths, 2. max attempts, 3. validator parse errors,
    4. basic route and input guards.

WHAT IT DOES *NOT* ANSWER
    - The real ValidationAgent prompt, the parser on messy replies, and LLM
      exceptions (timeout, 429, None reply).
      -> tests/test_validator_node.py
    - Whether the validator's feedback reaches the retry prompt.
      -> tests/test_retry_prompt_capture.py
    - Whether the real model follows that feedback.
      -> scripts/feedback_injection_test.py (canary test, calls the real LLM)
    - Whether retries fix REAL issues, or how the real validator judges answers.
      -> realistic injection + LLM judge / eval retry metrics (src/evals/)
    - What the API returns for each status.
      -> tests/test_api_mappings.py, tests/test_api_errors.py

WHY IT EXISTS
    Guards the control-flow fixes made to the loop, i.e. regressions like:
    - moving the max-attempts check back ABOVE validation -> last generated answer
      is never validated (5 generations, only 4 validations)
    - regenerating on a validator parse error -> a possibly good answer is thrown
      away and an attempt is burned
    - removing the MAX_PARSE_RETRIES cap -> infinite loop on a broken validator
    - removing the per-answer `parse_retries = 0` reset -> a later answer is cut off
      by parse failures that happened on an earlier answer

HOW TO RUN (from the repo root)
    pytest tests/test_validation_loop.py -v
"""

from types import SimpleNamespace

import pytest

import nodes.basic_node as basic_node
import nodes.reason_node as reason_node
import nodes.validation_node as validation_node
from nodes.validation_node import MAX_PARSE_RETRIES

PASS = '{"decision": "pass", "reason": "ok"}'
FAIL = '{"decision": "fail", "reason": "Implies guaranteed returns."}'
BAD = "this is not json"          # validator glitch -> parse_error


class NumberedLLM:
    """Fake LLM returning 'answer-2', 'answer-3', ... so we can tell which answer was validated."""

    def __init__(self, start: int = 2):
        self.next_n = start
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        reply = f"answer-{self.next_n}"
        self.next_n += 1
        return SimpleNamespace(content=reply)


class Harness:
    """Runs validation_node with a scripted validator and records what happened."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.llm = NumberedLLM()
        self.validated: list[str] = []     # candidate_response seen by each validator call
        monkeypatch.setattr(reason_node.agent, "llm", self.llm)
        monkeypatch.setattr(basic_node.basic_agent, "llm", self.llm)

    @property
    def validator_calls(self) -> int:
        return len(self.validated)

    @property
    def regenerations(self) -> int:
        return self.llm.calls

    def run(self, script: list[str], route: str = "reasoning", **overrides) -> dict:
        verdicts = iter(script)

        def fake_validator(inp):
            self.validated.append(inp.candidate_response)
            try:
                return next(verdicts)
            except StopIteration:
                pytest.fail(f"validator called more times than scripted ({len(script)})")

        self.monkeypatch.setattr(validation_node.validation_agent, "run", fake_validator)

        state = {
            "query": "Compare debt funds vs fixed deposits.",
            "profile": SimpleNamespace(intent="analysis", risk="medium", personalized=False),
            "attempt_counter": 1,              # answer-1 already generated upstream
            "max_attempts": 5,
            "reasons": [],
        }
        if route == "basic":
            state["facts_response"] = "answer-1"
        else:
            state["reasoning_response"] = "answer-1"
        state.update(overrides)
        return validation_node.validation_node(state)


@pytest.fixture
def loop(monkeypatch) -> Harness:
    return Harness(monkeypatch)


# ---------------------------------------------------------------------------
# 1. Happy paths
# ---------------------------------------------------------------------------

def test_pass_first_try_does_not_regenerate(loop):
    """A first-try pass returns immediately: 1 validator call, 0 regenerations."""
    state = loop.run([PASS])

    assert state["validation_meta"]["status"] == "passed"
    assert loop.validator_calls == 1
    assert loop.regenerations == 0
    assert not state.get("final")       # summarizer still runs downstream


def test_fail_then_pass_regenerates_once_and_validates_new_answer(loop):
    """Fail -> regenerate once -> the NEW answer (not the old one) is validated and passes."""
    state = loop.run([FAIL, PASS])

    assert state["validation_meta"]["status"] == "passed"
    assert loop.regenerations == 1
    assert loop.validated == ["answer-1", "answer-2"]
    assert state["attempt_counter"] == 2


# ---------------------------------------------------------------------------
# 2. Max attempts: every generated answer is validated before stopping
# ---------------------------------------------------------------------------

def test_always_fail_validates_every_answer_before_stopping(loop):
    """REGRESSION GUARD for the 'last answer never validated' bug.
    max_attempts=5 -> 5 answers generated AND 5 validated (old loop: 5 generated, 4 validated)."""
    state = loop.run([FAIL] * 5)

    assert state["validation_meta"]["status"] == "max_attempts_reached"
    assert state["final"] is True
    assert loop.regenerations == 4                     # answers 2..5
    assert loop.validated == [f"answer-{n}" for n in range(1, 6)]
    assert state["attempt_counter"] == 5
    assert "Implies guaranteed returns." not in state["final_response"]
    assert state["validation_meta"]["last_reason"] == "Implies guaranteed returns."


def test_max_attempts_one_stops_after_single_validation(loop):
    """Edge case: with max_attempts=1 the first failure is final; nothing is regenerated."""
    state = loop.run([FAIL], max_attempts=1)

    assert state["validation_meta"]["status"] == "max_attempts_reached"
    assert loop.validator_calls == 1
    assert loop.regenerations == 0


# ---------------------------------------------------------------------------
# 3. Validator parse errors: re-validate the SAME answer, never regenerate for them
# ---------------------------------------------------------------------------

def test_parse_error_then_pass_revalidates_same_answer(loop):
    """A validator glitch re-validates the SAME answer; no regeneration, no attempt burned."""
    state = loop.run([BAD, PASS])

    assert state["validation_meta"]["status"] == "passed"
    assert loop.validated == ["answer-1", "answer-1"]
    assert loop.regenerations == 0
    assert state["attempt_counter"] == 1


@pytest.mark.parametrize("bad_output", ["", BAD, '{"decision": "maybe", "reason": "x"}'],
                         ids=["empty", "not_json", "invalid_decision"])
def test_parse_errors_exhausted_fail_closed_without_regenerating(loop, bad_output):
    """Validator broken for 1 + MAX_PARSE_RETRIES calls -> stop with `validator_unavailable`.
    No reasoning LLM call is wasted, and the raw validator output is NOT shown to the user."""
    state = loop.run([bad_output] * (1 + MAX_PARSE_RETRIES))

    assert state["validation_meta"]["status"] == "validator_unavailable"
    assert state["final"] is True
    assert loop.regenerations == 0
    assert loop.validator_calls == 1 + MAX_PARSE_RETRIES
    assert "couldn't verify" in state["final_response"]          # generic user message
    assert "Raw output preview" not in state["final_response"]   # validator internals stay in logs/meta


def test_parse_retry_budget_resets_for_each_new_answer(loop):
    """REGRESSION GUARD for the per-answer reset.
    answer-1: glitch, then real fail (1 parse failure used) -> regenerate.
    answer-2: glitch, glitch, then pass. With a per-RUN counter, answer-2's second glitch
    would be the 3rd overall and end the run as `validator_unavailable`."""
    state = loop.run([BAD, FAIL, BAD, BAD, PASS])

    assert state["validation_meta"]["status"] == "passed"
    assert loop.validated == ["answer-1", "answer-1", "answer-2", "answer-2", "answer-2"]
    assert loop.regenerations == 1


def test_parse_errors_on_last_attempt_still_judge_that_answer(loop):
    """Glitches on the FINAL attempt are re-validated before giving up, so the last
    answer gets a real verdict (here: fail -> max_attempts_reached, not validator_unavailable)."""
    state = loop.run([FAIL] * 4 + [BAD, BAD, FAIL])

    assert state["validation_meta"]["status"] == "max_attempts_reached"
    assert loop.validator_calls == 7
    assert loop.regenerations == 4
    assert loop.validated[-3:] == ["answer-5"] * 3


# ---------------------------------------------------------------------------
# 4. Basic route and input guards
# ---------------------------------------------------------------------------

def test_basic_route_regenerates_via_basic_agent(loop):
    """On the basic route a failure regenerates through basic_agent_node and the new
    facts_response is the one validated next."""
    state = loop.run([FAIL, PASS], route="basic")

    assert state["validation_meta"]["status"] == "passed"
    assert loop.validated == ["answer-1", "answer-2"]
    assert state["facts_response"] == "answer-2"


def test_missing_candidate_raises(loop):
    """No upstream answer at all is a programming error, not a validation failure."""
    with pytest.raises(ValueError, match="No upstream response"):
        loop.run([PASS], reasoning_response="")
