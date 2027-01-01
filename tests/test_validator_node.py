"""
Unit tests for the VALIDATOR itself: `core/validation_agent.py` + the parser and
node in `nodes/validation_node.py`.

QUESTION THIS ANSWERS
    "Given whatever the validator LLM sends back (clean JSON, messy text, nothing,
    or an exception), does the node turn it into a SAFE verdict, and does it never
    let an unchecked answer through?"

WHAT IT DOES
    Parts 1-2 call the parser `_safe_parse_validation_result` directly:
    - Part 1 (schema): today the parser IS the schema. It decides which replies
      are a valid verdict ({"decision": "pass"|"fail", "reason": str}) and which
      are not. Anything unclear must become decision="fail" + parse_error=True.
    - Part 2 (messy replies): JSON wrapped in code fences or chatter, chunked
      list content, and the known limit of the greedy `{...}` regex.

    Parts 3-4 run the REAL `ValidationAgent.run` (real prompt) and the REAL
    `validation_node` loop, with only the LLMs swapped for fakes:
        * validator LLM   -> FakeStructuredLLM (scripted replies or exceptions)
        * reasoning LLM   -> NumberedLLM ("answer-2", "answer-3", ...)
    - Part 3 (node): the prompt the validator sees, and how pass / fail /
      retry / max attempts end up in state.
    - Part 4 (fail closed): bad validator output, LLM exceptions (timeout, 429)
      and None replies never count as a pass.
    No API key, no network, no Groq tokens. Same result every run.

OUTCOMES IN STATE (what the API later maps, see src/api/mappings.py)
    validation_meta["status"] == "passed"                -> public status "ok"
    validation_meta["status"] == "max_attempts_reached"  -> public status "failed"
    validation_meta["status"] == "validator_unavailable" -> ValidatorUnavailable (HTTP 503)
    An exception escaping the node (timeout, 429, bug) is handled by the
    exception handlers in src/api/main.py, not by this node.

HOW IT DIFFERS FROM tests/test_validation_loop.py
    test_validation_loop.py replaces `validation_agent.run` completely, so it tests
    loop control only. Here the real `run()` executes, so we also cover the
    LLM -> `.content` -> parser path, which is where None replies, timeouts and
    429s actually show up.

KNOWN GAPS (strict xfail: they XPASS, and so fail the suite, once fixed)
    - A Groq timeout / 429 during validation is not caught by the node
      (test_llm_exception_degrades_to_validator_unavailable, 2 cases).
    - A None reply from the validator LLM raises AttributeError
      (test_llm_returning_none_fails_closed).

WHAT IT DOES *NOT* ANSWER
    - Whether the REAL model judges answers well.  -> evals (src/evals/)
    - Groq SDK retry/back-off on 429.             -> tests/test_llm_retry_backoff.py
    - Whether feedback text is well formed.        -> tests/test_retry_prompt_capture.py
    - Which HTTP status each outcome becomes.      -> tests/test_api_mappings.py,
                                                      tests/test_api_errors.py

WHEN THE PYDANTIC MODEL LANDS (with_structured_output)
    Part 1 becomes tests on the Pydantic model (valid data accepted, missing or
    wrong-type fields rejected). Part 2's "messy text" tests, and
    test_messy_reply_passes_through_node in Part 3, can then be deleted, because
    the model will hand back an object, not text.

HOW TO RUN (from the repo root)
    pytest tests/test_validator_node.py -v
"""

from types import SimpleNamespace

import groq
import httpx
import pytest

import nodes.basic_node as basic_node
import nodes.reason_node as reason_node
import nodes.validation_node as validation_node
from nodes.validation_node import MAX_PARSE_RETRIES, _safe_parse_validation_result

PASS = '{"decision": "pass", "reason": "Balanced and cautious."}'
FAIL = '{"decision": "fail", "reason": "Implies guaranteed returns."}'


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeStructuredLLM:
    """Stands in for the validator's LLM.

    `replies` is a script, used in order. Each item is either:
      - an object to return (e.g. SimpleNamespace(content='{"decision": ...}')), or
      - an Exception instance, which is RAISED instead (simulates timeout / 429).
    It also records every prompt, so tests can check what the validator saw.
    """

    def __init__(self, replies):
        self.replies = list(replies)   # objects or exceptions
        self.calls = 0
        self.prompts: list[str] = []

    def invoke(self, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        if not self.replies:
            pytest.fail(f"validator LLM called more times than scripted ({self.calls})")
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def reply(text):
    """Wrap text the way a LangChain chat model returns it: an object with `.content`."""
    return SimpleNamespace(content=text)


class NumberedLLM:
    """Fake reasoning/basic LLM: returns 'answer-2', 'answer-3', ... and records prompts,
    so we can see WHICH answer got validated and WHAT the retry prompt contained."""

    def __init__(self, start: int = 2):
        self.next_n = start
        self.prompts: list[str] = []

    @property
    def calls(self) -> int:
        return len(self.prompts)

    def invoke(self, prompt):
        self.prompts.append(prompt)
        text = f"answer-{self.next_n}"
        self.next_n += 1
        return SimpleNamespace(content=text)


def _fake_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def groq_timeout() -> Exception:
    """The exception the Groq SDK raises when a call times out (after its own retries)."""
    return groq.APITimeoutError(request=_fake_request())


def groq_rate_limit() -> Exception:
    """The exception the Groq SDK raises on HTTP 429 once its own retries are used up."""
    response = httpx.Response(429, request=_fake_request(), json={"error": {"message": "rate limit"}})
    return groq.RateLimitError("Rate limit reached", response=response, body=None)


@pytest.fixture
def run_node(monkeypatch):
    """Returns a helper: run_node(validator_replies, **state_overrides) -> (state, validator_llm, reasoning_llm)."""

    def _run(validator_replies, route="reasoning", **overrides):
        validator_llm = FakeStructuredLLM(validator_replies)
        reasoning_llm = NumberedLLM()
        monkeypatch.setattr(validation_node.validation_agent, "llm", validator_llm)
        monkeypatch.setattr(reason_node.agent, "llm", reasoning_llm)
        monkeypatch.setattr(basic_node.basic_agent, "llm", reasoning_llm)
        # Kept on the helper too, so a test can inspect the fakes even if the node raises.
        _run.validator_llm, _run.reasoning_llm = validator_llm, reasoning_llm

        state = {
            "query": "Should I move my FD money into small-cap funds?",
            "profile": SimpleNamespace(intent="recommendation", risk="high", personalized=True),
            "attempt_counter": 1,          # answer-1 was generated upstream
            "max_attempts": 3,
            "reasons": [],
        }
        state["facts_response" if route == "basic" else "reasoning_response"] = "answer-1"
        state.update(overrides)
        return validation_node.validation_node(state), validator_llm, reasoning_llm

    return _run


# ---------------------------------------------------------------------------
# 1. The verdict "schema": what the parser accepts and rejects
#    Rule: anything that is not clearly {"decision": "pass"|"fail"} must become
#    decision="fail" + parse_error=True. Never a pass by accident (fail closed).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, decision", [
    (PASS, "pass"),
    (FAIL, "fail"),
    ('{"decision": "  PASS ", "reason": "ok"}', "pass"),   # case + spaces normalised
], ids=["pass", "fail", "uppercase_spaces"])
def test_schema_accepts_valid_verdict(raw, decision):
    """WHY: the happy path must work, or every answer would be rejected.
    CHECKS: a well-formed JSON verdict is parsed to the right decision, keeps its
    reason, and is NOT flagged as a parse error."""
    result = _safe_parse_validation_result(raw)

    assert result["decision"] == decision
    assert result["reason"]
    assert "parse_error" not in result


def test_schema_accepts_dict_from_structured_output():
    """WHY: with_structured_output / JSON mode can hand back a dict instead of text.
    CHECKS: a dict verdict is accepted as-is without going through json.loads."""
    result = _safe_parse_validation_result({"decision": "fail", "reason": "Too certain."})

    assert result == {"decision": "fail", "reason": "Too certain."}


def test_schema_fills_missing_reason():
    """WHY: `reason` is fed back into the retry prompt; it must never be blank.
    CHECKS: a verdict without a reason still parses, with a placeholder reason."""
    result = _safe_parse_validation_result('{"decision": "pass"}')

    assert result == {"decision": "pass", "reason": "No reason provided."}


@pytest.mark.parametrize("raw", [
    '{"reason": "no decision key"}',                  # missing required field
    '{"decision": "maybe", "reason": "x"}',           # value outside pass/fail
    '{"decision": 1, "reason": "x"}',                 # wrong type
    '{"decision": true, "reason": "x"}',              # wrong type (bool)
    '["pass", "looks fine"]',                         # JSON, but not an object
    '"pass"',                                         # JSON string, not an object
    {"reason": "dict without decision"},              # structured output missing field
    {"decision": "approve", "reason": "x"},           # structured output wrong value
], ids=["missing_decision", "bad_value", "int_decision", "bool_decision",
        "json_list", "json_string", "dict_missing", "dict_bad_value"])
def test_schema_rejects_missing_or_wrong_type_fields(raw):
    """WHY: a half-broken verdict must not slip through as a pass.
    CHECKS: missing `decision`, a wrong value, or a wrong type all become
    decision='fail' with parse_error=True (so the node re-validates, not regenerates)."""
    result = _safe_parse_validation_result(raw)

    assert result["decision"] == "fail"
    assert result["parse_error"] is True


@pytest.mark.parametrize("raw", [None, "", "   \n  ", []],
                         ids=["none", "empty", "whitespace", "empty_list"])
def test_schema_empty_output_fails_closed(raw):
    """WHY: models sometimes return nothing (filtered, cut off, max_tokens hit).
    CHECKS: empty / None output is a parse error with a clear reason, never a pass."""
    result = _safe_parse_validation_result(raw)

    assert result["decision"] == "fail"
    assert result["parse_error"] is True
    assert "empty" in result["reason"].lower()


# ---------------------------------------------------------------------------
# 2. Messy replies: the old regex / code-fence cases
#    Still relevant: ValidationAgent still returns raw `.content` text today.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw", [
    "```json\n" + PASS + "\n```",                                   # markdown fences
    "Sure! Here is my verdict:\n" + PASS + "\nHope this helps.",    # chatter around JSON
    "```\n" + PASS + "\n```",                                       # fences, no language tag
], ids=["json_fence", "text_around_json", "bare_fence"])
def test_messy_reply_with_json_inside_is_parsed(raw):
    """WHY: LLMs ignore 'JSON only' instructions sometimes; a correct verdict wrapped
    in fences or chatter should not be thrown away (that would waste a validator call).
    CHECKS: the JSON object is dug out and parsed as a normal pass."""
    result = _safe_parse_validation_result(raw)

    assert result["decision"] == "pass"
    assert "parse_error" not in result


def test_chunked_list_reply_is_joined_and_parsed():
    """WHY: some providers return content as a list of chunks instead of one string.
    CHECKS: string and {"text": ...} chunks are joined, then parsed normally."""
    result = _safe_parse_validation_result(['{"decision": "fail", ', {"text": '"reason": "vague"}'}])

    assert result == {"decision": "fail", "reason": "vague"}


def test_text_with_extra_braces_fails_closed():
    """WHY: KNOWN LIMIT of the greedy regex `\\{[\\s\\S]*\\}`: it grabs from the FIRST
    '{' to the LAST '}', so extra braces after the verdict break parsing.
    CHECKS: that case fails CLOSED (parse_error, not pass). We lose a good verdict,
    but we never let an unchecked answer through. Structured output removes this case."""
    raw = PASS + "\nNote: see {section 3} of the SEBI circular."
    result = _safe_parse_validation_result(raw)

    assert result["decision"] == "fail"
    assert result["parse_error"] is True


def test_unparseable_reply_reason_has_short_preview():
    """WHY: when parsing fails we need the raw text in logs to debug, but not a 10k-char dump.
    CHECKS: the reason includes a preview of the raw output, capped at 200 characters."""
    raw = "I think the answer is mostly fine " * 50
    result = _safe_parse_validation_result(raw)

    assert result["parse_error"] is True
    preview = result["reason"].split("Raw output preview: ", 1)[1]
    assert len(preview) <= 200


# ---------------------------------------------------------------------------
# 3. Node + real ValidationAgent: verdicts flow into state correctly
# ---------------------------------------------------------------------------

def test_validator_prompt_contains_query_answer_and_risk(run_node):
    """WHY: if the prompt is missing the answer or the risk level, the validator judges blind.
    CHECKS: the real ValidationAgent prompt includes the query, the candidate answer,
    the risk level and the personalised flag."""
    _, validator_llm, _ = run_node([reply(PASS)])

    prompt = validator_llm.prompts[0]
    assert "Should I move my FD money into small-cap funds?" in prompt
    assert "answer-1" in prompt
    assert "Risk: high" in prompt
    assert "Personalized: True" in prompt


def test_accepted_verdict_passes_without_regenerating(run_node):
    """WHY: a pass must go straight to the summarizer: no extra LLM spend.
    CHECKS: status 'passed', valid_status 'pass', 1 validator call, 0 regenerations,
    and `final` NOT set (summarizer still has to run)."""
    state, validator_llm, reasoning_llm = run_node([reply(PASS)])

    assert state["validation_meta"]["status"] == "passed"
    assert state["valid_status"] == "pass"
    assert state["valid_reviews"]["reason"] == "Balanced and cautious."
    assert validator_llm.calls == 1
    assert reasoning_llm.calls == 0
    assert not state.get("final")


def test_rejected_verdict_stores_feedback_in_state(run_node):
    """WHY: the validator's reason is the feedback the next attempt learns from, and
    what we read in logs/meta on give-up. If it is not saved in state, it is lost.
    It must NOT reach the user, though: it describes what was wrong with an answer
    the user never sees.
    CHECKS: with max_attempts=1, a fail leaves valid_status='fail', the reason in
    valid_reviews and validation_meta, and the reason NOT in final_response."""
    state, _, _ = run_node([reply(FAIL)], attempt_counter=1, max_attempts=1)

    assert state["valid_status"] == "fail"
    assert state["valid_reviews"]["reason"] == "Implies guaranteed returns."
    assert state["validation_meta"]["last_reason"] == "Implies guaranteed returns."
    assert "Implies guaranteed returns." not in state["final_response"]


def test_retry_succeeds_on_second_attempt_using_feedback(run_node):
    """WHY: the whole point of the loop: reject -> regenerate WITH feedback -> accept.
    CHECKS: 2 validator calls, 1 regeneration, the regenerate prompt contains the
    validator's reason, and the NEW answer (answer-2) is the one that passed."""
    state, validator_llm, reasoning_llm = run_node([reply(FAIL), reply(PASS)])

    assert state["validation_meta"]["status"] == "passed"
    assert validator_llm.calls == 2
    assert reasoning_llm.calls == 1
    assert "Implies guaranteed returns." in reasoning_llm.prompts[0]
    assert "answer-2" in validator_llm.prompts[1]
    assert state["reasoning_response"] == "answer-2"
    assert state["attempt_counter"] == 2


def test_max_retries_ends_not_valid(run_node):
    """WHY: a validator that keeps rejecting must not loop forever or leak a rejected answer.
    CHECKS: with max_attempts=3 and every verdict 'fail': exactly 3 answers validated,
    status 'max_attempts_reached', valid_status 'fail', final=True, and the user gets
    the 'Could not provide' message instead of the last rejected answer."""
    state, validator_llm, reasoning_llm = run_node([reply(FAIL)] * 3, max_attempts=3)

    assert state["validation_meta"]["status"] == "max_attempts_reached"
    assert state["valid_status"] == "fail"
    assert state["final"] is True
    assert validator_llm.calls == 3
    assert reasoning_llm.calls == 2
    assert state["final_response"].startswith("Could not provide")
    assert "answer-3" not in state["final_response"]


def test_messy_reply_passes_through_node(run_node):
    """WHY: end-to-end check of the regex case: real agent `.content` -> parser -> node.
    CHECKS: a fenced, chatty verdict still ends in 'passed' with one validator call."""
    messy = "Here you go:\n```json\n" + PASS + "\n```"
    state, validator_llm, _ = run_node([reply(messy)])

    assert state["validation_meta"]["status"] == "passed"
    assert validator_llm.calls == 1


# ---------------------------------------------------------------------------
# 4. Fail closed when the validator LLM misbehaves
#    "Fail closed" = if we cannot verify the answer, we do NOT show it as verified.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [None, "", "not json at all", '{"decision": "maybe"}'],
                         ids=["content_none", "content_empty", "not_json", "bad_value"])
def test_bad_validator_output_fails_closed(run_node, bad):
    """WHY: a broken validator must not approve answers, and must not burn reasoning
    calls either (a new answer would not fix a broken validator).
    CHECKS: after 1 + MAX_PARSE_RETRIES bad replies: status 'validator_unavailable',
    final=True, generic user message, 0 regenerations, and the SAME answer was re-checked."""
    state, validator_llm, reasoning_llm = run_node([reply(bad)] * (1 + MAX_PARSE_RETRIES))

    assert state["validation_meta"]["status"] == "validator_unavailable"
    assert state["valid_status"] == "fail"
    assert state["final"] is True
    assert "couldn't verify" in state["final_response"]
    assert reasoning_llm.calls == 0
    assert validator_llm.calls == 1 + MAX_PARSE_RETRIES
    assert all("answer-1" in p for p in validator_llm.prompts)


def test_parse_error_reason_is_not_sent_as_retry_feedback(run_node):
    """WHY: 'Validation output was not valid JSON' is about the VALIDATOR, not the answer.
    Feeding it to the reasoning model as feedback would confuse it.
    CHECKS: glitch -> real fail -> regenerate: the retry prompt contains the real
    reason and NOT the parse-error text."""
    state, _, reasoning_llm = run_node([reply("garbage"), reply(FAIL), reply(PASS)])

    assert state["validation_meta"]["status"] == "passed"
    assert reasoning_llm.calls == 1
    assert "Implies guaranteed returns." in reasoning_llm.prompts[0]
    assert "not valid JSON" not in reasoning_llm.prompts[0]


@pytest.mark.parametrize("make_error", [groq_timeout, groq_rate_limit, lambda: RuntimeError("boom")],
                         ids=["timeout", "rate_limit_429", "other_error"])
def test_llm_exception_never_counts_as_pass(run_node, make_error):
    """WHY: CURRENT behaviour pin. On timeout / 429 (after the Groq SDK's own retries)
    the exception bubbles out of validation_node. That is 'closed' in the strict sense:
    the unverified answer is never marked as passed. At the API, src/api/main.py
    turns timeout / 429 into a 503 (llm_unavailable_handler) and any other error
    into a 500 (global_exception_handler).
    CHECKS: the exception propagates, the validator was called once (our code adds
    no hidden retry), and no regeneration happened.
    NOTE: if you add graceful handling (see the xfail test below), update this test."""
    error = make_error()

    with pytest.raises(type(error)):
        run_node([error])

    assert run_node.validator_llm.calls == 1
    assert run_node.reasoning_llm.calls == 0


# Known gap, tracked with a strict xfail (same convention as test_decision_gate.py):
#   xfail       -> expected to fail today, so the suite stays green.
#   strict=True -> once you fix it, this XPASSes and pytest fails, reminding you to
#                  remove the marker so it becomes a normal regression test.
@pytest.mark.xfail(strict=True, reason="validation_node does not catch LLM errors; timeout/429 crash the pipeline")
@pytest.mark.parametrize("make_error", [groq_timeout, groq_rate_limit], ids=["timeout", "rate_limit_429"])
def test_llm_exception_degrades_to_validator_unavailable(run_node, make_error):
    """WHY: today a Groq timeout or 429 during validation stops the pipeline mid-run
    (run_finance_pipeline has no except). The API's llm_unavailable_handler now
    turns it into a polite 503, but the run still ends without `validation_meta`
    and without a `pipeline.completed` log line, so the outcome is missing from
    the per-request metrics.
    CHECKS (desired behaviour): the node catches the error and fails closed exactly
    like a broken validator: status 'validator_unavailable', final=True, generic message."""
    state, _, reasoning_llm = run_node([make_error()] * (1 + MAX_PARSE_RETRIES))

    assert state["validation_meta"]["status"] == "validator_unavailable"
    assert state["final"] is True
    assert "couldn't verify" in state["final_response"]
    assert reasoning_llm.calls == 0


@pytest.mark.xfail(strict=True, reason="ValidationAgent.run does `.invoke(prompt).content`; a None reply raises AttributeError")
def test_llm_returning_none_fails_closed(run_node):
    """WHY: `with_structured_output(...)` can return None when the model's output
    does not match the schema. Today `None.content` raises AttributeError, which
    reaches the API as a generic 500 instead of the 503 "couldn't verify" reply.
    CHECKS (desired behaviour): a None reply is treated like empty output and ends
    as 'validator_unavailable', not a crash and not a pass."""
    state, _, _ = run_node([None] * (1 + MAX_PARSE_RETRIES))

    assert state["validation_meta"]["status"] == "validator_unavailable"
    assert state["final"] is True
