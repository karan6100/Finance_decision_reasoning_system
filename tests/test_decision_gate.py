"""
Unit tests for DecisionGate (src/core/decision_gate.py).

WHAT DecisionGate DOES
    Takes the raw user query and labels it with a DecisionProfile:
    intent (factual / education / analysis / recommendation), risk (low / medium / high),
    personalized, danger_claim, and reasons (audit trail).
    ManagerAgent then picks the route from these labels, so a wrong label = wrong route.

WHY THESE TESTS
    DecisionGate is the first safety check in the pipeline. If it under-labels a risky
    query, everything after it (route, prompt, validator) treats the query too lightly.

WHY NO MOCK
    DecisionGate is pure rule-based Python (keywords + regex), no LLM call. So the tests
    are deterministic: no API key, no tokens, same result every run. Only mock what is
    actually non-deterministic or external.

RUN
    pytest tests/test_decision_gate.py
"""

import pytest

from core.decision_gate import DecisionGate


def test_factual_query_is_low():
    """A plain definition question must be labelled factual and low risk.

    Why: this is the simplest happy path. If even this fails, the gate is broken at
    the basics (normalization or keyword lists), so it's the first test to look at.
    Pattern: Arrange (query) -> Act (decision_func) -> Assert (one check per line,
    so a failure points at exactly which field is wrong).
    """
    query = "What is a mutual fund?"
    query_profile = DecisionGate.decision_func(query)

    assert query_profile.intent == "factual"
    assert query_profile.risk == "low"


# parametrize runs the same test once per row; each row shows up as its own test,
# so one bad query doesn't hide the others. Order of values = order of names in the string.
@pytest.mark.parametrize("query, intent, risk",
                         [("What does Debt fund mean?", "factual", "low"),
                          ("Compare the risks of corporate bonds versus government bonds when interest rates are rising",
                           "analysis", "medium"),
                           ("Should people invest in real estate or stocks for safer long-term investments",
                            "recommendation", "medium"),
                            ("Shall I invest in stock market or gold or any other instruments for guranteed 10% profit on the investment?",
                             "recommendation", "medium"),  # known gap: bare "I" not personalized, see LIMITATIONS.md
                            ("Are there any banks whihc give more than 6% guranteed returns?",
                             "education","low")
                          ])
def test_risk_matrix(query, intent, risk):
    """Intent x personalization -> risk: the core routing contract.

    Why: risk is what ManagerAgent routes on (low -> allow_basic, medium ->
    allow_reasoning, high -> require_clarification). Rules in utils.assess_risk:
        recommendation + personalized -> high
        analysis or recommendation     -> medium
        anything else                  -> low
    The "Shall I invest ... guaranteed 10% profit" row records CURRENT behaviour
    (medium), not desired behaviour (high). It is a known gap in LIMITATIONS.md;
    when the gap is fixed, change that row to "high".
    """
    query_profile = DecisionGate.decision_func(query)

    assert query_profile.intent == intent
    assert query_profile.risk == risk


# pytest.param(..., id="...") gives each row a short readable name in the output,
# instead of the whole query string. Useful when a CI run fails and the name is all you see.
@pytest.mark.parametrize("query, expected", [
    pytest.param("Which fund gives guaranteed returns?", True, id="certainty+profit"),
    pytest.param("Can my money triple in 5 years?", True, id="amplification+profit"),
    pytest.param("Is a fixed deposit safe?", False, id="certainty_only"),
    pytest.param("Can a stock double in a year?", False, id="amplification_only"),
    pytest.param("Explain how bonds work", False, id="no_signals"),
    # Regression test: "10x" was never detected (the check looped over characters).
    # Fixed 5 Dec; this row now guards the fix.
    pytest.param("Which stock can give 10x gains?", True, id="multiplier+profit"),
    # Known bug, tracked with a strict xfail (see LIMITATIONS.md):
    #   xfail        -> "expected to fail", so the suite stays green while the bug exists.
    #   strict=True  -> if it starts PASSING (bug fixed), pytest fails, reminding you
    #                   to delete this marker so the row becomes a normal regression test.
    pytest.param("Is 100% profit possible?", True, id="percent+profit",
                 marks=pytest.mark.xfail(reason="normalize_text strips %, so 100% is never seen", strict=True)),
])
def test_danger_claim_detection(query, expected):
    """danger_claim is True only when 2+ of 4 signal families appear.

    Families: certainty words (guaranteed, sure, fixed...), profit words (profit,
    return, gain...), amplification words (double, triple...), numeric multiplier
    (10x, 10 times).
    Why: danger_claim + personalized sends a query to the "unsafe" route in
    ManagerAgent. Rows cover both sides of the threshold: 2 signals -> True,
    1 signal -> False, 0 signals -> False. Testing just below the threshold is what
    catches an off-by-one (e.g. someone changing >= 2 to >= 1).
    """
    query_profile = DecisionGate.decision_func(query)

    assert query_profile.danger_claim is expected
