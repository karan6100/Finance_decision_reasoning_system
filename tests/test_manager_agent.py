"""
Unit tests for ManagerAgent (src/core/manager_agent.py).

WHAT ManagerAgent DOES
    Takes the DecisionProfile from DecisionGate and returns a Decision with a route:
        danger_claim AND personalized -> "unsafe"   (hard override, checked first)
        risk == "high"                -> "require_clarification"
        risk == "medium"              -> "allow_reasoning"
        risk == "low"                 -> "allow_basic"

WHY BUILD THE PROFILE BY HAND (instead of going through DecisionGate)
    Isolation. These tests check ManagerAgent's rules only. If they went through
    DecisionGate, a keyword bug there would fail these tests too, and you'd debug the
    wrong file. Each unit test should have one reason to fail.

WHAT IS NOT TESTED, ON PURPOSE
    confidence_cap: it's written into the state but never read anywhere, so a test
    would lock in a value nobody uses.

RUN
    pytest tests/test_manager_agent.py
"""

import pytest

from core.manager_agent import ManagerAgent
from schema.types import DecisionProfile


def make_profile(intent: str = "education",
                 reasons: list[str] | None = None,
                 risk: str = "low",
                 personalized: bool = False,
                 danger_claim: bool = False) -> DecisionProfile:
    """Build a fake DecisionProfile with sensible defaults.

    Why a helper: DecisionProfile has 5 required fields. With defaults, each test only
    passes the fields that matter for that case, so the intent of the test is visible.
    Why reasons defaults to None and not []: a mutable default ([]) is created once and
    shared by every call, a classic Python bug. `reasons or []` makes a fresh list each time.
    Call it with KEYWORD arguments: positional ones land in the wrong parameter
    (that's how risk ended up False and manager() returned None).
    """
    return DecisionProfile(
        intent=intent,
        risk=risk,
        personalized=personalized,
        danger_claim=danger_claim,
        reasons=reasons or [],
    )


@pytest.mark.parametrize("risk, personalized, danger_claim, route", [
    # One row per branch of manager():
    pytest.param("low", False, False, "allow_basic", id="allow_basic"),
    pytest.param("medium", False, False, "allow_reasoning", id="require_reasoning"),
    pytest.param("high", True, False, "require_clarification", id="high_clarify"),
    pytest.param("high", True, True, "unsafe", id="unsafe"),
    # Precedence: unsafe must win even when risk is low. Catches someone reordering the ifs.
    pytest.param("low", True, True, "unsafe", id="unsafe_overrides_low"),
    # Near-miss: danger alone (not personalized) is NOT unsafe; it follows risk.
    # Records current behaviour; this is the gap noted in LIMITATIONS.md.
    pytest.param("low", False, True, "allow_basic", id="danger_alone_not_unsafe"),
])
def test_manager_gate(risk, personalized, danger_claim, route):
    """Each combination of flags must map to the right route.

    Why: the route decides what happens next (basic answer, reasoning, ask the user to
    clarify, or refuse). A wrong route is the most costly bug in this component.
    """
    profile = make_profile(risk=risk, personalized=personalized, danger_claim=danger_claim)
    decision = ManagerAgent().manager(profile=profile)

    assert decision.route == route


def test_reasons_are_appended():
    """The manager must KEEP the gate's reasons and ADD its own, not replace them.

    Why: reasons is the audit trail of why a query got its route. manager_node writes it
    to the state, the Streamlit debug view shows it, and pipeline.py logs reasons_count.
    If someone "simplifies" a branch to reasons=[...] (dropping `profile.reasons +`), the
    route is still right, so test_manager_gate passes, but the evidence is lost.
    Only this test catches that.
    """
    profile = make_profile(risk="medium", reasons=["from gate"])
    decision = ManagerAgent().manager(profile=profile)

    assert decision.reasons[0] == "from gate"   # gate's reason survived, still first
    assert len(decision.reasons) == 2           # manager added exactly one of its own


# Known bug, tracked with a strict xfail:
#   Today an unknown risk value matches none of the ifs, so manager() falls off the end
#   and returns None. The caller then crashes later with a confusing
#   "'NoneType' object has no attribute 'route'" (you hit exactly this when risk was
#   passed positionally). Failing fast with a clear ValueError is the desired behaviour.
#   Fix: add `raise ValueError(f"Unknown risk: {profile.risk!r}")` at the end of manager(),
#   then delete this marker (strict=True will fail the suite to remind you).
@pytest.mark.xfail(reason="manager() returns None for unknown risk instead of raising", strict=True)
def test_invalid_risk_raises():
    """An unknown risk level must raise ValueError, not silently return None.

    Why: invalid input should fail loudly at the point where it's wrong. A silent None
    moves the crash somewhere else and makes the real cause harder to find.
    pytest.raises(ValueError) passes only if the code inside raises that exception.
    """
    profile = make_profile(risk="extreme")

    with pytest.raises(ValueError):
        ManagerAgent().manager(profile=profile)
