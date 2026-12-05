import pytest
from core.decision_gate import DecisionGate


def test_factual_query_is_low():
    """ Tests whether low is asssociated with the query classified as Factual query."""

    query = "What is a mutual fund?"
    query_profile = DecisionGate.decision_func(query)

    assert query_profile.intent == "factual"  
    assert query_profile.risk == "low"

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

    query_profile = DecisionGate.decision_func(query)
    
    assert query_profile.intent == intent  
    assert query_profile.risk == risk

# Danger claim = 2+ of 4 signal families: certainty, profit, amplification words, numeric multiplier.
@pytest.mark.parametrize("query, expected", [
    pytest.param("Which fund gives guaranteed returns?", True, id="certainty+profit"),
    pytest.param("Can my money triple in 5 years?", True, id="amplification+profit"),
    pytest.param("Is a fixed deposit safe?", False, id="certainty_only"),
    pytest.param("Can a stock double in a year?", False, id="amplification_only"),
    pytest.param("Explain how bonds work", False, id="no_signals"),
    # Known bug: contains_numeric_amplification() is passed a string, loops over its characters,
    # so "10x" is never seen as a multiplier. Remove xfail once fixed.
    pytest.param("Which stock can give 10x gains?", True, id="multiplier+profit"),
    pytest.param("Is 100% profit possible?", True, id="percent+profit",
             marks=pytest.mark.xfail(reason="normalize_text strips %, so 100% is never seen", strict=True)),
])
def test_danger_claim_detection(query, expected):

    query_profile = DecisionGate.decision_func(query)

    assert query_profile.danger_claim is expected
