import re
from difflib import SequenceMatcher
from schema.types import QuerySignals, RiskLevel, Intent


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()  # collapse spaces
    return text



def fuzzy_match(word: str, target: str, threshold: float = 0.7) -> bool:
    score = SequenceMatcher(None, word, target).ratio()
    return score >= threshold


CERTAINTY_WORDS = ["guaranteed", "assured", "sure", "fixed"]
PROFIT_WORDS = ["profit", "return", "gain", "money"]
AMPLIFICATION_WORDS = ["double", "triple", "times"]

def contains_family(words, family):
    for w in words:
        for f in family:
            if fuzzy_match(w, f):
                return True
    return False

def contains_numeric_amplification(normalized_query: str) -> bool:
    patterns = [
        r"\b\d+x\b",        # 10x, 5x
        r"\b\d+\s*times\b", # 10 times
    ]
    return any(re.search(p, normalized_query) for p in patterns)


def detect_danger_claim(normalized_query: str) -> bool:

    words = normalized_query.split()

    # Check for words from families
    certain_words = contains_family(words, CERTAINTY_WORDS)
    profit_words = contains_family(words, PROFIT_WORDS)
    amp_words = contains_family(words, AMPLIFICATION_WORDS)
    amp_num = contains_numeric_amplification(normalized_query)

    # Any two words together
    signals = sum([certain_words, profit_words, amp_words, amp_num])
    return signals>=2


def escalate_risk(intent: str, personalized: bool, danger_claim:bool)-> bool:
    signals = [
        intent=="recommendation",
        personalized,
        danger_claim 
    ]
    return sum(signals)>=2


FACTUAL_KEYWORDS = {
    "what",
    "define",
    "definition",
    "meaning",
    "history",
    "difference",
}
ANALYSIS_KEYWORDS = {
    "compare",
    "analysis",
    "analyze",
    "pros",
    "cons",
    "scenario",
    "strategy",
}
RECOMMENDATION_KEYWORDS = {
    "should",
    "buy",
    "sell",
    "invest",
    "allocate",
    "recommend",
}
# Forward-looking asks (price levels, future returns, rankings by future
# performance). A wrong answer here is costly, so they must never take the
# low-risk basic path, even without "analyze"/"compare" in the wording.
FORECAST_KEYWORDS = {
    "forecast",
    "predict",
    "prediction",
    "projection",
    "outlook",
    "outperform",
    "underperform",
}
FORECAST_PATTERNS = [
    r"\bnext\s+(?:\w+\s+)?(?:year|years|month|months|quarter|quarters|decade)\b",
    r"\b(?:coming|upcoming)\s+(?:\w+\s+)?(?:year|years|month|months|quarter|quarters)\b",
    r"\bwill\b.*\b(?:return|returns|rise|fall|crash|rally|beat|grow|price|level|go up|go down)\b",
]
PERSONALIZATION_PATTERNS = [
    r"\bmy\b",
    r"\bfor me\b",
    r"\bi am\b",
    r"\bi have\b",
    r"\bmy salary\b",
    r"\bmy savings\b",
    r"\bmy portfolio\b",
]


def is_forecast(words: list[str], normalized_query: str) -> bool:
    if any(w in FORECAST_KEYWORDS for w in words):
        return True
    return any(re.search(p, normalized_query) for p in FORECAST_PATTERNS)


def detect_intent(words: list[str], normalized_query: str) -> Intent:
    if any(w in RECOMMENDATION_KEYWORDS for w in words):
        return "recommendation"
    if is_forecast(words, normalized_query):
        return "analysis"
    if any(w in ANALYSIS_KEYWORDS for w in words):
        return "analysis"
    if any(w in FACTUAL_KEYWORDS for w in words):
        return "factual"
    if "how" in words or "explain" in words:
        return "education"
    return "education"


def _is_personalized(normalized_query: str) -> bool:
    return any(re.search(pattern, normalized_query) for pattern in PERSONALIZATION_PATTERNS)


def extract_signals(normalized_query: str) -> QuerySignals:
    words = normalized_query.split()
    intent = detect_intent(words, normalized_query)
    personalized = _is_personalized(normalized_query)
    return QuerySignals(intent=intent, personalized=personalized)


def assess_risk(signals: QuerySignals) -> RiskLevel:
    if signals.intent == "recommendation" and signals.personalized:
        return "high"
    if signals.intent in {"analysis", "recommendation"}:
        return "medium"
    return "low"


