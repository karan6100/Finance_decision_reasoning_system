"""
Retry / back-off / timeout behaviour of the LLM client.

Back-off lives in the groq SDK (not in our code): LLMFactory only passes
`max_retries`. These tests point a real ChatGroq at a fake httpx transport so
no network or API key is used, and record the sleeps the SDK requests instead
of actually sleeping.

Note: tests/conftest.py replaces LLMFactory.get_llm for the whole session, so
we build ChatGroq directly with the same arguments the factory uses.
"""

import httpx
import pytest
import groq
from langchain_groq import ChatGroq

OK_BODY = {
    "id": "x", "object": "chat.completion", "created": 0, "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "hi"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _make_llm(handler, max_retries):
    return ChatGroq(
        model="m", temperature=0, api_key="test-key",
        max_retries=max_retries,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


@pytest.fixture
def sleeps(monkeypatch):
    """Capture the SDK's retry sleeps instead of really sleeping."""
    recorded = []
    monkeypatch.setattr("groq._base_client.time.sleep", recorded.append)
    return recorded


def test_429_is_retried_with_exponential_backoff_then_succeeds(sleeps):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] <= 3:                       # no Retry-After header
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        return httpx.Response(200, json=OK_BODY)

    assert _make_llm(handler, max_retries=6).invoke("hello").content == "hi"

    assert calls["n"] == 4                        # 1 try + 3 retries
    # nominal 0.5 -> 1 -> 2s, each x random jitter in (0.75, 1.0]
    for got, nominal in zip(sleeps, (0.5, 1.0, 2.0)):
        assert 0.75 * nominal <= got <= nominal


def test_retry_after_header_overrides_backoff(sleeps):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "7"}, json={})
        return httpx.Response(200, json=OK_BODY)

    _make_llm(handler, max_retries=3).invoke("hello")
    assert sleeps == [7.0]                        # server's hint, no jitter


def test_gives_up_after_max_retries(sleeps):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    with pytest.raises(groq.RateLimitError):
        _make_llm(handler, max_retries=2).invoke("hello")

    assert calls["n"] == 3                        # 1 try + 2 retries
    assert len(sleeps) == 2


def test_non_retryable_error_is_not_retried(sleeps):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    with pytest.raises(groq.BadRequestError):
        _make_llm(handler, max_retries=5).invoke("hello")

    assert calls["n"] == 1 and sleeps == []


def test_timeouts_are_retried_then_raised(sleeps):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        raise httpx.ReadTimeout("simulated slow response", request=request)

    with pytest.raises(groq.APITimeoutError):
        _make_llm(handler, max_retries=2).invoke("hello")

    assert calls["n"] == 3 and len(sleeps) == 2
