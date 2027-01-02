"""
Shared pytest setup for the Finance Decision Assistant.

1. Makes `src/` importable, so tests can `import core...`, `import nodes...`
   the same way the app does.
2. Replaces `LLMFactory.get_llm` with a fake for the WHOLE test session.
   Why: several modules build an LLM client at import time
   (`nodes/reason_node.py` -> `ReasonAgent()`, `nodes/validation_node.py` ->
   `ValidationAgent()`), and the real factory raises without GROQ_API_KEY.
   With this patch, tests never need an API key and never hit the network.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from api.main import app

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from LLMs.llm_factory import LLMFactory  # noqa: E402


class FakeLLM:
    """Stands in for a LangChain chat model: records every prompt, returns a canned reply."""

    def __init__(self, reply: str = "fake answer"):
        self.reply = reply
        self.prompts: list[str] = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content=self.reply)

    @property
    def last_prompt(self) -> str:
        return self.prompts[-1]


# Keep the real factory so tests can check how real models are configured.
_REAL_GET_LLM = LLMFactory.get_llm

# Patched before any test module imports agents/nodes (conftest loads first).
LLMFactory.get_llm = staticmethod(lambda *args, **kwargs: FakeLLM())


@pytest.fixture
def fake_llm() -> FakeLLM:
    """A fresh prompt-recording LLM for one test."""
    return FakeLLM()


@pytest.fixture
def real_get_llm():
    """The UNPATCHED LLMFactory.get_llm (builds real client objects; makes no network call)."""
    return _REAL_GET_LLM

@pytest.fixture
def client():
    """TestClient shared by all API tests.

    raise_server_exceptions=False: return the 500 response instead of
    re-raising unhandled errors inside the test.
    """
    return TestClient(app, raise_server_exceptions=False)