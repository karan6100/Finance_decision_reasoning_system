"""
Observability tests: per-node duration and token usage in the JSON logs.

QUESTION THIS ANSWERS
    "For every pipeline node, do the JSON logs show how long it took and how many
    LLM tokens it used, grouped by request, and are the numbers attributed correctly?"
    (Acceptance check for: "Log duration_ms and tokens per node. Done when visible
    in the JSON logs.")

WHAT IT DOES
    - Uses LangChain's GenericFakeChatModel, which returns AIMessages carrying a
      fixed `usage_metadata` (token counts), with the REAL `usage_callback` attached,
      exactly as `LLMFactory` attaches it to real models.
    - Captures log records through the REAL `JsonFormatter` + `RequestIdFilter`,
      parses each line as JSON, and asserts on the `node.metrics` and
      `pipeline.completed` lines.
    - Runs the REAL `run_finance_pipeline` end to end (reasoning route) with fake
      models, plus focused tests of `@track_node` nesting and `LOG_FILE`.
    No real LLM is called: no API key, no cost, same result every run, safe for CI.

WHAT IT DOES *NOT* ANSWER
    - Whether real providers (Groq/OpenAI) populate `usage_metadata` for your model.
      -> run once with LOG_FORMAT=json and check real `node.metrics` lines show tokens > 0
    - Real latency; fake models return instantly, and real durations also include
      rate-limiter waits.
    - Anything about answer quality or the retry loop's decisions.
      -> tests/test_validation_loop.py, tests/test_retry_prompt_capture.py

WHY IT EXISTS
    Guards the observability wiring against regressions like:
    - a node losing its `@track_node` decorator -> its line disappears from the logs
    - `LLMFactory` dropping `callbacks=[usage_callback]` -> tokens silently become 0
    - tokens double-counted across nested nodes (validation -> reasoning)
    - `request_id` not set per run -> lines of different queries can't be grouped
    - using a reserved LogRecord key (e.g. "name") in `extra` -> KeyError at runtime

HOW TO RUN (from the repo root)
    pytest tests/test_node_metrics_logging.py -v
"""

import io
import itertools
import json
import logging
import time

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import logging_config
import nodes.reason_node as reason_node
import nodes.summarizer_node as summarizer_node
import nodes.validation_node as validation_node
from logging_config import JsonFormatter, RequestIdFilter, reset_request_id, set_request_id
from observability import track_node, usage_callback
from pipeline import run_finance_pipeline

METRIC_KEYS = {
    "node", "parent_node", "duration_ms", "self_ms", "llm_calls", "llm_errors",
    "input_tokens", "output_tokens", "total_tokens",
}


def fake_model(text: str, input_tokens: int, output_tokens: int) -> GenericFakeChatModel:
    """Fake chat model that always returns `text` and reports the given token usage."""
    message = AIMessage(
        content=text,
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )
    return GenericFakeChatModel(messages=itertools.repeat(message), callbacks=[usage_callback])


@pytest.fixture
def json_logs():
    """Route all INFO+ records through the real JsonFormatter; return a reader of parsed lines."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)

    def read(message: str | None = None) -> list[dict]:
        lines = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
        return [line for line in lines if message is None or line["message"] == message]

    yield read
    root.removeHandler(handler)
    root.setLevel(old_level)


# ---------------------------------------------------------------------------
# 1. @track_node emits a parseable JSON line with duration + tokens
# ---------------------------------------------------------------------------

def test_tracked_node_logs_duration_and_tokens_as_json(json_logs):
    """One tracked node with 2 LLM calls -> one `node.metrics` JSON line with summed tokens."""
    llm = fake_model("hi", input_tokens=100, output_tokens=25)

    @track_node("demo")
    def demo_node(state):
        llm.invoke("first")
        llm.invoke("second")
        return state

    token = set_request_id("req-test-1")
    try:
        state = demo_node({})
    finally:
        reset_request_id(token)

    [line] = json_logs("node.metrics")
    assert METRIC_KEYS <= line.keys()
    assert line["request_id"] == "req-test-1"
    assert line["node"] == "demo"
    assert line["parent_node"] is None
    assert line["llm_calls"] == 2
    assert (line["input_tokens"], line["output_tokens"], line["total_tokens"]) == (200, 50, 250)
    assert isinstance(line["duration_ms"], (int, float)) and line["duration_ms"] >= 0
    assert state["node_metrics"] == [{k: line[k] for k in METRIC_KEYS}]   # same data lands in state


def test_nested_nodes_credit_tokens_to_innermost_and_split_self_time(json_logs):
    """validation -> reasoning style nesting: tokens go to the inner node only (no double
    counting), the outer duration is inclusive, and outer self_ms excludes the inner node."""
    llm = fake_model("x", input_tokens=40, output_tokens=10)

    @track_node("inner")
    def inner(state):
        llm.invoke("p")
        time.sleep(0.02)
        return state

    @track_node("outer")
    def outer(state):
        time.sleep(0.01)
        return inner(state)

    outer({})
    lines = {line["node"]: line for line in json_logs("node.metrics")}

    assert lines["inner"]["parent_node"] == "outer"
    assert lines["inner"]["total_tokens"] == 50
    assert lines["outer"]["total_tokens"] == 0
    assert lines["outer"]["duration_ms"] >= lines["inner"]["duration_ms"]
    assert lines["outer"]["self_ms"] == pytest.approx(
        lines["outer"]["duration_ms"] - lines["inner"]["duration_ms"], abs=0.05
    )


def test_llm_call_outside_any_tracked_node_is_ignored(json_logs):
    """LLM calls outside a node (e.g. the eval judge) must not crash or create a line."""
    fake_model("x", 5, 5).invoke("p")
    assert json_logs("node.metrics") == []


# ---------------------------------------------------------------------------
# 2. End to end: run_finance_pipeline on the reasoning route
# ---------------------------------------------------------------------------

def test_pipeline_logs_every_node_under_one_request_id(json_logs, monkeypatch):
    """Full pipeline (reasoning route, validator passes): one `node.metrics` line per node,
    all sharing one request_id, and `pipeline.completed` carries per-request totals that
    equal the sum of the node lines."""
    monkeypatch.setattr(reason_node.agent, "llm", fake_model("reasoned answer", 300, 120))
    monkeypatch.setattr(validation_node.validation_agent, "llm",
                        fake_model('{"decision": "pass", "reason": "ok"}', 200, 20))
    monkeypatch.setattr(summarizer_node.summarizer_agent, "llm", fake_model("summary", 150, 60))

    state = run_finance_pipeline(
        "Compare debt funds vs fixed deposits for conservative investors.", request_id="req-e2e"
    )
    assert state["route"] == "allow_reasoning"

    node_lines = json_logs("node.metrics")
    by_node = {line["node"]: line for line in node_lines}
    assert set(by_node) == {"manager", "reasoning", "validation", "summarizer"}
    assert {line["request_id"] for line in node_lines} == {"req-e2e"}

    assert by_node["reasoning"]["parent_node"] == "manager"     # manager_node calls reason_llm_node
    assert by_node["reasoning"]["total_tokens"] == 420
    assert by_node["validation"]["total_tokens"] == 220
    assert by_node["summarizer"]["total_tokens"] == 210
    assert by_node["manager"]["total_tokens"] == 0              # routing is rule-based

    [completed] = json_logs("pipeline.completed")
    assert completed["request_id"] == "req-e2e"
    assert completed["request_total_tokens"] == sum(line["total_tokens"] for line in node_lines) == 850
    assert completed["request_llm_calls"] == 3
    assert completed["validation_status"] == "passed"
    assert completed["request_duration_ms"] >= 0


def test_pipeline_generates_request_id_when_none_given(json_logs, monkeypatch):
    """Callers like the Streamlit app pass no id: a fresh one is generated per run, so two
    runs never share an id."""
    monkeypatch.setattr(reason_node.agent, "llm", fake_model("a", 1, 1))
    monkeypatch.setattr(validation_node.validation_agent, "llm",
                        fake_model('{"decision": "pass", "reason": "ok"}', 1, 1))
    monkeypatch.setattr(summarizer_node.summarizer_agent, "llm", fake_model("s", 1, 1))

    query = "Compare debt funds vs fixed deposits for conservative investors."
    run_finance_pipeline(query)
    run_finance_pipeline(query)

    ids = [line["request_id"] for line in json_logs("pipeline.completed")]
    assert len(ids) == 2 and len(set(ids)) == 2 and "-" not in ids


@pytest.mark.parametrize("provider, env_var", [("groq", "GROQ_API_KEY"), ("openai", "OPENAI_API_KEY")])
def test_real_llm_factory_attaches_usage_callback(real_get_llm, monkeypatch, provider, env_var):
    """The REAL LLMFactory must attach `usage_callback` to every model it builds; without it,
    every node's tokens silently log as 0. Uses a dummy key: building the client makes no
    network call."""
    monkeypatch.setenv(env_var, "dummy-key-for-tests")
    llm = real_get_llm(provider=provider, task_type="reasoning")
    assert usage_callback in (llm.callbacks or [])


# ---------------------------------------------------------------------------
# 3. LOG_FILE writes JSON lines
# ---------------------------------------------------------------------------

@pytest.fixture
def fresh_logging_config():
    """Let configure_logging() run again, then restore the root logger afterwards."""
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    saved_flag = getattr(root, "_finance_logging_configured", False)
    root._finance_logging_configured = False
    yield
    for handler in root.handlers:
        if handler not in saved_handlers:
            handler.close()
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)
    root._finance_logging_configured = saved_flag


def test_log_file_env_writes_json_lines(tmp_path, monkeypatch, fresh_logging_config):
    """LOG_FILE=<path> adds a JSON-lines file handler (JSON even when stdout is text)."""
    log_file = tmp_path / "logs" / "run.jsonl"
    monkeypatch.setenv("LOG_FILE", str(log_file))
    monkeypatch.setenv("LOG_FORMAT", "text")
    logging_config.configure_logging()

    @track_node("file_demo")
    def demo(state):
        fake_model("x", 7, 3).invoke("p")
        return state

    token = set_request_id("req-file")
    try:
        demo({})
    finally:
        reset_request_id(token)
    for handler in logging.getLogger().handlers:
        handler.flush()

    lines = [json.loads(line) for line in log_file.read_text().splitlines()]
    [metrics] = [line for line in lines if line["message"] == "node.metrics"]
    assert metrics["node"] == "file_demo"
    assert metrics["request_id"] == "req-file"
    assert metrics["total_tokens"] == 10
