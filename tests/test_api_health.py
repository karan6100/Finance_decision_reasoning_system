"""
Smoke test for the health endpoint (`GET /health` in `src/api/main.py`).

QUESTION THIS ANSWERS
    "Is the app up and answering, and does even the simplest request go through
    the request-id middleware?"

WHAT IT DOES
    Calls `/health` through the shared FastAPI `TestClient` (the `client` fixture
    in tests/conftest.py) and checks the status code, the body and the
    `x-request-id` header. The endpoint does not touch the pipeline or any LLM:
    no API key, no network, same result every run.

WHY IT EXISTS
    Load balancers, Docker / Kubernetes probes and uptime checks call `/health`
    to decide whether the service is alive. This test catches:
    - the route being removed, renamed or changed from GET
    - a body that no longer contains {"status": "ok"}, which probes may check for
    - the request-id middleware no longer running on every response

WHAT IT DOES *NOT* ANSWER
    - Whether the pipeline or the LLM providers are reachable: `/health` is a
      liveness check only and never calls them.
    - What `/analyze` returns when they fail.     -> tests/test_api_errors.py
    - Which request ids are accepted or rejected. -> tests/test_request_id.py

HOW TO RUN (from the repo root)
    pytest tests/test_api_health.py -v
"""


def test_health_returns_ok(client):
    """WHY: if `/health` fails, probes mark the service as down and restart it or
    stop sending it traffic, even when `/analyze` would work.
    CHECKS: HTTP 200, `status` is "ok" in the JSON body, and the response carries
    an `x-request-id` header (so the middleware ran)."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "x-request-id" in response.headers
