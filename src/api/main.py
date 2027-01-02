"""HTTP entry point for the Finance Decision Reasoning API.

This module builds the FastAPI app and wires up:

* ``POST /analyze``, which runs the finance pipeline on a user query.
* A middleware that gives every request an id (``x-request-id``), so a
  client can quote it and we can find the matching log lines.
* Exception handlers that turn known failures (validator down, LLM provider
  down, pipeline bug) into a safe ``ErrorResponse`` with the right status
  code, without leaking internal details to the client.
"""

from fastapi import FastAPI, Request, status
import uuid
from api.mappings import build_response
from api.schemas import AnalyzeResponse, AnalyzeRequest, ErrorResponse
from pipeline import run_finance_pipeline
import re
from fastapi.responses import JSONResponse
from api.exceptions import UnexpectedPipelineError, ValidatorUnavailable
import logging
import groq, openai


logger = logging.getLogger(__name__)

# Accept a client-supplied request id only if it is short and plain:
# letters, digits, "-" or "_", 1 to 64 characters. Anything else (too long,
# spaces, newlines, quotes) could bloat or forge log lines, so we ignore it.
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


# Initializing FastAPI instance
app = FastAPI(title="Finance Decision Reasoning API")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", status_code= status.HTTP_200_OK)
async def health_check():

    return {"status": "ok", "version": "1.0.0"}

@app.post("/analyze", response_model= AnalyzeResponse)
def analyze(req: AnalyzeRequest, request: Request)-> AnalyzeResponse:
    """Run the finance reasoning pipeline on one user query.

    Declared with ``def`` (not ``async def``) so FastAPI runs it in a worker
    thread; the pipeline makes blocking LLM calls and must not block the
    event loop.

    Args:
        req: Validated request body holding the user's query.
        request: The raw request, used to read the id set by the middleware.

    Returns:
        The pipeline's final state mapped to the public response schema.

    Raises:
        ValidatorUnavailable, UnexpectedPipelineError, or a groq/openai
        error: not caught here; the exception handlers below turn them into
        error responses.
    """

    # request_id = uuid.uuid4().hex[:12]
    # The id was set by the add_request_id middleware, so the logs of the
    # pipeline and the response header share the same value.
    request_id = request.state.request_id
    state = run_finance_pipeline(req.query, request_id)

    # Keep the pipeline's internal state out of the API: map it to the schema.
    return build_response(state, request_id)


# ---------------------------------------------------------------------------
# Request id handling
# ---------------------------------------------------------------------------

def resolve_request_id(client_value: str | None) -> str:
    """Return the client's request id if it is safe, otherwise a new one.

    Args:
        client_value: Raw value of the X-Request-ID header, or None if absent.

    Returns:
        A request id that is safe to write into logs and response headers.
    """
    # fullmatch (not match) so the whole value must fit the pattern,
    # e.g. "abc\nFAKE LOG LINE" is rejected instead of accepted as "abc".
    if client_value and _REQUEST_ID_PATTERN.fullmatch(client_value):
        return client_value
    # 12 hex chars: short enough to read out, random enough not to collide.
    return uuid.uuid4().hex[:12]

@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Give every request an id and echo it back in the response.

    Runs before validation and the endpoint, so the id is available to the
    endpoint and to every exception handler through ``request.state``.

    Args:
        request: The incoming request.
        call_next: Passes the request on to the rest of the app.

    Returns:
        The app's response, with an ``x-request-id`` header added.
    """

    #  a) reuse the client's id if it sent one, otherwise make a new one
    request_id = resolve_request_id(request.headers.get("x-request-id"))

    # b) store it where the endpoint AND the exception handlers can read it
    request.state.request_id = request_id

    # c) hand over to the rest of the app (validation → /analyze → handlers)
    response = await call_next(request)

    # d) echo it back so the client can quote it
    # Note: an error that reaches the catch-all Exception handler skips this
    # line (Starlette handles it outside this middleware), which is why
    # global_exception_handler sets the header itself.
    response.headers["x-request-id"] = request_id
    return response


# ---------------------------------------------------------------------------
# Exception handlers
#
# Each handler logs the real error with the request id (for us) and returns
# a generic ErrorResponse (for the client), so stack traces and provider
# details never reach the caller.
# ---------------------------------------------------------------------------

@app.exception_handler(ValidatorUnavailable)
def validator_unavailable_handler(request: Request, exc: ValidatorUnavailable):
    """Return 503 when the answer validator cannot be reached.

    503 (not 500) tells the client the failure is temporary and a retry
    may succeed.

    Args:
        request: The request that failed.
        exc: The ValidatorUnavailable raised by the pipeline.

    Returns:
        A 503 JSON ErrorResponse carrying the request id.
    """

    body = ErrorResponse(request_id = request.state.request_id,
                         message = "We couldn't verify an answer right now. Please try again shortly."
                         )
    # No exc_info: this is an expected outage, a stack trace adds no value.
    logger.error("Validator_unavailable", extra= {"request_id": request.state.request_id })
    return JSONResponse(status_code = 503, content= body.model_dump()) # model_dump() is the Pydantic v2 way to convert a model into a dict that JSONResponse can send.


@app.exception_handler(UnexpectedPipelineError)
def unexpected_pipeline_error(request: Request, exc: UnexpectedPipelineError):
    """Return 500 when the pipeline fails in a way it did not plan for.

    Args:
        request: The request that failed.
        exc: The UnexpectedPipelineError raised by the pipeline.

    Returns:
        A 500 JSON ErrorResponse carrying the request id.
    """

    body = ErrorResponse(
        request_id = request.state.request_id,
        message = "An internal error occurred while processing your request"
    )

    # exc_info logs the full stack trace, needed to debug an unexpected bug.
    logger.error("unexpected_pipeline_error", exc_info= exc, extra= {"request_id": request.state.request_id })
    return JSONResponse(status_code = 500, content= body.model_dump()) # model_dump() is the Pydantic v2 way to convert a model into a dict that JSONResponse can send.



def llm_unavailable_handler(request: Request, exc: Exception):
    """Return 503 when an LLM provider (Groq or OpenAI) cannot answer.

    Covers rate limits, timeouts and connection errors. If the provider sent
    a sane ``Retry-After`` header, it is passed on so the client knows how
    long to wait. Registered for each provider error class in the loop below.

    Args:
        request: The request that failed.
        exc: A groq or openai RateLimitError, APITimeoutError or
            APIConnectionError.

    Returns:
        A 503 JSON ErrorResponse carrying the request id, with a
        ``Retry-After`` header when one is available.
    """

    # Only errors that got an HTTP reply (e.g. RateLimitError) carry a
    # `response`; timeouts and connection errors do not, hence getattr.
    provider_response = getattr(exc, "response", None)
    retry_after = provider_response.headers.get("retry-after") if provider_response is not None else None

    # Forward Retry-After only if it is a plain number of seconds, at most an
    # hour; ignore HTTP-date values and anything that looks wrong.
    headers = {}
    if retry_after and retry_after.isdigit() and int(retry_after) <= 3600:
        headers["Retry-After"] = retry_after

    body = ErrorResponse(
        request_id = request.state.request_id,
        message= "We couldn't reach the LLMs for answer right now. Please try again later."
    )
    logger.error("llm_unavailable_error", exc_info = exc, extra= {"request_id": request.state.request_id} )

    return JSONResponse(status_code= 503, content = body.model_dump(), headers=headers)

# Register the same handler for every "provider is temporarily unavailable"
# error from both SDKs. Other provider errors (e.g. bad API key) are not
# listed on purpose: retrying will not fix them, so they end as a 500.
for exc_cls in (groq.RateLimitError, groq.APITimeoutError, groq.APIConnectionError,
                openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError):

     app.add_exception_handler(exc_cls, llm_unavailable_handler)


# Catch-all Exceptions
@app.exception_handler(Exception)
def global_exception_handler(request: Request, exc: Exception):
    """Return 500 for any error that no other handler caught.

    Starlette runs this handler outside the ``add_request_id`` middleware,
    so the id may be missing and the middleware will not add the response
    header; both are handled here.

    Args:
        request: The request that failed.
        exc: The uncaught exception.

    Returns:
        A 500 JSON ErrorResponse with an ``x-request-id`` header.
    """

    # Retrieve the ID safely from request.state
    # (it is absent if the failure happened before the middleware set it).
    request_id = getattr(request.state, "request_id",  None) or resolve_request_id(None)

    body = ErrorResponse(
        request_id= request_id,
        message= "An unexpected error occurred. Please try again later."
    )
    logger.error("global_exception_error", exc_info = exc, extra= {"request_id": request_id})

    # Set the header here: the middleware's step (d) does not run for this path.
    return JSONResponse(status_code = 500,
                        content= body.model_dump(),
                        headers = {"x-request-id": request_id}
                        )
