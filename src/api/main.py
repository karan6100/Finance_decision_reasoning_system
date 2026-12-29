from fastapi import FastAPI, Request
import uuid
from api.mappings import build_response
from api.schemas import AnalyzeResponse, AnalyzeRequest, ErrorResponse
from pipeline import run_finance_pipeline
import re
from fastapi.repsonses import JSONResponse
from api.exceptions import UnexpectedPipelineError, ValidatorUnavailable
import logging
import groq, openai


logger = logging.get_logger(__name__)

# Accept a client-supplied request id only if it is short and plain:
# letters, digits, "-" or "_", 1 to 64 characters. Anything else (too long,
# spaces, newlines, quotes) could bloat or forge log lines, so we ignore it.
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


# Initializing FastAPI instance
app = FastAPI(title="Finance Decision Reasoning API")

# 
@app.post("/analyze", response_model= AnalyzeResponse)
def analyze(req: AnalyzeRequest, request: Request)-> AnalyzeResponse:

    # request_id = uuid.uuid4().hex[:12]
    request_id = request.state.request_id
    state = run_finance_pipeline(req.query, request_id)

    return build_response(state, request_id)



def resolve_request_id(client_value: str | None) -> str:
    """Return the client's request id if it is safe, otherwise a new one.

    Args:
        client_value: Raw value of the X-Request-ID header, or None if absent.

    Returns:
        A request id that is safe to write into logs and response headers.
    """
    if client_value and _REQUEST_ID_PATTERN.fullmatch(client_value):
        return client_value
    return uuid.uuid4().hex[:12]

@app.middleware("http")
async def add_request_id(request: Request, call_next):

    #  a) reuse the client's id if it sent one, otherwise make a new one
    request_id = resolve_request_id(request.headers.get("x-request-id")) or uuid.uuid4().hex[:12]

    # b) store it where the endpoint AND the exception handlers can read it
    request.state.request_id = request_id

    # c) hand over to the rest of the app (validation → /analyze → handlers)
    response = await call_next(request)

    # d) echo it back so the client can quote it
    response.headers["x-request-id"] = request_id
    return response

@app.exception_handler(ValidatorUnavailable)
def validator_unavailable_handler(request: Request, exc: ValidatorUnavailable):

    body = ErrorResponse(request_id = request.state.request_id,
                         message = "We couldn't verify an answer right now. Please try again shortly."
                         )
    logger.error("Validator_unavailable", extra= {"request_id": request.state.request_id })
    return JSONResponse(status_code = 503, content= body.model_dump()) # model_dump() is the Pydantic v2 way to convert a model into a dict that JSONResponse can send.


@app.exception_handler(UnexpectedPipelineError)
def unexpected_pipeline_error(request: Request, exc: UnexpectedPipelineError):

    body = ErrorResponse(
        request_id = request.state.request_id,
        message = "An internal error occurred while processing your request"
    )

    logger.error("unexpected_pipeline_error", exc_info= exc, extra= {"request_id": request.state.request_id })
    return JSONResponse(status_code = 500, content= body.model_dump()) # model_dump() is the Pydantic v2 way to convert a model into a dict that JSONResponse can send.


for exc_cls in (groq.RateLimitError, groq.APITimeoutError, groq.APIConnectionError,
                openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError):

     app.add_exception_handler(exc_cls)