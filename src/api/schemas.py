"""Request and response models for the HTTP API.

These Pydantic models define the public contract of the service: what a
client must send and what it gets back. They are deliberately separate from
the internal pipeline state (``schema.types.OverallState``), so internal
fields can change without breaking API clients.
"""

from typing import Literal, Annotated, Any
from dataclasses import dataclass
from pydantic import BaseModel, Field
from schema.types import Route


class AnalyzeRequest(BaseModel):
    """Body of a request asking the system to analyze a finance question.

    Pydantic validates the input automatically. A request that breaks the
    rules below is rejected with a validation error before it reaches the
    pipeline.

    Attributes:
        query: The user's question in plain text, for example
            "Is it a good idea to put 20% of my savings into index funds?".
            It must contain between 1 and 2000 characters. This stops empty
            requests and keeps the size of the text sent to the LLM bounded.
    """

    query: Annotated[str , Field(min_length=1, max_length=2000) ]

class AnalyzeResponse(BaseModel):
    """What the API returns for one analyzed query.

    Attributes:
        request_id: Unique ID generated for this request. It lets you match
            this response to the matching log lines and metrics.
        route: The routing decision the governance step made for the query.
            It is one of:

            - ``"allow_basic"``: a simple factual or educational question,
              answered directly.
            - ``"allow_reasoning"``: a question that needs deeper analysis,
              answered by the reasoning agent.
            - ``"require_clarification"``: the question is too vague, so
              the user is asked for more detail.
            - ``"unsafe"``: the question is not allowed, so it is refused.
        final_response: The text to show the user. Depending on ``status``
            this is the validated answer, a clarifying question, or a
            refusal / failure message.
        status: The outcome of the request, as seen by the client:

            - ``"ok"``: the answer was generated and passed validation.
            - ``"needs_clarification"``: the user must rephrase or add
              detail. ``final_response`` says what is missing.
            - ``"failed"``: no valid answer could be produced, for example
              because the validator ran out of attempts.
            - ``"refused"``: the system declined to answer the question.
    """

    request_id: str
    route: Route
    final_response: str
    status: Literal["ok", "needs_clarification", "failed", "refused"]


class ErrorResponse(BaseModel):

    request_id: str
    status: Literal[ "failed"] = "failed" 
    message: str
    