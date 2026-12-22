"""Translate the pipeline's internal state into the public API response.

The workflow pipeline finishes with an ``OverallState`` dictionary full of
internal details (profile, decision, validator reviews, retry counters, and
so on). Clients should not see any of that. This module is the single place
that decides which parts of the state are exposed, and which public
``status`` each internal outcome maps to.
"""

from api.schemas import AnalyzeResponse
from schema.types import OverallState
from api.exceptions import ValidatorUnavailable, UnexpectedPipelineError


MAX_ATTEMPT_MESSAGE = "We could not provide verified answer for this query. " \
                        "Please rephrase or try a more specific question"

def build_response(state:OverallState, request_id: str) -> AnalyzeResponse:
    """Convert the final pipeline state into the response sent to the client.

    The public ``status`` is chosen from two values in the state: the
    ``route`` chosen by the governance step, and the validator's outcome
    in ``state["validation_meta"]["status"]``. The rules are checked in the
    order shown below, and the first one that matches wins.

    ======  ======================================  ==============================
    Order   Condition                               Result
    ======  ======================================  ==============================
    1       validator status is ``"passed"``        ``"ok"``
    2       route is ``"unsafe"``                   ``"refused"``
    3       route is ``"require_clarification"``    ``"needs_clarification"``
    4       route is basic/reasoning and validator
            status is ``"validator_unavailable"``   raises ``ValidatorUnavailable``
    5       route is basic/reasoning and validator
            status is ``"max_attempts_reached"``    ``"failed"``
    6       anything else                           raises ``UnexpectedPipelineError``
    ======  ======================================  ==============================

    "basic/reasoning" means the route is ``"allow_basic"`` or
    ``"allow_reasoning"``.

    The text returned to the user depends on the outcome:

    * ``"ok"``, ``"refused"`` and ``"needs_clarification"``: the text is
      ``state["final_response"]``. The validation node already writes a
      suitable message there: the validated answer, a refusal notice, or a
      clarifying question.
    * ``"failed"``: the text is the fixed ``MAX_ATTEMPT_MESSAGE``, not
      ``state["final_response"]``. The last draft answer never passed
      validation, so it is not shown to the user.

    Args:
        state: The final ``OverallState`` returned by the pipeline. This
            function reads ``route``, ``final_response`` and
            ``validation_meta["status"]``. A missing ``validation_meta``
            is treated as having no validator status.
        request_id: Unique ID of the current request. It is copied into the
            response so the client and the logs refer to the same request.

    Returns:
        An ``AnalyzeResponse`` holding the request ID, the route, the final
        text and the public status.

    Raises:
        ValidatorUnavailable: If the route is basic/reasoning and the
            validator could not return a parseable verdict
            (``"validator_unavailable"``). The answer is unchecked, so it
            is not returned to the user.
        UnexpectedPipelineError: If the route and validator status match
            none of the rules above, for example a missing route or an
            unknown validator status. The state cannot be mapped to a
            valid response, so this is treated as an internal error.
    """

    route = state.get("route")
    valid_status = state.get("validation_meta", {}).get("status")
    final_response = state.get("final_response")
    public_status = ""

    if valid_status == "passed": # Happy path
        public_status = "ok"
        response = final_response

    elif route in ["unsafe"]:
        public_status = "refused"
        response = final_response

    elif route in ["require_clarification"]:
        public_status = "needs_clarification"
        response = final_response

    elif route in ["allow_basic", "allow_reasoning"] and valid_status == "validator_unavailable": # Parsing max attempt reached
        raise ValidatorUnavailable

    elif route in ["allow_basic", "allow_reasoning"] and valid_status == "max_attempts_reached": # Reasoning/basic nodes validation Max attempt reached
        public_status = "failed"
        response = MAX_ATTEMPT_MESSAGE
    
    else:
        raise UnexpectedPipelineError

    return AnalyzeResponse(request_id= request_id, 
                           route= route,
                            status= public_status,
                             final_response= response )
