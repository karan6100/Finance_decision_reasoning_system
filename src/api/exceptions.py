"""Custom exceptions raised by the API layer.

The pipeline (a LangGraph workflow, see ``src/nodes/``) never raises these
itself. Instead it records what happened in the shared state, and the API
layer (``api/mappings.py``) inspects that state and raises one of these
exceptions when the run cannot be turned into a normal response. The web
framework can then map each exception to an appropriate HTTP error.
"""


class ValidatorUnavailable(Exception):
    """The validator could not produce a usable verdict, so the answer is unchecked.

    Every answer from the "basic" and "reasoning" paths is reviewed by an LLM
    validator before it is returned. That validator must reply in a specific
    structured format. If its reply cannot be parsed after the maximum number
    of retries, the validation node records ``validation_meta["status"] ==
    "validator_unavailable"``.

    ``api.mappings.build_response`` raises this exception in that case,
    because an answer that was never validated must not be shown to the user.
    This is a failure of the validator (a server-side problem), not a problem
    with the user's question or with the generated answer itself.

    Note:
        The class name contains a typo ("Unvavailable"). It is kept as-is
        because it is already imported under this name elsewhere.
    """


class UnexpectedPipelineError(Exception):
    """The pipeline finished without returning any final state.

    The graph is expected to always return a state dictionary, even when the
    query is refused or the validator fails. If the pipeline returns ``None``
    instead, something went wrong that the normal status handling does not
    cover, such as a crash inside a node or a broken graph edge. This
    exception marks that case so it can be reported as an internal server
    error rather than being treated as an empty answer.
    """
