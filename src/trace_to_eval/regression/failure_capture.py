
from trace_to_eval.schemas.agent import AgentResponse
from trace_to_eval.schemas.failure import FailureRecord


def capture_response_failure(
    message: str,
    response: AgentResponse,
    model: str | None = None,
    session_id: str | None = None,
) -> FailureRecord | None:
    """Capture unsuccessful agent responses."""

    failed_tools = [
        tool_call
        for tool_call in response.tool_calls
        if not tool_call.success
    ]

    if not response.success and failed_tools:
        failure_type = "tool_failure"
        error_message = "One or more tool executions failed."

    elif not response.success:
        failure_type = "iteration_limit"
        error_message = (
            "Agent stopped without completing successfully."
        )

    elif failed_tools:
        failure_type = "tool_failure"
        error_message = (
            "Agent completed with one or more failed tool executions."
        )

    else:
        return None

    return FailureRecord(
        message=message,
        failure_type=failure_type,
        error_message=error_message,
        actual_output=response.answer,
        tool_calls=failed_tools,
        iterations=response.iterations,
        model=model,
        session_id=session_id,
    )


def capture_agent_exception(
    message: str,
    exception: Exception,
    model: str | None = None,
    session_id: str | None = None,
) -> FailureRecord:
    """Capture an exception raised during agent execution."""

    return FailureRecord(
        message=message,
        failure_type="agent_error",
        error_message=str(exception),
        model=model,
        session_id=session_id,
        metadata={
            "exception_type": type(exception).__name__,
        },
    )
