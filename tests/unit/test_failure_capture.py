from trace_to_eval.regression.failure_capture import (
    capture_agent_exception,
    capture_response_failure,
)
from trace_to_eval.schemas.agent import AgentResponse, ToolExecution


def test_capture_tool_failure():
    response = AgentResponse(
        answer="I could not complete the calculation.",
        tool_calls=[
            ToolExecution(
                tool_name="calculate",
                arguments={"operation": "divide", "a": 10, "b": 0},
                result='{"error": "Division by zero"}',
                success=False,
            )
        ],
        iterations=2,
        success=False,
    )

    failure = capture_response_failure(
        message="Divide 10 by 0",
        response=response,
        model="gpt-4o-mini",
    )

    assert failure is not None
    assert failure.failure_type == "tool_failure"
    assert failure.message == "Divide 10 by 0"
    assert len(failure.tool_calls) == 1
    assert failure.tool_calls[0].success is False
    assert failure.model == "gpt-4o-mini"


def test_capture_iteration_limit():
    response = AgentResponse(
        answer="Agent stopped because the maximum iteration limit was reached.",
        tool_calls=[],
        iterations=5,
        success=False,
    )

    failure = capture_response_failure(
        message="Find the employee leave policy",
        response=response,
    )

    assert failure is not None
    assert failure.failure_type == "iteration_limit"
    assert failure.iterations == 5


def test_capture_failed_tool_even_when_agent_recovers():
    response = AgentResponse(
        answer="I found the answer using another approach.",
        tool_calls=[
            ToolExecution(
                tool_name="search_knowledge_base",
                arguments={"query": "leave policy"},
                result='{"error": "Temporary search failure"}',
                success=False,
            )
        ],
        iterations=3,
        success=True,
    )

    failure = capture_response_failure(
        message="Find the leave policy",
        response=response,
    )

    assert failure is not None
    assert failure.failure_type == "tool_failure"
    assert failure.actual_output == response.answer


def test_successful_response_returns_none():
    response = AgentResponse(
        answer="The answer is 4.",
        tool_calls=[],
        iterations=1,
        success=True,
    )

    failure = capture_response_failure(
        message="What is 2 + 2?",
        response=response,
    )

    assert failure is None


def test_capture_agent_exception():
    exception = TimeoutError("OpenAI request timed out")

    failure = capture_agent_exception(
        message="What is 2 + 2?",
        exception=exception,
        model="gpt-4o-mini",
        session_id="session-123",
    )

    assert failure.failure_type == "agent_error"
    assert failure.error_message == "OpenAI request timed out"
    assert failure.metadata["exception_type"] == "TimeoutError"
    assert failure.model == "gpt-4o-mini"
    assert failure.session_id == "session-123"


def test_capture_agent_exception_preserves_exception_message():
    exception = ValueError("Invalid response")

    failure = capture_agent_exception(
        message="Calculate something",
        exception=exception,
    )

    assert failure.error_message == str(exception)
    assert failure.failure_type == "agent_error"
