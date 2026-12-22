
import pytest
from pydantic import ValidationError

from trace_to_eval.schemas.agent import ToolExecution
from trace_to_eval.schemas.failure import FailureRecord


def test_failure_record_creates_unique_id():
    first = FailureRecord(
        message="What is 2 + 2?",
        failure_type="iteration_limit",
        error_message="Maximum iterations reached",
    )

    second = FailureRecord(
        message="What is 2 + 2?",
        failure_type="iteration_limit",
        error_message="Maximum iterations reached",
    )

    assert first.failure_id != second.failure_id


def test_failure_record_sets_default_values():
    failure = FailureRecord(
        message="Calculate 2 + 2",
        failure_type="agent_error",
        error_message="Agent execution failed",
    )

    assert failure.tool_calls == []
    assert failure.metadata == {}
    assert failure.expected_output is None
    assert failure.actual_output is None
    assert failure.trace_id is None
    assert failure.observation_id is None


def test_failure_record_stores_agent_details():
    tool_call = ToolExecution(
        tool_name="calculate",
        arguments={"operation": "divide", "a": 10, "b": 0},
        result='{"error": "Division by zero"}',
        success=False,
    )

    failure = FailureRecord(
        message="Divide 10 by 0",
        failure_type="tool_failure",
        error_message="Tool execution failed",
        actual_output="I could not complete the calculation.",
        tool_calls=[tool_call],
        iterations=2,
        model="gpt-4o-mini",
        session_id="session-123",
    )

    assert failure.message == "Divide 10 by 0"
    assert failure.failure_type == "tool_failure"
    assert failure.tool_calls[0].success is False
    assert failure.iterations == 2
    assert failure.model == "gpt-4o-mini"
    assert failure.session_id == "session-123"


def test_failure_record_supports_trace_metadata():
    failure = FailureRecord(
        message="Find employee leave policy",
        failure_type="agent_error",
        error_message="API request failed",
        trace_id="trace-123",
        observation_id="observation-456",
        metadata={"environment": "test"},
    )

    assert failure.trace_id == "trace-123"
    assert failure.observation_id == "observation-456"
    assert failure.metadata["environment"] == "test"


def test_failure_record_rejects_empty_message():
    with pytest.raises(ValidationError):
        FailureRecord(
            message="",
            failure_type="agent_error",
            error_message="Agent execution failed",
        )


def test_failure_record_serializes_to_json():
    failure = FailureRecord(
        message="What is 2 + 2?",
        failure_type="iteration_limit",
        error_message="Maximum iterations reached",
    )

    serialized = failure.model_dump_json()
    restored = FailureRecord.model_validate_json(serialized)

    assert restored.failure_id == failure.failure_id
    assert restored.message == failure.message
    assert restored.failure_type == failure.failure_type
