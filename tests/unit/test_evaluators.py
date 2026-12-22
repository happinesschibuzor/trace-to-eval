import pytest

from trace_to_eval.evaluation.evaluators import (
    evaluate_agent_response,
    normalize_output,
)
from trace_to_eval.schemas.agent import AgentResponse, ToolExecution
from trace_to_eval.schemas.evaluation import EvaluationCase


def create_case(
    expected_output="4",
    expected_tools=None,
):
    return EvaluationCase(
        name="Arithmetic test",
        input="What is 2 + 2?",
        expected_output=expected_output,
        expected_tools=expected_tools or [],
    )


def create_response(
    answer="4",
    success=True,
    tool_calls=None,
    iterations=1,
):
    return AgentResponse(
        answer=answer,
        success=success,
        tool_calls=tool_calls or [],
        iterations=iterations,
    )


def test_normalize_output():
    assert normalize_output("  HELLO   WORLD ") == "hello world"


def test_evaluation_passes_when_output_matches():
    case = create_case()
    response = create_response()

    result = evaluate_agent_response(case, response)

    assert result.passed is True
    assert result.score == 1.0
    assert "Output matched" in result.feedback


def test_evaluation_ignores_case_and_whitespace():
    case = create_case(expected_output="Hello World")
    response = create_response(answer="  hello   world ")

    result = evaluate_agent_response(case, response)

    assert result.passed is True
    assert result.score == 1.0


def test_evaluation_fails_when_output_does_not_match():
    case = create_case(expected_output="4")
    response = create_response(answer="5")

    result = evaluate_agent_response(case, response)

    assert result.passed is False
    assert result.score == 0.0
    assert "did not match" in result.feedback


def test_evaluation_passes_when_expected_tool_was_called():
    case = create_case(expected_tools=["calculator"])

    response = create_response(
        tool_calls=[
            ToolExecution(
                tool_name="calculator",
                arguments={"expression": "2 + 2"},
                result="4",
                success=True,
            )
        ]
    )

    result = evaluate_agent_response(case, response)

    assert result.passed is True
    assert result.score == 1.0
    assert result.actual_tools == ["calculator"]


def test_evaluation_fails_when_expected_tool_was_not_called():
    case = create_case(expected_tools=["calculator"])
    response = create_response()

    result = evaluate_agent_response(case, response)

    assert result.passed is False
    assert result.score == 0.5
    assert "calculator" in result.feedback


def test_failed_tool_does_not_count_as_successful_call():
    case = create_case(expected_tools=["calculator"])

    response = create_response(
        tool_calls=[
            ToolExecution(
                tool_name="calculator",
                arguments={"expression": "2 + 2"},
                result="Calculation failed",
                success=False,
            )
        ]
    )

    result = evaluate_agent_response(case, response)

    assert result.passed is False
    assert result.score == 0.5
    assert result.actual_tools == []


def test_evaluation_fails_when_agent_execution_is_unsuccessful():
    case = create_case()
    response = create_response(success=False)

    result = evaluate_agent_response(case, response)

    assert result.passed is False
    assert result.score == 1.0
    assert "unsuccessful" in result.feedback


def test_evaluation_checks_multiple_expected_tools():
    case = create_case(
        expected_tools=["calculator", "knowledge_base"]
    )

    response = create_response(
        tool_calls=[
            ToolExecution(
                tool_name="calculator",
                arguments={},
                result="4",
                success=True,
            )
        ]
    )

    result = evaluate_agent_response(case, response)

    assert result.passed is False
    assert result.score == 0.75
    assert "knowledge_base" in result.feedback


@pytest.mark.parametrize(
    ("expected_tools", "actual_tools", "expected_score"),
    [
        ([], [], 1.0),
        (["calculator"], ["calculator"], 1.0),
        (["calculator", "knowledge_base"], ["calculator"], 0.75),
        (["calculator", "knowledge_base"], [], 0.5),
    ],
)
def test_evaluation_score_calculation(
    expected_tools,
    actual_tools,
    expected_score,
):
    case = create_case(expected_tools=expected_tools)

    tool_calls = [
        ToolExecution(
            tool_name=tool,
            arguments={},
            result="Success",
            success=True,
        )
        for tool in actual_tools
    ]

    response = create_response(tool_calls=tool_calls)

    result = evaluate_agent_response(case, response)

    assert result.score == expected_score


def test_evaluation_passes_when_required_phrase_is_present():
    case = create_case(expected_output="The result is 20.")
    case.expected_output_contains = ["20"]

    response = create_response(
        answer="12 plus 8 equals 20."
    )

    result = evaluate_agent_response(case, response)

    assert result.passed is True
    assert result.score == 1.0
    assert "required output phrases were present" in result.feedback


def test_evaluation_matches_required_phrase_case_insensitively():
    case = create_case()
    case.expected_output_contains = ["Calculation Successful"]

    response = create_response(
        answer="CALCULATION SUCCESSFUL"
    )

    result = evaluate_agent_response(case, response)

    assert result.passed is True


def test_required_phrase_does_not_match_partial_word():
    case = create_case()
    case.expected_output_contains = ["20"]

    response = create_response(
        answer="The result is 120."
    )

    result = evaluate_agent_response(case, response)

    assert result.passed is False
    assert result.score == 0.0


def test_evaluation_fails_when_required_phrase_is_missing():
    case = create_case()
    case.expected_output_contains = ["20"]

    response = create_response(
        answer="The result is 21."
    )

    result = evaluate_agent_response(case, response)

    assert result.passed is False
    assert "Required output phrases missing" in result.feedback


def test_all_required_phrases_must_be_present():
    case = create_case()
    case.expected_output_contains = ["20", "correct"]

    response = create_response(
        answer="The result is 20."
    )

    result = evaluate_agent_response(case, response)

    assert result.passed is False
    assert "correct" in result.feedback


def test_required_phrases_and_expected_tools_are_independent():
    case = create_case()
    case.expected_output_contains = ["20"]
    case.expected_tools = ["calculate"]

    response = create_response(
        answer="12 plus 8 equals 20."
    )

    result = evaluate_agent_response(case, response)

    assert result.passed is False
    assert result.score == 0.5
    assert "calculate" in result.feedback


def test_required_phrases_pass_when_expected_tool_is_called():
    case = create_case()
    case.expected_output_contains = ["20"]
    case.expected_tools = ["calculate"]

    response = create_response(
        answer="12 plus 8 equals 20.",
        tool_calls=[
            ToolExecution(
                tool_name="calculate",
                arguments={"operation": "add", "a": 12, "b": 8},
                result="20",
                success=True,
            )
        ],
    )

    result = evaluate_agent_response(case, response)

    assert result.passed is True
    assert result.score == 1.0


def test_empty_required_phrase_does_not_match():
    case = create_case()
    case.expected_output_contains = [""]

    response = create_response(
        answer="The result is 20."
    )

    result = evaluate_agent_response(case, response)

    assert result.passed is False
