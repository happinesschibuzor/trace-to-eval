from datetime import datetime

import pytest
from pydantic import ValidationError

from trace_to_eval.schemas.evaluation import (
    EvaluationCase,
    EvaluationResult,
)


def test_evaluation_case_creates_valid_record():
    case = EvaluationCase(
        name="Basic arithmetic",
        input="What is 2 + 2?",
        expected_output="4",
        expected_tools=["calculator"],
    )

    assert case.name == "Basic arithmetic"
    assert case.input == "What is 2 + 2?"
    assert case.expected_output == "4"
    assert case.expected_tools == ["calculator"]
    assert case.case_id
    assert isinstance(case.created_at, datetime)


def test_evaluation_case_generates_unique_ids():
    first = EvaluationCase(
        name="First case",
        input="Question one",
        expected_output="Answer one",
    )
    second = EvaluationCase(
        name="Second case",
        input="Question two",
        expected_output="Answer two",
    )

    assert first.case_id != second.case_id


def test_evaluation_case_rejects_empty_expected_output():
    with pytest.raises(ValidationError):
        EvaluationCase(
            name="Invalid case",
            input="Question",
            expected_output="",
        )


def test_evaluation_result_creates_valid_record():
    result = EvaluationResult(
        case_id="case-123",
        actual_output="4",
        passed=True,
        score=1.0,
        expected_output="4",
        feedback="Output matched.",
        expected_tools=["calculator"],
        actual_tools=["calculator"],
        model="gpt-4o-mini",
        iterations=2,
    )

    assert result.case_id == "case-123"
    assert result.passed is True
    assert result.score == 1.0
    assert result.expected_tools == ["calculator"]
    assert result.actual_tools == ["calculator"]
    assert result.result_id
    assert isinstance(result.evaluated_at, datetime)


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_evaluation_result_rejects_invalid_score(score):
    with pytest.raises(ValidationError):
        EvaluationResult(
            case_id="case-123",
            actual_output="4",
            passed=False,
            score=score,
            expected_output="4",
            feedback="Invalid score.",
        )


def test_evaluation_result_generates_unique_ids():
    first = EvaluationResult(
        case_id="case-123",
        actual_output="4",
        passed=True,
        score=1.0,
        expected_output="4",
        feedback="Matched.",
    )
    second = EvaluationResult(
        case_id="case-123",
        actual_output="5",
        passed=False,
        score=0.0,
        expected_output="4",
        feedback="Did not match.",
    )

    assert first.result_id != second.result_id
