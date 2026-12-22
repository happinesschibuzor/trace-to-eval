
import pytest

from trace_to_eval.regression.quality_gate import (
    evaluate_quality_gate,
)
from trace_to_eval.schemas.evaluation import EvaluationResult


def make_result(
    case_id: str,
    passed: bool,
    score: float,
) -> EvaluationResult:
    return EvaluationResult(
        case_id=case_id,
        actual_output="Agent output",
        passed=passed,
        score=score,
        expected_output="Expected output",
        feedback="Test feedback",
    )


def test_quality_gate_passes_when_all_requirements_are_met():
    results = [
        make_result("case-1", True, 1.0),
        make_result("case-2", True, 0.9),
        make_result("case-3", True, 0.95),
    ]

    comparison = {
        "regression_count": 0,
    }

    result = evaluate_quality_gate(
        current_results=results,
        comparison=comparison,
        min_pass_rate=0.90,
        min_average_score=0.85,
        max_regressions=0,
    )

    assert result.passed is True
    assert result.total_cases == 3
    assert result.pass_rate == 1.0
    assert result.regression_count == 0
    assert result.failure_reasons == []


def test_quality_gate_fails_when_pass_rate_is_too_low():
    results = [
        make_result("case-1", True, 1.0),
        make_result("case-2", False, 0.5),
        make_result("case-3", False, 0.4),
    ]

    result = evaluate_quality_gate(
        current_results=results,
        min_pass_rate=0.90,
        min_average_score=0.50,
    )

    assert result.passed is False
    assert result.pass_rate == pytest.approx(1 / 3)
    assert any(
        "Pass rate" in reason
        for reason in result.failure_reasons
    )


def test_quality_gate_fails_when_average_score_is_too_low():
    results = [
        make_result("case-1", True, 0.5),
        make_result("case-2", True, 0.6),
    ]

    result = evaluate_quality_gate(
        current_results=results,
        min_pass_rate=0.90,
        min_average_score=0.85,
    )

    assert result.passed is False
    assert result.average_score == pytest.approx(0.55)
    assert any(
        "Average score" in reason
        for reason in result.failure_reasons
    )


def test_quality_gate_fails_when_regression_limit_is_exceeded():
    results = [
        make_result("case-1", True, 1.0),
        make_result("case-2", True, 0.9),
    ]

    comparison = {
        "regression_count": 2,
    }

    result = evaluate_quality_gate(
        current_results=results,
        comparison=comparison,
        max_regressions=0,
    )

    assert result.passed is False
    assert result.regression_count == 2
    assert any(
        "Regression count" in reason
        for reason in result.failure_reasons
    )


def test_quality_gate_allows_regressions_within_configured_limit():
    results = [
        make_result("case-1", True, 1.0),
        make_result("case-2", True, 0.9),
    ]

    comparison = {
        "regression_count": 1,
    }

    result = evaluate_quality_gate(
        current_results=results,
        comparison=comparison,
        max_regressions=1,
    )

    assert result.passed is True
    assert result.regression_count == 1


def test_quality_gate_skips_regression_check_without_baseline():
    results = [
        make_result("case-1", True, 1.0),
        make_result("case-2", True, 0.9),
    ]

    result = evaluate_quality_gate(
        current_results=results,
    )

    assert result.passed is True
    assert result.regression_count is None

    check_names = [
        check.name
        for check in result.checks
    ]

    assert "maximum_regressions" not in check_names


def test_quality_gate_fails_for_empty_dataset():
    result = evaluate_quality_gate(
        current_results=[],
    )

    assert result.passed is False
    assert result.total_cases == 0
    assert result.pass_rate == 0.0
    assert result.average_score == 0.0

    assert any(
        "dataset is empty" in reason
        for reason in result.failure_reasons
    )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1],
)
def test_quality_gate_rejects_invalid_pass_rate_threshold(
    threshold,
):
    with pytest.raises(ValueError):
        evaluate_quality_gate(
            current_results=[],
            min_pass_rate=threshold,
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1],
)
def test_quality_gate_rejects_invalid_average_score_threshold(
    threshold,
):
    with pytest.raises(ValueError):
        evaluate_quality_gate(
            current_results=[],
            min_average_score=threshold,
        )


def test_quality_gate_rejects_negative_regression_limit():
    with pytest.raises(ValueError):
        evaluate_quality_gate(
            current_results=[],
            max_regressions=-1,
        )


def test_quality_gate_rejects_invalid_regression_count():
    with pytest.raises(ValueError):
        evaluate_quality_gate(
            current_results=[
                make_result("case-1", True, 1.0),
            ],
            comparison={
                "regression_count": -1,
            },
        )
