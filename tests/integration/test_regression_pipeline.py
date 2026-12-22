
from trace_to_eval.regression.comparator import (
    compare_evaluation_runs,
)
from trace_to_eval.regression.quality_gate import (
    evaluate_quality_gate,
)
from trace_to_eval.schemas.evaluation import EvaluationResult


def make_result(
    case_id: str,
    actual_output: str,
    passed: bool = True,
    score: float = 1.0,
) -> EvaluationResult:
    """Build a deterministic evaluation result for testing."""

    return EvaluationResult(
        case_id=case_id,
        actual_output=actual_output,
        passed=passed,
        score=score,
        expected_output="Expected correct output.",
        feedback="Deterministic integration-test result.",
        expected_tools=[],
        actual_tools=[],
    )


def test_regression_pipeline_detects_and_blocks_regression():
    """Verify that a pass-to-fail regression blocks the quality gate."""

    baseline = [
        make_result(
            case_id="case-001",
            actual_output="The answer is 20.",
        ),
        make_result(
            case_id="case-002",
            actual_output="The answer is 6.",
        ),
        make_result(
            case_id="case-003",
            actual_output="The answer is 56.",
        ),
    ]

    current = [
        make_result(
            case_id="case-001",
            actual_output="The answer is 21.",
            passed=False,
            score=0.0,
        ),
        make_result(
            case_id="case-002",
            actual_output="The answer is 6.",
        ),
        make_result(
            case_id="case-003",
            actual_output="The answer is 56.",
        ),
    ]

    # Step 1: Compare the current run against the baseline.
    comparison = compare_evaluation_runs(
        baseline=baseline,
        current=current,
    )

    assert comparison["compared_cases"] == 3
    assert comparison["regression_count"] == 1
    assert comparison["improvement_count"] == 0
    assert comparison["unchanged_count"] == 2

    assert comparison["regressions"][0]["case_id"] == "case-001"
    assert (
        comparison["regressions"][0]["baseline_output"]
        == "The answer is 20."
    )
    assert (
        comparison["regressions"][0]["current_output"]
        == "The answer is 21."
    )

    # Step 2: Evaluate the quality gate using the comparison.
    # The 0.60 thresholds ensure the regression check is the
    # only reason this gate should fail.
    gate = evaluate_quality_gate(
        current_results=current,
        comparison=comparison,
        min_pass_rate=0.60,
        min_average_score=0.60,
        max_regressions=0,
    )

    # Step 3: Confirm the gate blocks the regression.
    assert gate.passed is False
    assert gate.total_cases == 3
    assert gate.regression_count == 1

    checks = {
        check.name: check.passed
        for check in gate.checks
    }

    assert checks["non_empty_dataset"] is True
    assert checks["minimum_pass_rate"] is True
    assert checks["minimum_average_score"] is True
    assert checks["maximum_regressions"] is False

    assert any(
        "Regression count 1 exceeds" in reason
        for reason in gate.failure_reasons
    )
