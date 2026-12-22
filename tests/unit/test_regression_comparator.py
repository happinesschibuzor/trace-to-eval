
from trace_to_eval.regression.comparator import compare_evaluation_runs
from trace_to_eval.schemas.evaluation import EvaluationResult


def make_result(
    case_id: str,
    passed: bool,
    score: float,
    actual_output: str = "actual",
) -> EvaluationResult:
    return EvaluationResult(
        case_id=case_id,
        actual_output=actual_output,
        passed=passed,
        score=score,
        expected_output="expected",
        feedback="Test feedback",
    )


def test_detects_regression():
    baseline = [
        make_result("case-1", True, 1.0),
        make_result("case-2", True, 1.0),
    ]
    current = [
        make_result("case-1", False, 0.5),
        make_result("case-2", True, 1.0),
    ]

    result = compare_evaluation_runs(baseline, current)

    assert result["regression_count"] == 1
    assert result["regressions"][0]["case_id"] == "case-1"
    assert result["pass_rate_change"] == -0.5


def test_detects_improvement():
    baseline = [
        make_result("case-1", False, 0.0),
    ]
    current = [
        make_result("case-1", True, 1.0),
    ]

    result = compare_evaluation_runs(baseline, current)

    assert result["improvement_count"] == 1
    assert result["regression_count"] == 0
    assert result["pass_rate_change"] == 1.0


def test_detects_unchanged_cases():
    baseline = [
        make_result("case-1", True, 1.0),
        make_result("case-2", False, 0.0),
    ]
    current = [
        make_result("case-1", True, 1.0),
        make_result("case-2", False, 0.0),
    ]

    result = compare_evaluation_runs(baseline, current)

    assert result["unchanged_count"] == 2
    assert result["regression_count"] == 0
    assert result["improvement_count"] == 0


def test_identifies_new_and_removed_cases():
    baseline = [
        make_result("case-1", True, 1.0),
        make_result("case-2", True, 1.0),
    ]
    current = [
        make_result("case-1", True, 1.0),
        make_result("case-3", True, 1.0),
    ]

    result = compare_evaluation_runs(baseline, current)

    assert result["new_cases"] == ["case-3"]
    assert result["removed_cases"] == ["case-2"]
    assert result["compared_cases"] == 1


def test_handles_empty_runs():
    result = compare_evaluation_runs([], [])

    assert result["baseline_total"] == 0
    assert result["current_total"] == 0
    assert result["regression_count"] == 0
    assert result["baseline_pass_rate"] == 0.0
    assert result["current_pass_rate"] == 0.0


def test_calculates_average_score_changes():
    baseline = [
        make_result("case-1", True, 1.0),
        make_result("case-2", False, 0.0),
    ]
    current = [
        make_result("case-1", True, 0.8),
        make_result("case-2", True, 1.0),
    ]

    result = compare_evaluation_runs(baseline, current)

    assert result["baseline_average_score"] == 0.5
    assert result["current_average_score"] == 0.9
    assert abs(result["average_score_change"] - 0.4) < 0.000001
