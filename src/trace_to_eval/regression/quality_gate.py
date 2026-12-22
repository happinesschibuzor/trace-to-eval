
from typing import Any

from trace_to_eval.schemas.evaluation import (
    EvaluationResult,
    QualityGateCheck,
    QualityGateResult,
)


def evaluate_quality_gate(
    current_results: list[EvaluationResult],
    comparison: dict[str, Any] | None = None,
    min_pass_rate: float = 0.90,
    min_average_score: float = 0.85,
    max_regressions: int = 0,
) -> QualityGateResult:
    """
    Evaluate whether an agent meets the configured quality requirements.

    Args:
        current_results: Results from the current evaluation run.
        comparison: Output from compare_evaluation_runs().
        min_pass_rate: Minimum acceptable evaluation pass rate.
        min_average_score: Minimum acceptable average score.
        max_regressions: Maximum permitted baseline regressions.

    Returns:
        A structured QualityGateResult.

    Note:
        When no baseline comparison is supplied, the regression
        check is skipped. The other quality checks still apply.
    """

    if not 0.0 <= min_pass_rate <= 1.0:
        raise ValueError(
            "min_pass_rate must be between 0.0 and 1.0."
        )

    if not 0.0 <= min_average_score <= 1.0:
        raise ValueError(
            "min_average_score must be between 0.0 and 1.0."
        )

    if max_regressions < 0:
        raise ValueError(
            "max_regressions cannot be negative."
        )

    total_cases = len(current_results)

    if total_cases == 0:
        pass_rate = 0.0
        average_score = 0.0
    else:
        passed_cases = sum(
            1 for result in current_results if result.passed
        )

        pass_rate = passed_cases / total_cases

        average_score = sum(
            result.score for result in current_results
        ) / total_cases

    checks = []

    dataset_check = QualityGateCheck(
        name="non_empty_dataset",
        passed=total_cases > 0,
        actual_value=total_cases,
        required_value=1,
        message=(
            "Evaluation dataset contains cases."
            if total_cases > 0
            else "Evaluation dataset is empty."
        ),
    )
    checks.append(dataset_check)

    pass_rate_check = QualityGateCheck(
        name="minimum_pass_rate",
        passed=pass_rate >= min_pass_rate,
        actual_value=pass_rate,
        required_value=min_pass_rate,
        message=(
            f"Pass rate {pass_rate:.2%} meets the required "
            f"{min_pass_rate:.2%}."
            if pass_rate >= min_pass_rate
            else (
                f"Pass rate {pass_rate:.2%} is below the "
                f"required {min_pass_rate:.2%}."
            )
        ),
    )
    checks.append(pass_rate_check)

    average_score_check = QualityGateCheck(
        name="minimum_average_score",
        passed=average_score >= min_average_score,
        actual_value=average_score,
        required_value=min_average_score,
        message=(
            f"Average score {average_score:.3f} meets the "
            f"required {min_average_score:.3f}."
            if average_score >= min_average_score
            else (
                f"Average score {average_score:.3f} is below "
                f"the required {min_average_score:.3f}."
            )
        ),
    )
    checks.append(average_score_check)

    regression_count = None

    if comparison is not None:
        regression_count = comparison.get(
            "regression_count",
            0,
        )

        if (
            not isinstance(regression_count, int)
            or isinstance(regression_count, bool)
            or regression_count < 0
        ):
            raise ValueError(
                "comparison regression_count must be "
                "a non-negative integer."
            )

        regression_check = QualityGateCheck(
            name="maximum_regressions",
            passed=regression_count <= max_regressions,
            actual_value=regression_count,
            required_value=max_regressions,
            message=(
                f"Regression count {regression_count} is within "
                f"the allowed maximum of {max_regressions}."
                if regression_count <= max_regressions
                else (
                    f"Regression count {regression_count} exceeds "
                    f"the allowed maximum of {max_regressions}."
                )
            ),
        )
        checks.append(regression_check)

    failure_reasons = [
        check.message
        for check in checks
        if not check.passed
    ]

    return QualityGateResult(
        passed=all(check.passed for check in checks),
        total_cases=total_cases,
        pass_rate=pass_rate,
        average_score=average_score,
        regression_count=regression_count,
        checks=checks,
        failure_reasons=failure_reasons,
    )
