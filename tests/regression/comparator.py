from trace_to_eval.schemas.evaluation import EvaluationResult


def compare_evaluation_runs(
    baseline: list[EvaluationResult],
    current: list[EvaluationResult],
) -> dict:
    """Compare two evaluation runs and identify regressions."""

    baseline_by_case = {result.case_id: result for result in baseline}
    current_by_case = {result.case_id: result for result in current}

    baseline_ids = set(baseline_by_case)
    current_ids = set(current_by_case)
    shared_ids = baseline_ids & current_ids

    regressions = []
    improvements = []
    unchanged = []

    for case_id in sorted(shared_ids):
        baseline_result = baseline_by_case[case_id]
        current_result = current_by_case[case_id]

        if baseline_result.passed and not current_result.passed:
            regressions.append(
                {
                    "case_id": case_id,
                    "baseline_score": baseline_result.score,
                    "current_score": current_result.score,
                    "baseline_output": baseline_result.actual_output,
                    "current_output": current_result.actual_output,
                }
            )

        elif not baseline_result.passed and current_result.passed:
            improvements.append(
                {
                    "case_id": case_id,
                    "baseline_score": baseline_result.score,
                    "current_score": current_result.score,
                }
            )

        else:
            unchanged.append(case_id)

    baseline_pass_rate = (
        sum(result.passed for result in baseline) / len(baseline) if baseline else 0.0
    )
    current_pass_rate = (
        sum(result.passed for result in current) / len(current) if current else 0.0
    )

    baseline_average_score = (
        sum(result.score for result in baseline) / len(baseline) if baseline else 0.0
    )
    current_average_score = (
        sum(result.score for result in current) / len(current) if current else 0.0
    )

    return {
        "baseline_total": len(baseline),
        "current_total": len(current),
        "compared_cases": len(shared_ids),
        "new_cases": sorted(current_ids - baseline_ids),
        "removed_cases": sorted(baseline_ids - current_ids),
        "regression_count": len(regressions),
        "improvement_count": len(improvements),
        "unchanged_count": len(unchanged),
        "regressions": regressions,
        "improvements": improvements,
        "baseline_pass_rate": baseline_pass_rate,
        "current_pass_rate": current_pass_rate,
        "pass_rate_change": current_pass_rate - baseline_pass_rate,
        "baseline_average_score": baseline_average_score,
        "current_average_score": current_average_score,
        "average_score_change": (current_average_score - baseline_average_score),
    }
