
import json
from pathlib import Path

from trace_to_eval.regression.comparator import compare_evaluation_runs
from trace_to_eval.regression.quality_gate import evaluate_quality_gate
from trace_to_eval.schemas.evaluation import EvaluationResult


BASELINE_PATH = Path("artifacts/golden-baseline.json")


def load_results(path: Path) -> list[EvaluationResult]:
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data.get("results", data) if isinstance(data, dict) else data

    return [
        EvaluationResult.model_validate(item)
        for item in results
    ]


def main() -> None:
    baseline = load_results(BASELINE_PATH)

    # Simulate one previously passing case becoming incorrect.
    current = [
        result.model_copy(
            update={
                "passed": False,
                "score": 0.0,
                "actual_output": "12 plus 8 equals 21.",
                "feedback": "Simulated incorrect calculator output.",
            }
        )
        if result.case_id == "calculator-addition-001"
        else result.model_copy(deep=True)
        for result in baseline
    ]

    comparison = compare_evaluation_runs(baseline, current)

    quality_result = evaluate_quality_gate(
        current_results=current,
        comparison=comparison,
        min_pass_rate=0.90,
        min_average_score=0.85,
        max_regressions=0,
    )

    print("\nREGRESSION QUALITY GATE")
    print("=" * 55)
    print(f"Regression count: {quality_result.regression_count}")
    print(f"Pass rate: {quality_result.pass_rate:.2%}")
    print(f"Average score: {quality_result.average_score:.3f}")

    print("\nQuality checks:")

    for check in quality_result.checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}: {check.message}")

    print("\n" + "=" * 55)

    if quality_result.passed:
        print("QUALITY GATE: PASSED")
    else:
        print("QUALITY GATE: BLOCKED")
        for reason in quality_result.failure_reasons:
            print(f"- {reason}")

    # This experiment must detect and block the simulated regression.
    assert comparison["regression_count"] == 1
    assert quality_result.passed is False
    assert quality_result.regression_count == 1

    print("\nSUCCESS: The quality gate blocked the simulated regression.")


if __name__ == "__main__":
    main()
