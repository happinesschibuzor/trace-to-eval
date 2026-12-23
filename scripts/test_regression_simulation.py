
import json
from pathlib import Path

from trace_to_eval.regression.comparator import compare_evaluation_runs
from trace_to_eval.schemas.evaluation import EvaluationResult


BASELINE_PATH = Path("artifacts/golden-baseline.json")


def load_results(path: Path) -> list[EvaluationResult]:
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data.get("results", data) if isinstance(data, dict) else data
    return [EvaluationResult.model_validate(item) for item in results]


def main() -> None:
    baseline = load_results(BASELINE_PATH)

    print(f"Loaded baseline: {len(baseline)} cases")

    # Simulate a regression in the calculator addition case.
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

    print("\nREGRESSION SIMULATION")
    print("=" * 50)
    print(f"Baseline cases: {comparison['baseline_total']}")
    print(f"Current cases: {comparison['current_total']}")
    print(f"Regressions: {comparison['regression_count']}")
    print(f"Improvements: {comparison['improvement_count']}")
    print(f"Unchanged: {comparison['unchanged_count']}")
    print(f"Baseline pass rate: {comparison['baseline_pass_rate']:.2%}")
    print(f"Current pass rate: {comparison['current_pass_rate']:.2%}")
    print(f"Pass-rate change: {comparison['pass_rate_change']:.2%}")

    for regression in comparison["regressions"]:
        print("\nDetected regression:")
        print(f"Case: {regression['case_id']}")
        print(f"Baseline output: {regression['baseline_output']}")
        print(f"Current output: {regression['current_output']}")

    assert comparison["regression_count"] == 1
    assert comparison["unchanged_count"] == 5
    assert comparison["pass_rate_change"] < 0

    print("\nSUCCESS: The comparator detected the simulated regression.")


if __name__ == "__main__":
    main()
