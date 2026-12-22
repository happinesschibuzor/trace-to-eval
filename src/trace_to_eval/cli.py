
import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from trace_to_eval.agent.agent import TraceableAgent
from trace_to_eval.config import get_settings
from trace_to_eval.evaluation.runner import EvaluationRunner
from trace_to_eval.regression.comparator import compare_evaluation_runs
from trace_to_eval.regression.quality_gate import evaluate_quality_gate
from trace_to_eval.schemas.evaluation import EvaluationCase, EvaluationResult
from trace_to_eval.storage.evaluation_store import SQLiteEvaluationStore

logger = logging.getLogger("trace_to_eval.cli")


def load_cases(path: Path) -> list[EvaluationCase]:
    """Load and validate evaluation cases from a JSON file."""

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(data, dict):
        data = data.get("cases")

    if not isinstance(data, list):
        raise TypeError(
            "Dataset must be a JSON list or an object containing 'cases'."
        )

    if not data:
        raise ValueError("Evaluation dataset cannot be empty.")

    cases = [EvaluationCase.model_validate(item) for item in data]

    case_ids = [case.case_id for case in cases]

    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Dataset contains duplicate case_id values.")

    return cases


def load_baseline(path: Path) -> list[EvaluationResult]:
    """Load previously reviewed evaluation results."""

    if not path.is_file():
        raise FileNotFoundError(f"Baseline not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(data, dict):
        data = data.get("results")

    if not isinstance(data, list) or not data:
        raise ValueError(
            "Baseline must be a non-empty JSON list of evaluation results."
        )

    results = [
        EvaluationResult.model_validate(item)
        for item in data
    ]

    case_ids = [result.case_id for result in results]

    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Baseline contains duplicate case_id values.")

    return results


def validate_baseline_coverage(
    baseline: list[EvaluationResult],
    cases: list[EvaluationCase],
) -> None:
    """Ensure every approved baseline case remains in the dataset."""

    baseline_ids = {result.case_id for result in baseline}
    current_ids = {case.case_id for case in cases}

    missing_ids = sorted(baseline_ids - current_ids)

    if missing_ids:
        missing = ", ".join(missing_ids)

        raise ValueError(
            "Baseline and dataset have no matching case_id coverage "
            "for all approved cases; "
            f"dataset is missing baseline case IDs: {missing}"
        )


def save_results(
    results: list[EvaluationResult],
    path: Path,
) -> None:
    """Save evaluation results as a reusable JSON baseline."""

    path.parent.mkdir(parents=True, exist_ok=True)

    payload = [
        result.model_dump(mode="json")
        for result in results
    ]

    path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trace-to-eval",
        description="Evaluate AI agent behavior and enforce quality gates.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Run an evaluation dataset and enforce the quality gate.",
    )

    evaluate_parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to the golden evaluation dataset JSON file.",
    )

    evaluate_parser.add_argument(
        "--baseline",
        type=Path,
        help="Path to previously saved evaluation results.",
    )

    evaluate_parser.add_argument(
        "--results-output",
        type=Path,
        default=Path("artifacts/latest-results.json"),
        help="Where to save the current evaluation results.",
    )

    evaluate_parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/evaluations.db"),
        help="SQLite database used to persist evaluation history.",
    )

    evaluate_parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=0.90,
        help="Minimum acceptable pass rate.",
    )

    evaluate_parser.add_argument(
        "--min-average-score",
        type=float,
        default=0.85,
        help="Minimum acceptable average score.",
    )

    evaluate_parser.add_argument(
        "--max-regressions",
        type=int,
        default=0,
        help="Maximum permitted baseline regressions.",
    )

    return parser


def print_report(
    results: list[EvaluationResult],
    gate: Any,
    comparison: dict[str, Any] | None,
) -> None:
    """Print evaluation metrics and quality-gate results."""

    print("\n" + "=" * 55)
    print("TRACE-TO-EVAL QUALITY REPORT")
    print("=" * 55)

    print(f"Total cases:       {gate.total_cases}")
    print(f"Passed cases:      {sum(r.passed for r in results)}")
    print(f"Failed cases:      {sum(not r.passed for r in results)}")
    print(f"Pass rate:         {gate.pass_rate:.2%}")
    print(f"Average score:     {gate.average_score:.3f}")

    if comparison is not None:
        print(f"Compared cases:    {comparison.get('compared_cases', 0)}")
        print(f"Regressions:       {comparison.get('regression_count', 0)}")
        print(f"Improvements:      {comparison.get('improvement_count', 0)}")
        print(f"New cases:         {len(comparison.get('new_cases', []))}")
        print(f"Removed cases:     {len(comparison.get('removed_cases', []))}")

    print("\nQuality checks:")

    for check in gate.checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}: {check.message}")

    print("\n" + "=" * 55)

    if gate.passed:
        print("QUALITY GATE: PASSED")
    else:
        print("QUALITY GATE: FAILED")

        for reason in gate.failure_reasons:
            print(f"- {reason}")

    print("=" * 55 + "\n")


async def run_evaluation(args: argparse.Namespace) -> int:
    """Execute the evaluation pipeline and enforce its quality gate."""

    settings = get_settings()

    if not settings.openai_api_key:
        print(
            "ERROR: OPENAI_API_KEY is not configured. "
            "Add it to your local .env file or environment.",
            file=sys.stderr,
        )
        return 2

    cases = load_cases(args.dataset)

    baseline = (
        load_baseline(args.baseline)
        if args.baseline
        else None
    )

    if baseline is not None:
        validate_baseline_coverage(
            baseline=baseline,
            cases=cases,
        )

    print(f"Loaded {len(cases)} evaluation cases.")

    if baseline is not None:
        print(f"Loaded {len(baseline)} baseline results.")

    print("Starting agent evaluation...")

    agent = TraceableAgent()
    store = SQLiteEvaluationStore(args.database)

    runner = EvaluationRunner(
        agent=agent,
        evaluation_store=store,
    )

    results = await runner.run_dataset(cases)

    save_results(results, args.results_output)

    comparison = None

    if baseline is not None:
        comparison = compare_evaluation_runs(
            baseline=baseline,
            current=results,
        )

    gate = evaluate_quality_gate(
        current_results=results,
        comparison=comparison,
        min_pass_rate=args.min_pass_rate,
        min_average_score=args.min_average_score,
        max_regressions=args.max_regressions,
    )

    print_report(results, gate, comparison)

    print(f"Results saved to: {args.results_output}")

    return 0 if gate.passed else 1


def main() -> None:
    """CLI entry point."""

    parser = build_parser()
    args = parser.parse_args()

    if args.command != "evaluate":
        parser.print_help()
        raise SystemExit(2)

    try:
        exit_code = asyncio.run(run_evaluation(args))

    except (
        FileNotFoundError,
        ValueError,
        TypeError,
        ValidationError,
        json.JSONDecodeError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        exit_code = 2

    except Exception:
        logger.exception("Evaluation execution failed.")
        print(
            "ERROR: Evaluation execution failed. "
            "Check the logs for details.",
            file=sys.stderr,
        )
        exit_code = 2

    raise SystemExit(exit_code)
