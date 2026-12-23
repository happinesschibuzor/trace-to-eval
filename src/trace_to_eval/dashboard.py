from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import streamlit as st

from trace_to_eval.regression.comparator import compare_evaluation_runs
from trace_to_eval.regression.quality_gate import evaluate_quality_gate
from trace_to_eval.schemas.evaluation import (
    EvaluationCase,
    EvaluationResult,
    EvaluationRun,
    LLMJudgeResult,
)
from trace_to_eval.schemas.failure import FailureRecord

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASES = {
    "Main": {
        "evaluations": PROJECT_ROOT / "data" / "evaluations.db",
        "failures": PROJECT_ROOT / "data" / "failures.db",
    },
    "Notebook": {
        "evaluations": PROJECT_ROOT / "data" / "notebook_evaluations.db",
        "failures": PROJECT_ROOT / "data" / "notebook_failures.db",
    },
}

BASELINE_CANDIDATES = [
    PROJECT_ROOT / "artifacts" / "golden-baseline.json",
    PROJECT_ROOT / "datasets" / "golden-baseline.json",
]


def read_rows(
    database_path: Path,
    query: str,
    parameters: tuple[Any, ...] = (),
) -> list[tuple]:
    """Read SQLite rows without creating or modifying the database."""

    if not database_path.exists():
        return []

    uri = f"file:{quote(database_path.resolve().as_posix(), safe='/:')}?mode=ro"

    try:
        with sqlite3.connect(uri, uri=True, timeout=5) as connection:
            return connection.execute(query, parameters).fetchall()
    except sqlite3.Error as exc:
        st.error(f"Could not read {database_path.name}: {exc}")
        return []


def table_exists(database_path: Path, table_name: str) -> bool:
    rows = read_rows(
        database_path,
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table' AND name = ?
        """,
        (table_name,),
    )
    return bool(rows)


def load_models(
    database_path: Path,
    query: str,
    model_class: Any,
    parameters: tuple[Any, ...] = (),
) -> list:
    """Load Pydantic models from JSON columns."""

    rows = read_rows(database_path, query, parameters)
    models = []

    for row in rows:
        try:
            models.append(model_class.model_validate_json(row[0]))
        except Exception as exc:
            st.warning(f"Skipped an invalid record in {database_path.name}: {exc}")

    return models


def load_cases(database_path: Path) -> list[EvaluationCase]:
    if not table_exists(database_path, "evaluation_cases"):
        return []

    return load_models(
        database_path,
        """
        SELECT case_json
        FROM evaluation_cases
        ORDER BY created_at DESC
        """,
        EvaluationCase,
    )


def load_results(
    database_path: Path,
    run_id: str | None = None,
) -> list[EvaluationResult]:
    if not table_exists(database_path, "evaluation_results"):
        return []

    if run_id:
        return load_models(
            database_path,
            """
            SELECT result_json
            FROM evaluation_results
            WHERE run_id = ?
            ORDER BY evaluated_at ASC
            """,
            EvaluationResult,
            (run_id,),
        )

    return load_models(
        database_path,
        """
        SELECT result_json
        FROM evaluation_results
        ORDER BY evaluated_at DESC
        """,
        EvaluationResult,
    )


def load_runs(database_path: Path) -> list[EvaluationRun]:
    if not table_exists(database_path, "evaluation_runs"):
        return []

    return load_models(
        database_path,
        """
        SELECT run_json
        FROM evaluation_runs
        ORDER BY created_at DESC
        """,
        EvaluationRun,
    )


def load_failures(database_path: Path) -> list[FailureRecord]:
    if not table_exists(database_path, "failures"):
        return []

    return load_models(
        database_path,
        """
        SELECT record_json
        FROM failures
        ORDER BY captured_at DESC
        """,
        FailureRecord,
    )


def load_judge_results(
    database_path: Path,
) -> list[LLMJudgeResult]:
    if not table_exists(database_path, "llm_judge_results"):
        return []

    return load_models(
        database_path,
        """
        SELECT result_json
        FROM llm_judge_results
        ORDER BY evaluated_at DESC
        """,
        LLMJudgeResult,
    )


def load_baseline(path: Path) -> list[EvaluationResult]:
    """Load an approved baseline without modifying it."""

    if not path.exists():
        return []

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))

        if isinstance(payload, dict):
            payload = payload.get("results", payload.get("baseline", []))

        if not isinstance(payload, list):
            st.warning("Baseline JSON must contain a list of results.")
            return []

        return [EvaluationResult.model_validate(item) for item in payload]

    except (OSError, json.JSONDecodeError, ValueError) as exc:
        st.error(f"Could not load baseline: {exc}")
        return []


def percentage(value: float) -> str:
    return f"{value:.1%}"


def result_dataframe(
    results: list[EvaluationResult],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Case ID": result.case_id,
                "Status": "PASS" if result.passed else "FAIL",
                "Score": result.score,
                "Model": result.model or "Unknown",
                "Expected tools": ", ".join(result.expected_tools),
                "Actual tools": ", ".join(result.actual_tools),
                "Iterations": result.iterations,
                "Evaluated at": result.evaluated_at.strftime("%Y-%m-%d %H:%M:%S"),
            }
            for result in results
        ]
    )


def render_overview(
    runs: list[EvaluationRun],
    results: list[EvaluationResult],
    failures: list[FailureRecord],
    judges: list[LLMJudgeResult],
) -> None:
    """Render historical statistics separately from latest-run metrics."""

    st.subheader("Project overview")

    total_runs = len(runs)
    total_results = len(results)

    historical_passed = sum(result.passed for result in results)
    historical_failed = total_results - historical_passed

    historical_pass_rate = historical_passed / total_results if total_results else 0.0

    historical_average_score = (
        sum(result.score for result in results) / total_results
        if total_results
        else 0.0
    )

    latest_run = runs[0] if runs else None

    columns = st.columns(5)
    columns[0].metric("Evaluation runs", total_runs)
    columns[1].metric("Evaluation results", total_results)
    columns[2].metric("Captured failures", len(failures))
    columns[3].metric(
        "Historical pass rate",
        percentage(historical_pass_rate),
    )
    columns[4].metric(
        "Historical average score",
        f"{historical_average_score:.3f}",
    )

    st.divider()

    if latest_run:
        st.markdown("#### Latest evaluation run")

        latest_columns = st.columns(4)
        latest_columns[0].metric("Cases", latest_run.total_cases)
        latest_columns[1].metric("Passed", latest_run.passed_cases)
        latest_columns[2].metric("Failed", latest_run.failed_cases)
        latest_columns[3].metric(
            "Pass rate",
            percentage(latest_run.pass_rate),
        )

        st.write(f"**Run ID:** `{latest_run.run_id}`")
        st.write("**Model:**", latest_run.model or "Unknown")
        st.write("**Average score:**", f"{latest_run.average_score:.3f}")
        st.write("**Created:**", latest_run.created_at.isoformat())
    else:
        st.info("No evaluation runs found.")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.markdown("#### Recent evaluation runs")

        if runs:
            frame = pd.DataFrame(
                [
                    {
                        "Run": run.run_id[:8],
                        "Model": run.model or "Unknown",
                        "Cases": run.total_cases,
                        "Pass rate": run.pass_rate,
                        "Average score": run.average_score,
                        "Date": run.created_at.strftime("%Y-%m-%d %H:%M"),
                    }
                    for run in runs[:10]
                ]
            )
            st.dataframe(
                frame,
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No evaluation runs found.")

    with right:
        st.markdown("#### Historical result distribution")

        if total_results:
            distribution = pd.DataFrame(
                {
                    "Status": ["Passed", "Failed"],
                    "Count": [
                        historical_passed,
                        historical_failed,
                    ],
                }
            ).set_index("Status")

            st.bar_chart(distribution)
        else:
            st.info("No evaluation results found.")

    st.divider()
    st.metric("LLM judge evaluations", len(judges))


def render_runs(
    runs: list[EvaluationRun],
    evaluation_db: Path,
) -> None:
    st.subheader("Evaluation run history")

    if not runs:
        st.info("No persisted evaluation runs found.")
        return

    run_options = {
        (
            f"{run.created_at.strftime('%Y-%m-%d %H:%M:%S')} | "
            f"{run.run_id[:8]} | {run.pass_rate:.0%} pass"
        ): run.run_id
        for run in runs
    }

    selected_label = st.selectbox(
        "Select an evaluation run",
        list(run_options),
    )
    selected_run_id = run_options[selected_label]

    selected_run = next(run for run in runs if run.run_id == selected_run_id)
    results = load_results(evaluation_db, selected_run_id)

    columns = st.columns(4)
    columns[0].metric("Total cases", selected_run.total_cases)
    columns[1].metric("Passed", selected_run.passed_cases)
    columns[2].metric("Failed", selected_run.failed_cases)
    columns[3].metric(
        "Average score",
        f"{selected_run.average_score:.3f}",
    )

    st.write("**Run ID:**", selected_run.run_id)
    st.write("**Model:**", selected_run.model or "Unknown")
    st.write("**Created:**", selected_run.created_at.isoformat())

    if results:
        st.markdown("#### Case results")
        st.dataframe(
            result_dataframe(results),
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### Inspect an individual result")

        result_options = {
            f"{result.case_id} — {'PASS' if result.passed else 'FAIL'}": result
            for result in results
        }

        selected_result_label = st.selectbox(
            "Select a case result",
            list(result_options),
        )
        result = result_options[selected_result_label]

        st.write("**Expected output**")
        st.code(result.expected_output)

        st.write("**Actual output**")
        st.code(result.actual_output)

        st.write("**Feedback**")
        st.write(result.feedback)

        st.write("**Expected tools:**", result.expected_tools)
        st.write("**Actual tools:**", result.actual_tools)
    else:
        st.warning("No individual results are linked to this run.")


def render_cases(cases: list[EvaluationCase]) -> None:
    st.subheader("Evaluation test cases")

    if not cases:
        st.info("No saved evaluation cases found.")
        return

    frame = pd.DataFrame(
        [
            {
                "Case ID": case.case_id,
                "Name": case.name,
                "Expected tools": ", ".join(case.expected_tools),
                "Source failure": case.source_failure_id or "",
                "Created": case.created_at.strftime("%Y-%m-%d %H:%M"),
            }
            for case in cases
        ]
    )
    st.dataframe(frame, width="stretch", hide_index=True)

    selected_case = st.selectbox(
        "Inspect a test case",
        cases,
        format_func=lambda case: f"{case.name} ({case.case_id[:8]})",
    )

    st.markdown("#### Input")
    st.code(selected_case.input)

    st.markdown("#### Expected output")
    st.code(selected_case.expected_output)

    st.markdown("#### Required output phrases")
    st.write(selected_case.expected_output_contains or "None")

    st.markdown("#### Expected tools")
    st.write(selected_case.expected_tools or "None")

    st.markdown("#### Metadata")
    st.json(selected_case.metadata)


def render_regressions(
    runs: list[EvaluationRun],
    evaluation_db: Path,
    baseline_path: Path,
) -> None:
    st.subheader("Baseline and regression analysis")

    baseline = load_baseline(baseline_path)

    if not baseline:
        st.warning(
            "No valid baseline was found. Check the baseline file path in the sidebar."
        )
        return

    st.caption(f"Baseline source: {baseline_path}")

    if not runs:
        st.info("No evaluation runs available for comparison.")
        return

    run_options = {
        (
            f"{run.created_at.strftime('%Y-%m-%d %H:%M:%S')} | {run.run_id[:8]}"
        ): run.run_id
        for run in runs
    }

    selected_label = st.selectbox(
        "Candidate run",
        list(run_options),
        key="regression_candidate",
    )
    candidate_id = run_options[selected_label]
    current = load_results(evaluation_db, candidate_id)

    if not current:
        st.warning("The selected run has no linked evaluation results.")
        return

    comparison = compare_evaluation_runs(baseline, current)

    columns = st.columns(4)
    columns[0].metric(
        "Compared cases",
        comparison["compared_cases"],
    )
    columns[1].metric(
        "Regressions",
        comparison["regression_count"],
    )
    columns[2].metric(
        "Improvements",
        comparison["improvement_count"],
    )
    columns[3].metric(
        "Pass-rate change",
        f"{comparison['pass_rate_change']:+.1%}",
    )

    st.markdown("#### Baseline versus candidate")

    comparison_frame = pd.DataFrame(
        [
            {
                "Metric": "Pass rate",
                "Baseline": comparison["baseline_pass_rate"],
                "Candidate": comparison["current_pass_rate"],
            },
            {
                "Metric": "Average score",
                "Baseline": comparison["baseline_average_score"],
                "Candidate": comparison["current_average_score"],
            },
        ]
    )

    st.dataframe(
        comparison_frame,
        width="stretch",
        hide_index=True,
    )

    gate = evaluate_quality_gate(
        current_results=current,
        comparison=comparison,
        min_pass_rate=0.90,
        min_average_score=0.85,
        max_regressions=0,
    )

    st.markdown("#### Quality gate")

    if gate.passed:
        st.success("Quality gate passed.")
    else:
        st.error("Quality gate failed.")

    gate_frame = pd.DataFrame(
        [
            {
                "Check": check.name,
                "Passed": check.passed,
                "Actual": check.actual_value,
                "Required": check.required_value,
                "Message": check.message,
            }
            for check in gate.checks
        ]
    )

    st.dataframe(
        gate_frame,
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Regressions")

    if comparison["regressions"]:
        st.dataframe(
            pd.DataFrame(comparison["regressions"]),
            width="stretch",
            hide_index=True,
        )
    else:
        st.success("No pass-to-fail regressions detected.")

    st.markdown("#### Improvements")

    if comparison["improvements"]:
        st.dataframe(
            pd.DataFrame(comparison["improvements"]),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No fail-to-pass improvements detected.")

    if comparison["new_cases"]:
        st.write("**New cases:**", comparison["new_cases"])

    if comparison["removed_cases"]:
        st.write("**Removed cases:**", comparison["removed_cases"])

    st.caption(
        "Note: the current comparator identifies pass-to-fail and "
        "fail-to-pass changes. A score decrease where a case remains "
        "passed is not classified as a regression by the current "
        "comparison implementation."
    )


def render_failures(failures: list[FailureRecord]) -> None:
    st.subheader("Captured agent failures")

    if not failures:
        st.info("No captured failures found.")
        return

    frame = pd.DataFrame(
        [
            {
                "Failure ID": failure.failure_id[:8],
                "Type": failure.failure_type,
                "Message": failure.message,
                "Model": failure.model or "Unknown",
                "Captured": failure.captured_at.strftime("%Y-%m-%d %H:%M"),
            }
            for failure in failures
        ]
    )

    st.dataframe(
        frame,
        width="stretch",
        hide_index=True,
    )

    selected_failure = st.selectbox(
        "Inspect a failure",
        failures,
        format_func=lambda failure: (
            f"{failure.failure_type} — {failure.failure_id[:8]}"
        ),
    )

    st.markdown("#### User input")
    st.code(selected_failure.message)

    st.markdown("#### Error")
    st.code(selected_failure.error_message)

    st.write("**Expected output:**")
    st.write(selected_failure.expected_output or "Not recorded")

    st.write("**Actual output:**")
    st.write(selected_failure.actual_output or "Not recorded")

    st.write("**Model:**", selected_failure.model or "Unknown")
    st.write("**Iterations:**", selected_failure.iterations)
    st.write(
        "**Trace ID:**",
        selected_failure.trace_id or "Not recorded",
    )
    st.write(
        "**Observation ID:**",
        selected_failure.observation_id or "Not recorded",
    )

    st.markdown("#### Tool calls")

    if selected_failure.tool_calls:
        st.json([tool.model_dump(mode="json") for tool in selected_failure.tool_calls])
    else:
        st.info("No tool calls were recorded.")

    st.markdown("#### Metadata")
    st.json(selected_failure.metadata)


def render_judges(judges: list[LLMJudgeResult]) -> None:
    st.subheader("LLM-as-a-Judge results")

    if not judges:
        st.info(
            "No judge results are stored in this database yet. "
            "Run an evaluation with the LLM judge enabled to populate "
            "this view."
        )
        return

    frame = pd.DataFrame(
        [
            {
                "Case ID": result.case_id,
                "Run ID": (result.run_id or "")[:8],
                "Judge model": result.judge_model,
                "Overall score": result.overall_score,
                "Passed": result.passed,
                "Evaluated": result.evaluated_at.strftime("%Y-%m-%d %H:%M"),
            }
            for result in judges
        ]
    )

    st.dataframe(
        frame,
        width="stretch",
        hide_index=True,
    )

    selected_judge = st.selectbox(
        "Inspect judge feedback",
        judges,
        format_func=lambda result: f"{result.case_id} — {result.overall_score:.2f}",
    )

    st.write("**Judge model:**", selected_judge.judge_model)
    st.write("**Overall score:**", selected_judge.overall_score)
    st.write("**Passed:**", selected_judge.passed)

    st.markdown("#### Criterion scores")

    if selected_judge.scores:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Criterion": score.criterion,
                        "Score": score.score,
                        "Reasoning": score.reasoning,
                    }
                    for score in selected_judge.scores
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    st.markdown("#### Overall reasoning")
    st.write(selected_judge.reasoning)


def main() -> None:
    st.set_page_config(
        page_title="Trace-to-Eval Dashboard",
        page_icon="📊",
        layout="wide",
    )

    st.title("Trace-to-Eval")
    st.caption(
        "Agent evaluation, failure analysis, regression detection "
        "and quality monitoring."
    )

    st.sidebar.header("Dashboard settings")

    database_name = st.sidebar.selectbox(
        "Data source",
        list(DATABASES),
    )

    evaluation_db = DATABASES[database_name]["evaluations"]
    failure_db = DATABASES[database_name]["failures"]

    default_baseline = next(
        (path for path in BASELINE_CANDIDATES if path.exists()),
        BASELINE_CANDIDATES[0],
    )

    baseline_text = st.sidebar.text_input(
        "Baseline JSON path",
        value=str(default_baseline),
    )
    baseline_path = Path(baseline_text).expanduser()

    if not baseline_path.is_absolute():
        baseline_path = PROJECT_ROOT / baseline_path

    if st.sidebar.button(
        "Refresh dashboard",
        width="stretch",
    ):
        st.rerun()

    st.sidebar.divider()
    st.sidebar.caption(f"Evaluation DB: {evaluation_db}")
    st.sidebar.caption(f"Failure DB: {failure_db}")
    st.sidebar.caption("Database access: read-only")

    # Missing databases must not stop dashboard rendering.
    if not evaluation_db.exists():
        st.warning(
            f"Evaluation database not found: {evaluation_db}. "
            "Showing an empty dashboard until data is available."
        )

    if not failure_db.exists():
        st.warning(
            f"Failure database not found: {failure_db}. Failure records will be empty."
        )

    # All loaders safely return empty lists for missing databases.
    runs = load_runs(evaluation_db)
    results = load_results(evaluation_db)
    cases = load_cases(evaluation_db)
    failures = load_failures(failure_db)
    judges = load_judge_results(evaluation_db)

    # Create tabs regardless of whether local databases exist.
    tabs = st.tabs(
        [
            "Overview",
            "Evaluation runs",
            "Test cases",
            "Regression analysis",
            "Failures",
            "LLM judge",
        ]
    )

    with tabs[0]:
        render_overview(runs, results, failures, judges)

    with tabs[1]:
        render_runs(runs, evaluation_db)

    with tabs[2]:
        render_cases(cases)

    with tabs[3]:
        render_regressions(runs, evaluation_db, baseline_path)

    with tabs[4]:
        render_failures(failures)

    with tabs[5]:
        render_judges(judges)


if __name__ == "__main__":
    main()
