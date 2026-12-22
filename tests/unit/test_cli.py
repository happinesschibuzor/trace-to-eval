
import argparse
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from trace_to_eval import cli
from trace_to_eval.schemas.evaluation import (
    EvaluationCase,
    EvaluationResult,
)


def make_case(
    case_id: str | None = None,
) -> EvaluationCase:
    return EvaluationCase(
        case_id=case_id or str(uuid4()),
        name="Calculator addition",
        input="Calculate 12 plus 8.",
        expected_output="The result is 20.",
        expected_tools=["calculate"],
    )


def make_result(
    case_id: str | None = None,
    passed: bool = True,
    score: float = 1.0,
) -> EvaluationResult:
    return EvaluationResult(
        result_id=str(uuid4()),
        run_id=str(uuid4()),
        case_id=case_id or str(uuid4()),
        actual_output="The result is 20.",
        passed=passed,
        score=score,
        expected_output="The result is 20.",
        feedback="Evaluation completed.",
        expected_tools=["calculate"],
        actual_tools=["calculate"],
        model="gpt-4o-mini",
        iterations=1,
        evaluated_at=datetime.now(UTC),
    )


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )
    return path


def make_args(tmp_path, baseline=None):
    return argparse.Namespace(
        dataset=tmp_path / "dataset.json",
        baseline=baseline,
        results_output=tmp_path / "artifacts" / "results.json",
        database=tmp_path / "data" / "evaluations.db",
        min_pass_rate=0.90,
        min_average_score=0.85,
        max_regressions=0,
    )


def make_gate(passed=True):
    return SimpleNamespace(
        passed=passed,
        total_cases=1,
        pass_rate=1.0 if passed else 0.0,
        average_score=1.0 if passed else 0.0,
        checks=[],
        failure_reasons=[] if passed else ["Pass rate below threshold."],
    )


# ---------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------


def test_load_cases_from_json_list(tmp_path):
    case = make_case()
    path = write_json(
        tmp_path / "dataset.json",
        [case.model_dump(mode="json")],
    )

    cases = cli.load_cases(path)

    assert len(cases) == 1
    assert cases[0].case_id == case.case_id
    assert cases[0].name == case.name


def test_load_cases_from_object_with_cases_key(tmp_path):
    case = make_case()
    path = write_json(
        tmp_path / "dataset.json",
        {"cases": [case.model_dump(mode="json")]},
    )

    cases = cli.load_cases(path)

    assert len(cases) == 1
    assert cases[0].case_id == case.case_id


def test_load_cases_rejects_empty_dataset(tmp_path):
    path = write_json(
        tmp_path / "dataset.json",
        [],
    )

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        cli.load_cases(path)


def test_load_cases_rejects_wrong_json_structure(tmp_path):
    path = write_json(
        tmp_path / "dataset.json",
        {"invalid": "structure"},
    )

    with pytest.raises(
        TypeError,
        match="JSON list",
    ):
        cli.load_cases(path)


def test_load_cases_rejects_invalid_json(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        cli.load_cases(path)


def test_load_cases_rejects_missing_file(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(
        FileNotFoundError,
        match="Dataset not found",
    ):
        cli.load_cases(path)


def test_load_cases_rejects_invalid_case_schema(tmp_path):
    path = write_json(
        tmp_path / "dataset.json",
        [{"name": "Incomplete case"}],
    )

    with pytest.raises(ValidationError):
        cli.load_cases(path)


def test_load_cases_rejects_duplicate_case_ids(tmp_path):
    case_id = str(uuid4())

    cases = [
        make_case(case_id).model_dump(mode="json"),
        make_case(case_id).model_dump(mode="json"),
    ]

    path = write_json(
        tmp_path / "dataset.json",
        cases,
    )

    with pytest.raises(
        ValueError,
        match="duplicate case_id",
    ):
        cli.load_cases(path)


# ---------------------------------------------------------
# Baseline loading
# ---------------------------------------------------------


def test_load_baseline_from_json_list(tmp_path):
    result = make_result()

    path = write_json(
        tmp_path / "baseline.json",
        [result.model_dump(mode="json")],
    )

    baseline = cli.load_baseline(path)

    assert len(baseline) == 1
    assert baseline[0].case_id == result.case_id
    assert baseline[0].passed is True


def test_load_baseline_from_object_with_results_key(tmp_path):
    result = make_result()

    path = write_json(
        tmp_path / "baseline.json",
        {"results": [result.model_dump(mode="json")]},
    )

    baseline = cli.load_baseline(path)

    assert len(baseline) == 1
    assert baseline[0].case_id == result.case_id


def test_load_baseline_rejects_empty_data(tmp_path):
    path = write_json(
        tmp_path / "baseline.json",
        [],
    )

    with pytest.raises(
        ValueError,
        match="non-empty JSON list",
    ):
        cli.load_baseline(path)


def test_load_baseline_rejects_invalid_structure(tmp_path):
    path = write_json(
        tmp_path / "baseline.json",
        {"invalid": "structure"},
    )

    with pytest.raises(
        ValueError,
        match="non-empty JSON list",
    ):
        cli.load_baseline(path)


def test_load_baseline_rejects_invalid_result_schema(tmp_path):
    path = write_json(
        tmp_path / "baseline.json",
        [{"invalid": "result"}],
    )

    with pytest.raises(ValidationError):
        cli.load_baseline(path)


def test_load_baseline_rejects_duplicate_case_ids(tmp_path):
    case_id = str(uuid4())

    results = [
        make_result(case_id).model_dump(mode="json"),
        make_result(case_id).model_dump(mode="json"),
    ]

    path = write_json(
        tmp_path / "baseline.json",
        results,
    )

    with pytest.raises(
        ValueError,
        match="duplicate case_id",
    ):
        cli.load_baseline(path)


def test_load_baseline_rejects_missing_file(tmp_path):
    path = tmp_path / "missing-baseline.json"

    with pytest.raises(
        FileNotFoundError,
        match="Baseline not found",
    ):
        cli.load_baseline(path)


# ---------------------------------------------------------
# Result persistence
# ---------------------------------------------------------


def test_save_results_creates_parent_directory(tmp_path):
    result = make_result()
    output_path = tmp_path / "artifacts" / "results.json"

    cli.save_results([result], output_path)

    assert output_path.exists()

    saved_data = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert len(saved_data) == 1
    assert saved_data[0]["case_id"] == result.case_id
    assert saved_data[0]["passed"] is True


def test_save_results_supports_empty_results(tmp_path):
    output_path = tmp_path / "artifacts" / "empty.json"

    cli.save_results([], output_path)

    assert json.loads(
        output_path.read_text(encoding="utf-8")
    ) == []


# ---------------------------------------------------------
# Evaluation execution
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_run_evaluation_rejects_missing_api_key(
    tmp_path,
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: SimpleNamespace(openai_api_key=None),
    )

    args = make_args(tmp_path)

    exit_code = await cli.run_evaluation(args)

    captured = capsys.readouterr()

    assert exit_code == 2
    assert "OPENAI_API_KEY is not configured" in captured.err


@pytest.mark.asyncio
async def test_run_evaluation_passes_quality_gate(
    tmp_path,
    monkeypatch,
):
    case = make_case()
    result = make_result(case_id=case.case_id)

    write_json(
        tmp_path / "dataset.json",
        [case.model_dump(mode="json")],
    )

    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: SimpleNamespace(openai_api_key="test-key"),
    )

    monkeypatch.setattr(
        cli,
        "TraceableAgent",
        lambda: object(),
    )

    monkeypatch.setattr(
        cli,
        "SQLiteEvaluationStore",
        lambda database: object(),
    )

    class FakeRunner:
        def __init__(self, agent, evaluation_store):
            assert agent is not None
            assert evaluation_store is not None

        async def run_dataset(self, cases):
            assert len(cases) == 1
            return [result]

    monkeypatch.setattr(
        cli,
        "EvaluationRunner",
        FakeRunner,
    )

    monkeypatch.setattr(
        cli,
        "evaluate_quality_gate",
        lambda **kwargs: make_gate(passed=True),
    )

    args = make_args(tmp_path)

    exit_code = await cli.run_evaluation(args)

    assert exit_code == 0
    assert args.results_output.exists()


@pytest.mark.asyncio
async def test_run_evaluation_fails_quality_gate(
    tmp_path,
    monkeypatch,
):
    case = make_case()
    result = make_result(
        case_id=case.case_id,
        passed=False,
        score=0.0,
    )

    write_json(
        tmp_path / "dataset.json",
        [case.model_dump(mode="json")],
    )

    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: SimpleNamespace(openai_api_key="test-key"),
    )

    monkeypatch.setattr(
        cli,
        "TraceableAgent",
        lambda: object(),
    )

    monkeypatch.setattr(
        cli,
        "SQLiteEvaluationStore",
        lambda database: object(),
    )

    class FakeRunner:
        def __init__(self, agent, evaluation_store):
            pass

        async def run_dataset(self, cases):
            return [result]

    monkeypatch.setattr(
        cli,
        "EvaluationRunner",
        FakeRunner,
    )

    monkeypatch.setattr(
        cli,
        "evaluate_quality_gate",
        lambda **kwargs: make_gate(passed=False),
    )

    args = make_args(tmp_path)

    exit_code = await cli.run_evaluation(args)

    assert exit_code == 1
    assert args.results_output.exists()


@pytest.mark.asyncio
async def test_run_evaluation_compares_baseline(
    tmp_path,
    monkeypatch,
):
    case = make_case()
    result = make_result(case_id=case.case_id)

    baseline_path = tmp_path / "baseline.json"

    write_json(
        tmp_path / "dataset.json",
        [case.model_dump(mode="json")],
    )

    write_json(
        baseline_path,
        [result.model_dump(mode="json")],
    )

    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: SimpleNamespace(openai_api_key="test-key"),
    )

    monkeypatch.setattr(
        cli,
        "TraceableAgent",
        lambda: object(),
    )

    monkeypatch.setattr(
        cli,
        "SQLiteEvaluationStore",
        lambda database: object(),
    )

    class FakeRunner:
        def __init__(self, agent, evaluation_store):
            pass

        async def run_dataset(self, cases):
            return [result]

    monkeypatch.setattr(
        cli,
        "EvaluationRunner",
        FakeRunner,
    )

    expected_comparison = {
        "compared_cases": 1,
        "regression_count": 0,
        "improvement_count": 0,
    }

    comparison_calls = []

    def fake_compare(baseline, current):
        comparison_calls.append((baseline, current))
        return expected_comparison

    monkeypatch.setattr(
        cli,
        "compare_evaluation_runs",
        fake_compare,
    )

    monkeypatch.setattr(
        cli,
        "evaluate_quality_gate",
        lambda **kwargs: make_gate(passed=True),
    )

    args = make_args(
        tmp_path,
        baseline=baseline_path,
    )

    exit_code = await cli.run_evaluation(args)

    assert exit_code == 0
    assert len(comparison_calls) == 1
    assert comparison_calls[0][0][0].case_id == case.case_id
    assert comparison_calls[0][1][0].case_id == case.case_id


@pytest.mark.asyncio
async def test_run_evaluation_rejects_unmatched_baseline(
    tmp_path,
    monkeypatch,
):
    case = make_case()
    baseline_result = make_result()

    baseline_path = tmp_path / "baseline.json"

    write_json(
        tmp_path / "dataset.json",
        [case.model_dump(mode="json")],
    )

    write_json(
        baseline_path,
        [baseline_result.model_dump(mode="json")],
    )

    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: SimpleNamespace(openai_api_key="test-key"),
    )

    args = make_args(
        tmp_path,
        baseline=baseline_path,
    )

    with pytest.raises(
        ValueError,
        match="no matching case_id",
    ):
        await cli.run_evaluation(args)
