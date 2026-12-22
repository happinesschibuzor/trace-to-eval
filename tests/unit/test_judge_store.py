
import sqlite3

import pytest

from trace_to_eval.schemas.evaluation import (
    EvaluationResult,
    LLMJudgeResult,
)
from trace_to_eval.storage.evaluation_store import (
    SQLiteEvaluationStore,
)


@pytest.fixture
def store(tmp_path):
    return SQLiteEvaluationStore(
        tmp_path / "judge_test.db"
    )


@pytest.fixture
def judge_result():
    return LLMJudgeResult(
        case_id="case-123",
        run_id="run-123",
        judge_model="test-judge-model",
        overall_score=0.95,
        passed=True,
        scores=[
            {
                "criterion": "correctness",
                "score": 1.0,
                "reasoning": "Correct.",
            },
            {
                "criterion": "relevance",
                "score": 0.9,
                "reasoning": "Relevant.",
            },
            {
                "criterion": "completeness",
                "score": 0.9,
                "reasoning": "Complete.",
            },
            {
                "criterion": "groundedness",
                "score": 1.0,
                "reasoning": "Grounded.",
            },
        ],
        reasoning="The response meets the requirements.",
    )


def test_save_and_get_judge_result(
    store,
    judge_result,
):
    store.save_judge_result(judge_result)

    retrieved = store.get_judge_result(
        judge_result.judge_result_id
    )

    assert retrieved is not None
    assert retrieved.judge_result_id == judge_result.judge_result_id
    assert retrieved.case_id == judge_result.case_id
    assert retrieved.run_id == judge_result.run_id
    assert retrieved.overall_score == judge_result.overall_score
    assert retrieved.passed is True
    assert len(retrieved.scores) == 4


def test_get_missing_judge_result_returns_none(store):
    assert store.get_judge_result("missing-id") is None


def test_list_judge_results(store, judge_result):
    store.save_judge_result(judge_result)

    results = store.list_judge_results()

    assert len(results) == 1
    assert results[0].judge_result_id == judge_result.judge_result_id


def test_filter_judge_results_by_run_id(
    store,
    judge_result,
):
    store.save_judge_result(judge_result)

    results = store.list_judge_results(
        run_id="run-123"
    )

    assert len(results) == 1
    assert results[0].run_id == "run-123"

    assert store.list_judge_results(
        run_id="another-run"
    ) == []


def test_filter_judge_results_by_case_id(
    store,
    judge_result,
):
    store.save_judge_result(judge_result)

    results = store.list_judge_results(
        case_id="case-123"
    )

    assert len(results) == 1
    assert results[0].case_id == "case-123"

    assert store.list_judge_results(
        case_id="another-case"
    ) == []


def test_filter_judge_results_by_run_and_case(
    store,
    judge_result,
):
    store.save_judge_result(judge_result)

    results = store.list_judge_results(
        run_id="run-123",
        case_id="case-123",
    )

    assert len(results) == 1

    assert store.list_judge_results(
        run_id="run-123",
        case_id="another-case",
    ) == []


def test_list_judge_results_for_run(
    store,
    judge_result,
):
    store.save_judge_result(judge_result)

    results = store.list_judge_results_for_run(
        "run-123"
    )

    assert len(results) == 1
    assert results[0].run_id == "run-123"


def test_list_judge_results_for_case(
    store,
    judge_result,
):
    store.save_judge_result(judge_result)

    results = store.list_judge_results_for_case(
        "case-123"
    )

    assert len(results) == 1
    assert results[0].case_id == "case-123"


def test_count_judge_results(
    store,
    judge_result,
):
    assert store.count_judge_results() == 0

    store.save_judge_result(judge_result)

    assert store.count_judge_results() == 1


def test_delete_judge_result(
    store,
    judge_result,
):
    store.save_judge_result(judge_result)

    deleted = store.delete_judge_result(
        judge_result.judge_result_id
    )

    assert deleted is True
    assert store.get_judge_result(
        judge_result.judge_result_id
    ) is None

    assert store.delete_judge_result(
        judge_result.judge_result_id
    ) is False


def test_judge_result_survives_database_reopening(
    tmp_path,
    judge_result,
):
    database_path = tmp_path / "persistent_judge.db"

    first_store = SQLiteEvaluationStore(database_path)
    first_store.save_judge_result(judge_result)

    second_store = SQLiteEvaluationStore(database_path)

    retrieved = second_store.get_judge_result(
        judge_result.judge_result_id
    )

    assert retrieved is not None
    assert retrieved.case_id == judge_result.case_id
    assert retrieved.overall_score == judge_result.overall_score


def test_judge_results_do_not_change_deterministic_results(
    store,
    judge_result,
):
    deterministic_result = EvaluationResult(
        case_id="case-123",
        actual_output="4",
        passed=True,
        score=1.0,
        expected_output="4",
        feedback="Output matched.",
    )

    store.save_result(deterministic_result)
    store.save_judge_result(judge_result)

    assert store.count_results() == 1
    assert store.count_judge_results() == 1

    retrieved = store.get_result(
        deterministic_result.result_id
    )

    assert retrieved is not None
    assert retrieved.score == 1.0
    assert retrieved.passed is True


def test_list_judge_results_rejects_invalid_limit(store):
    with pytest.raises(
        ValueError,
        match="limit must be at least 1",
    ):
        store.list_judge_results(limit=0)


def test_duplicate_judge_result_id_is_rejected(
    store,
    judge_result,
):
    store.save_judge_result(judge_result)

    with pytest.raises(sqlite3.IntegrityError):
        store.save_judge_result(judge_result)
