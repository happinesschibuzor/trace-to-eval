
import sqlite3

import pytest

from trace_to_eval.schemas.evaluation import (
    EvaluationCase,
    EvaluationResult,
    EvaluationRun,
)
from trace_to_eval.storage.evaluation_store import (
    SQLiteEvaluationStore,
)


@pytest.fixture
def store(tmp_path):
    return SQLiteEvaluationStore(
        tmp_path / "evaluation_cases.db"
    )


@pytest.fixture
def evaluation_case():
    return EvaluationCase(
        name="Calculator test",
        input="What is 2 + 2?",
        expected_output="4",
        expected_tools=["calculator"],
    )


def make_evaluation_result(
    case_id: str = "case-1",
    passed: bool = True,
    score: float = 1.0,
) -> EvaluationResult:
    return EvaluationResult(
        case_id=case_id,
        actual_output="4",
        passed=passed,
        score=score,
        expected_output="4",
        feedback="Output matched.",
        expected_tools=["calculator"],
        actual_tools=["calculator"],
        model="gpt-4o-mini",
        iterations=2,
    )

def make_evaluation_run(
    run_id: str = "run-1",
    total_cases: int = 2,
    passed_cases: int = 1,
    failed_cases: int = 1,
) -> EvaluationRun:
    return EvaluationRun(
        run_id=run_id,
        model="gpt-4o-mini",
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        pass_rate=passed_cases / total_cases if total_cases else 0.0,
        average_score=0.75,
    )

# --------------------------------------------------
# Evaluation case storage tests
# --------------------------------------------------


def test_save_and_get_evaluation_case(store, evaluation_case):
    store.save(evaluation_case)

    retrieved = store.get(evaluation_case.case_id)

    assert retrieved is not None
    assert retrieved.case_id == evaluation_case.case_id
    assert retrieved.expected_output == "4"
    assert retrieved.expected_tools == ["calculator"]


def test_get_missing_evaluation_case_returns_none(store):
    assert store.get("missing-id") is None


def test_list_all_returns_saved_cases(store):
    first = EvaluationCase(
        name="First case",
        input="Question one",
        expected_output="Answer one",
    )
    second = EvaluationCase(
        name="Second case",
        input="Question two",
        expected_output="Answer two",
    )

    store.save(first)
    store.save(second)

    cases = store.list_all()

    assert len(cases) == 2
    assert {case.case_id for case in cases} == {
        first.case_id,
        second.case_id,
    }


def test_list_all_respects_limit(store):
    for index in range(3):
        store.save(
            EvaluationCase(
                name=f"Case {index}",
                input=f"Question {index}",
                expected_output=f"Answer {index}",
            )
        )

    assert len(store.list_all(limit=2)) == 2


def test_list_all_rejects_invalid_limit(store):
    with pytest.raises(ValueError):
        store.list_all(limit=0)


def test_delete_evaluation_case(store, evaluation_case):
    store.save(evaluation_case)

    deleted = store.delete(evaluation_case.case_id)

    assert deleted is True
    assert store.get(evaluation_case.case_id) is None


def test_delete_missing_case_returns_false(store):
    assert store.delete("missing-id") is False


def test_count_returns_number_of_cases(store):
    for index in range(3):
        store.save(
            EvaluationCase(
                name=f"Case {index}",
                input=f"Question {index}",
                expected_output=f"Answer {index}",
            )
        )

    assert store.count() == 3


def test_store_persists_cases_across_instances(
    tmp_path,
    evaluation_case,
):
    database_path = tmp_path / "persistent_evaluations.db"

    first_store = SQLiteEvaluationStore(database_path)
    first_store.save(evaluation_case)

    second_store = SQLiteEvaluationStore(database_path)

    retrieved = second_store.get(evaluation_case.case_id)

    assert retrieved is not None
    assert retrieved.name == evaluation_case.name


def test_duplicate_case_id_raises_integrity_error(
    store,
    evaluation_case,
):
    store.save(evaluation_case)

    with pytest.raises(sqlite3.IntegrityError):
        store.save(evaluation_case)


# --------------------------------------------------
# Evaluation result storage tests
# --------------------------------------------------


def test_save_and_get_evaluation_result(store):
    result = make_evaluation_result()

    store.save_result(result)

    retrieved = store.get_result(result.result_id)

    assert retrieved is not None
    assert retrieved.result_id == result.result_id
    assert retrieved.case_id == result.case_id
    assert retrieved.passed is True
    assert retrieved.score == 1.0


def test_get_missing_evaluation_result_returns_none(store):
    result = store.get_result("missing-id")

    assert result is None


def test_list_results_returns_saved_results(store):
    first = make_evaluation_result(case_id="case-1")
    second = make_evaluation_result(
        case_id="case-2",
        passed=False,
        score=0.5,
    )

    store.save_result(first)
    store.save_result(second)

    results = store.list_results()

    assert len(results) == 2
    assert {result.result_id for result in results} == {
        first.result_id,
        second.result_id,
    }


def test_list_results_respects_limit(store):
    for index in range(3):
        store.save_result(
            make_evaluation_result(case_id=f"case-{index}")
        )

    results = store.list_results(limit=2)

    assert len(results) == 2


def test_list_results_rejects_invalid_limit(store):
    with pytest.raises(
        ValueError,
        match="limit must be at least 1",
    ):
        store.list_results(limit=0)


def test_list_results_for_case(store):
    first = make_evaluation_result(case_id="case-1")
    second = make_evaluation_result(
        case_id="case-1",
        passed=False,
        score=0.5,
    )
    third = make_evaluation_result(case_id="case-2")

    for result in (first, second, third):
        store.save_result(result)

    results = store.list_results_for_case("case-1")

    assert len(results) == 2
    assert all(result.case_id == "case-1" for result in results)


def test_list_results_for_case_rejects_invalid_limit(store):
    with pytest.raises(
        ValueError,
        match="limit must be at least 1",
    ):
        store.list_results_for_case(
            "case-1",
            limit=0,
        )


def test_count_results(store):
    store.save_result(make_evaluation_result())
    store.save_result(
        make_evaluation_result(case_id="case-2")
    )

    assert store.count_results() == 2


def test_store_persists_results_across_instances(tmp_path):
    database_path = tmp_path / "evaluation_cases.db"

    first_store = SQLiteEvaluationStore(database_path)
    result = make_evaluation_result()

    first_store.save_result(result)

    second_store = SQLiteEvaluationStore(database_path)

    retrieved = second_store.get_result(result.result_id)

    assert retrieved is not None
    assert retrieved.result_id == result.result_id


def test_duplicate_result_id_raises_integrity_error(store):
    result = make_evaluation_result()

    store.save_result(result)

    with pytest.raises(sqlite3.IntegrityError):
        store.save_result(result)



# --------------------------------------------------
# Evaluation run storage tests
# --------------------------------------------------


def test_save_and_get_evaluation_run(store):
    run = make_evaluation_run()

    store.save_run(run)

    retrieved = store.get_run(run.run_id)

    assert retrieved is not None
    assert retrieved.run_id == run.run_id
    assert retrieved.model == "gpt-4o-mini"
    assert retrieved.total_cases == 2
    assert retrieved.passed_cases == 1
    assert retrieved.failed_cases == 1
    assert retrieved.pass_rate == 0.5


def test_get_missing_evaluation_run_returns_none(store):
    assert store.get_run("missing-run") is None


def test_list_runs_returns_saved_runs(store):
    first = make_evaluation_run(run_id="run-1")
    second = make_evaluation_run(run_id="run-2")

    store.save_run(first)
    store.save_run(second)

    runs = store.list_runs()

    assert len(runs) == 2
    assert {run.run_id for run in runs} == {
        "run-1",
        "run-2",
    }


def test_list_runs_respects_limit(store):
    for index in range(3):
        store.save_run(
            make_evaluation_run(run_id=f"run-{index}")
        )

    assert len(store.list_runs(limit=2)) == 2


def test_list_runs_rejects_invalid_limit(store):
    with pytest.raises(
        ValueError,
        match="limit must be at least 1",
    ):
        store.list_runs(limit=0)


def test_list_results_for_run(store):
    first = make_evaluation_result(case_id="case-1").model_copy(
        update={"run_id": "run-1"}
    )
    second = make_evaluation_result(case_id="case-2").model_copy(
        update={"run_id": "run-1"}
    )
    third = make_evaluation_result(case_id="case-3").model_copy(
        update={"run_id": "run-2"}
    )

    for result in (first, second, third):
        store.save_result(result)

    results = store.list_results_for_run("run-1")

    assert len(results) == 2
    assert all(result.run_id == "run-1" for result in results)


def test_list_results_for_run_respects_limit(store):
    for index in range(3):
        result = make_evaluation_result(
            case_id=f"case-{index}"
        ).model_copy(update={"run_id": "run-1"})
        store.save_result(result)

    assert len(
        store.list_results_for_run("run-1", limit=2)
    ) == 2


def test_list_results_for_run_rejects_invalid_limit(store):
    with pytest.raises(
        ValueError,
        match="limit must be at least 1",
    ):
        store.list_results_for_run("run-1", limit=0)


def test_store_persists_runs_and_results_across_instances(tmp_path):
    database_path = tmp_path / "persistent_runs.db"

    first_store = SQLiteEvaluationStore(database_path)
    run = make_evaluation_run()
    result = make_evaluation_result().model_copy(
        update={"run_id": run.run_id}
    )

    first_store.save_run(run)
    first_store.save_result(result)

    second_store = SQLiteEvaluationStore(database_path)

    retrieved_run = second_store.get_run(run.run_id)
    retrieved_results = second_store.list_results_for_run(
        run.run_id
    )

    assert retrieved_run is not None
    assert retrieved_run.run_id == run.run_id
    assert len(retrieved_results) == 1
    assert retrieved_results[0].result_id == result.result_id


def test_migrates_existing_database_with_results(tmp_path):
    database_path = tmp_path / "legacy_evaluations.db"
    result = make_evaluation_result()

    # Simulate the old database schema before run tracking.
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE evaluation_cases (
                case_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                case_json TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE evaluation_results (
                result_id TEXT PRIMARY KEY,
                case_id TEXT NOT NULL,
                passed INTEGER NOT NULL,
                score REAL NOT NULL,
                evaluated_at TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            INSERT INTO evaluation_results (
                result_id,
                case_id,
                passed,
                score,
                evaluated_at,
                result_json
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                result.result_id,
                result.case_id,
                int(result.passed),
                result.score,
                result.evaluated_at.isoformat(),
                result.model_dump_json(),
            ),
        )

    # Initialization should migrate the existing database.
    migrated_store = SQLiteEvaluationStore(database_path)

    retrieved = migrated_store.get_result(result.result_id)

    assert retrieved is not None
    assert retrieved.result_id == result.result_id
    assert retrieved.run_id is None

    # Confirm that the new column exists.
    with sqlite3.connect(database_path) as connection:
        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(evaluation_results)"
            ).fetchall()
        }

    assert "run_id" in columns
