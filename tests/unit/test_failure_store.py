import sqlite3

import pytest

from trace_to_eval.regression.failure_capture import capture_agent_exception
from trace_to_eval.storage.failure_store import SQLiteFailureStore


@pytest.fixture
def store(tmp_path):
    database_path = tmp_path / "failures.db"
    return SQLiteFailureStore(database_path)


@pytest.fixture
def failure():
    return capture_agent_exception(
        message="Calculate the average of these numbers.",
        exception=ValueError("Invalid input"),
        model="gpt-4o-mini",
        session_id="test-session",
    )


def test_save_and_retrieve_failure(store, failure):
    store.save(failure)

    retrieved = store.get(failure.failure_id)

    assert retrieved is not None
    assert retrieved.failure_id == failure.failure_id
    assert retrieved.message == failure.message
    assert retrieved.error_message == failure.error_message
    assert retrieved.failure_type == "agent_error"


def test_get_returns_none_for_unknown_failure(store):
    result = store.get("non-existent-id")

    assert result is None


def test_list_all_returns_failures(store, failure):
    store.save(failure)

    failures = store.list_all()

    assert len(failures) == 1
    assert failures[0].failure_id == failure.failure_id


def test_list_all_respects_limit(store):
    failures = [
        capture_agent_exception(
            message=f"Test message {index}",
            exception=ValueError(f"Error {index}"),
        )
        for index in range(3)
    ]

    for item in failures:
        store.save(item)

    result = store.list_all(limit=2)

    assert len(result) == 2


def test_list_all_returns_newest_first(store):
    first = capture_agent_exception(
        message="First failure",
        exception=ValueError("First error"),
    )
    second = capture_agent_exception(
        message="Second failure",
        exception=ValueError("Second error"),
    )

    store.save(first)
    store.save(second)

    result = store.list_all()

    assert result[0].failure_id == second.failure_id
    assert result[1].failure_id == first.failure_id


def test_count_returns_number_of_failures(store, failure):
    assert store.count() == 0

    store.save(failure)

    assert store.count() == 1


def test_failure_persists_across_store_instances(tmp_path, failure):
    database_path = tmp_path / "failures.db"

    first_store = SQLiteFailureStore(database_path)
    first_store.save(failure)

    second_store = SQLiteFailureStore(database_path)
    retrieved = second_store.get(failure.failure_id)

    assert retrieved is not None
    assert retrieved.failure_id == failure.failure_id


def test_list_all_rejects_invalid_limit(store):
    with pytest.raises(ValueError, match="limit must be at least 1"):
        store.list_all(limit=0)


def test_duplicate_failure_id_is_rejected(store, failure):
    store.save(failure)

    with pytest.raises(sqlite3.IntegrityError):
        store.save(failure)
