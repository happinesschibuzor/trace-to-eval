import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import BaseModel

from trace_to_eval import dashboard


class DemoModel(BaseModel):
    value: str


def create_database(path: Path) -> None:
    """Create a small SQLite database for dashboard tests."""

    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE demo (
                id INTEGER PRIMARY KEY,
                payload TEXT NOT NULL
            )
            """
        )


def test_read_rows_returns_database_records(tmp_path):
    database = tmp_path / "test.db"
    create_database(database)

    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO demo (payload) VALUES (?)",
            ('{"value": "hello"}',),
        )

    rows = dashboard.read_rows(
        database,
        "SELECT payload FROM demo",
    )

    assert rows == [('{"value": "hello"}',)]


def test_read_rows_returns_empty_list_for_missing_database(tmp_path):
    database = tmp_path / "missing.db"

    rows = dashboard.read_rows(
        database,
        "SELECT * FROM demo",
    )

    assert rows == []
    assert not database.exists()


def test_read_rows_uses_read_only_access(tmp_path, monkeypatch):
    database = tmp_path / "readonly.db"
    create_database(database)

    errors = []
    monkeypatch.setattr(dashboard.st, "error", errors.append)

    rows = dashboard.read_rows(
        database,
        "INSERT INTO demo (payload) VALUES ('not allowed')",
    )

    assert rows == []
    assert len(errors) == 1

    with sqlite3.connect(database) as connection:
        count = connection.execute("SELECT COUNT(*) FROM demo").fetchone()[0]

    assert count == 0


def test_table_exists_returns_true_for_existing_table(tmp_path):
    database = tmp_path / "tables.db"
    create_database(database)

    assert dashboard.table_exists(database, "demo") is True


def test_table_exists_returns_false_for_missing_table(tmp_path):
    database = tmp_path / "tables.db"
    create_database(database)

    assert dashboard.table_exists(database, "unknown") is False


def test_load_models_parses_json_records(tmp_path):
    database = tmp_path / "models.db"
    create_database(database)

    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO demo (payload) VALUES (?)",
            ('{"value": "first"}',),
        )
        connection.execute(
            "INSERT INTO demo (payload) VALUES (?)",
            ('{"value": "second"}',),
        )

    models = dashboard.load_models(
        database,
        "SELECT payload FROM demo ORDER BY id",
        DemoModel,
    )

    assert len(models) == 2
    assert models[0].value == "first"
    assert models[1].value == "second"


def test_load_models_skips_invalid_json_records(tmp_path, monkeypatch):
    database = tmp_path / "invalid_models.db"
    create_database(database)

    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO demo (payload) VALUES (?)",
            ('{"value": "valid"}',),
        )
        connection.execute(
            "INSERT INTO demo (payload) VALUES (?)",
            ("not valid JSON",),
        )

    warnings = []
    monkeypatch.setattr(dashboard.st, "warning", warnings.append)

    models = dashboard.load_models(
        database,
        "SELECT payload FROM demo ORDER BY id",
        DemoModel,
    )

    assert len(models) == 1
    assert models[0].value == "valid"
    assert len(warnings) == 1


def test_load_baseline_returns_empty_list_for_missing_file(tmp_path):
    baseline = tmp_path / "missing-baseline.json"

    assert dashboard.load_baseline(baseline) == []


def test_load_baseline_parses_list_payload(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps([{"case_id": "case-001"}]),
        encoding="utf-8",
    )

    class DemoBaseline:
        @classmethod
        def model_validate(cls, item):
            return item

    monkeypatch.setattr(
        dashboard,
        "EvaluationResult",
        DemoBaseline,
    )

    results = dashboard.load_baseline(baseline)

    assert results == [{"case_id": "case-001"}]


def test_load_baseline_supports_results_dictionary(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps({"results": [{"case_id": "case-001"}]}),
        encoding="utf-8",
    )

    class DemoBaseline:
        @classmethod
        def model_validate(cls, item):
            return item

    monkeypatch.setattr(
        dashboard,
        "EvaluationResult",
        DemoBaseline,
    )

    results = dashboard.load_baseline(baseline)

    assert results == [{"case_id": "case-001"}]


def test_load_baseline_handles_invalid_json(tmp_path, monkeypatch):
    baseline = tmp_path / "invalid.json"
    baseline.write_text("{invalid json", encoding="utf-8")

    errors = []
    monkeypatch.setattr(dashboard.st, "error", errors.append)

    results = dashboard.load_baseline(baseline)

    assert results == []
    assert len(errors) == 1


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, "0.0%"),
        (0.5, "50.0%"),
        (0.909, "90.9%"),
        (1.0, "100.0%"),
    ],
)
def test_percentage_formats_values(value, expected):
    assert dashboard.percentage(value) == expected
