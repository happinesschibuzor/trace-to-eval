
import sqlite3
from pathlib import Path

from trace_to_eval.schemas.failure import FailureRecord


class SQLiteFailureStore:
    """Persist and retrieve agent failure records using SQLite."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)

        if str(database_path) != ":memory:":
            self.database_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        self._initialize_database()

    def _get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database_path)

    def _initialize_database(self) -> None:
        with self._get_connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS failures (
                    failure_id TEXT PRIMARY KEY,
                    message TEXT NOT NULL,
                    failure_type TEXT NOT NULL,
                    captured_at TEXT NOT NULL,
                    record_json TEXT NOT NULL
                )
                """
            )

    def save(self, failure: FailureRecord) -> None:
        """Save a failure record."""

        with self._get_connection() as connection:
            connection.execute(
                """
                INSERT INTO failures (
                    failure_id,
                    message,
                    failure_type,
                    captured_at,
                    record_json
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    failure.failure_id,
                    failure.message,
                    failure.failure_type,
                    failure.captured_at.isoformat(),
                    failure.model_dump_json(),
                ),
            )

    def get(self, failure_id: str) -> FailureRecord | None:
        """Retrieve a failure record by its ID."""

        with self._get_connection() as connection:
            row = connection.execute(
                """
                SELECT record_json
                FROM failures
                WHERE failure_id = ?
                """,
                (failure_id,),
            ).fetchone()

        if row is None:
            return None

        return FailureRecord.model_validate_json(row[0])

    def list_all(self, limit: int = 100) -> list[FailureRecord]:
        """Retrieve the most recently captured failures."""

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        with self._get_connection() as connection:
            rows = connection.execute(
                """
                SELECT record_json
                FROM failures
                ORDER BY captured_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            FailureRecord.model_validate_json(row[0])
            for row in rows
        ]

    def count(self) -> int:
        """Return the total number of stored failures."""

        with self._get_connection() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM failures"
            ).fetchone()

        return int(row[0])
