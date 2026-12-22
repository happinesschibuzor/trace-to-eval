
import sqlite3
from pathlib import Path

from trace_to_eval.schemas.evaluation import (
    EvaluationCase,
    EvaluationResult,
    EvaluationRun,
    LLMJudgeResult,
)


class SQLiteEvaluationStore:
    """Persist evaluation cases, results, runs, and judge results."""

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
                CREATE TABLE IF NOT EXISTS evaluation_cases (
                    case_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    case_json TEXT NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_results (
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
                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    run_id TEXT PRIMARY KEY,
                    model TEXT,
                    total_cases INTEGER NOT NULL,
                    passed_cases INTEGER NOT NULL,
                    failed_cases INTEGER NOT NULL,
                    pass_rate REAL NOT NULL,
                    average_score REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    run_json TEXT NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_judge_results (
                    judge_result_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL,
                    run_id TEXT,
                    overall_score REAL NOT NULL,
                    passed INTEGER NOT NULL,
                    evaluated_at TEXT NOT NULL,
                    result_json TEXT NOT NULL
                )
                """
            )

            # Migrate existing deterministic result databases.
            result_columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(evaluation_results)"
                ).fetchall()
            }

            if "run_id" not in result_columns:
                connection.execute(
                    """
                    ALTER TABLE evaluation_results
                    ADD COLUMN run_id TEXT
                    """
                )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_evaluation_results_case_id
                ON evaluation_results (case_id)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_evaluation_results_run_id
                ON evaluation_results (run_id)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_evaluation_runs_created_at
                ON evaluation_runs (created_at)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_llm_judge_results_case_id
                ON llm_judge_results (case_id)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_llm_judge_results_run_id
                ON llm_judge_results (run_id)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_llm_judge_results_evaluated_at
                ON llm_judge_results (evaluated_at)
                """
            )

    def save(self, case: EvaluationCase) -> None:
        """Save an evaluation case."""

        with self._get_connection() as connection:
            connection.execute(
                """
                INSERT INTO evaluation_cases (
                    case_id,
                    name,
                    created_at,
                    case_json
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    case.case_id,
                    case.name,
                    case.created_at.isoformat(),
                    case.model_dump_json(),
                ),
            )

    def get(self, case_id: str) -> EvaluationCase | None:
        """Retrieve an evaluation case by its ID."""

        with self._get_connection() as connection:
            row = connection.execute(
                """
                SELECT case_json
                FROM evaluation_cases
                WHERE case_id = ?
                """,
                (case_id,),
            ).fetchone()

        if row is None:
            return None

        return EvaluationCase.model_validate_json(row[0])

    def list_all(
        self,
        limit: int = 100,
    ) -> list[EvaluationCase]:
        """Retrieve the most recently created evaluation cases."""

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        with self._get_connection() as connection:
            rows = connection.execute(
                """
                SELECT case_json
                FROM evaluation_cases
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            EvaluationCase.model_validate_json(row[0])
            for row in rows
        ]

    def delete(self, case_id: str) -> bool:
        """Delete an evaluation case. Return whether it existed."""

        with self._get_connection() as connection:
            cursor = connection.execute(
                """
                DELETE FROM evaluation_cases
                WHERE case_id = ?
                """,
                (case_id,),
            )

        return cursor.rowcount > 0

    def count(self) -> int:
        """Return the total number of evaluation cases."""

        with self._get_connection() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM evaluation_cases"
            ).fetchone()

        return int(row[0])

    def save_result(self, result: EvaluationResult) -> None:
        """Persist a deterministic evaluation result."""

        with self._get_connection() as connection:
            connection.execute(
                """
                INSERT INTO evaluation_results (
                    result_id,
                    case_id,
                    passed,
                    score,
                    evaluated_at,
                    result_json,
                    run_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.result_id,
                    result.case_id,
                    int(result.passed),
                    result.score,
                    result.evaluated_at.isoformat(),
                    result.model_dump_json(),
                    result.run_id,
                ),
            )

    def get_result(
        self,
        result_id: str,
    ) -> EvaluationResult | None:
        """Retrieve a deterministic result by its ID."""

        with self._get_connection() as connection:
            row = connection.execute(
                """
                SELECT result_json
                FROM evaluation_results
                WHERE result_id = ?
                """,
                (result_id,),
            ).fetchone()

        if row is None:
            return None

        return EvaluationResult.model_validate_json(row[0])

    def list_results(
        self,
        limit: int = 100,
    ) -> list[EvaluationResult]:
        """Retrieve the most recently evaluated results."""

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        with self._get_connection() as connection:
            rows = connection.execute(
                """
                SELECT result_json
                FROM evaluation_results
                ORDER BY evaluated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            EvaluationResult.model_validate_json(row[0])
            for row in rows
        ]

    def list_results_for_case(
        self,
        case_id: str,
        limit: int = 100,
    ) -> list[EvaluationResult]:
        """Retrieve recent deterministic results for one case."""

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        with self._get_connection() as connection:
            rows = connection.execute(
                """
                SELECT result_json
                FROM evaluation_results
                WHERE case_id = ?
                ORDER BY evaluated_at DESC
                LIMIT ?
                """,
                (case_id, limit),
            ).fetchall()

        return [
            EvaluationResult.model_validate_json(row[0])
            for row in rows
        ]

    def count_results(self) -> int:
        """Return the total number of deterministic results."""

        with self._get_connection() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM evaluation_results"
            ).fetchone()

        return int(row[0])

    def save_run(self, run: EvaluationRun) -> None:
        """Persist evaluation run metadata."""

        with self._get_connection() as connection:
            connection.execute(
                """
                INSERT INTO evaluation_runs (
                    run_id,
                    model,
                    total_cases,
                    passed_cases,
                    failed_cases,
                    pass_rate,
                    average_score,
                    created_at,
                    run_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.model,
                    run.total_cases,
                    run.passed_cases,
                    run.failed_cases,
                    run.pass_rate,
                    run.average_score,
                    run.created_at.isoformat(),
                    run.model_dump_json(),
                ),
            )

    def get_run(self, run_id: str) -> EvaluationRun | None:
        """Retrieve an evaluation run by its ID."""

        with self._get_connection() as connection:
            row = connection.execute(
                """
                SELECT run_json
                FROM evaluation_runs
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()

        if row is None:
            return None

        return EvaluationRun.model_validate_json(row[0])

    def list_runs(
        self,
        limit: int = 100,
    ) -> list[EvaluationRun]:
        """Retrieve the most recently created evaluation runs."""

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        with self._get_connection() as connection:
            rows = connection.execute(
                """
                SELECT run_json
                FROM evaluation_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            EvaluationRun.model_validate_json(row[0])
            for row in rows
        ]

    def list_results_for_run(
        self,
        run_id: str,
        limit: int = 10000,
    ) -> list[EvaluationResult]:
        """Retrieve deterministic results belonging to one run."""

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        with self._get_connection() as connection:
            rows = connection.execute(
                """
                SELECT result_json
                FROM evaluation_results
                WHERE run_id = ?
                ORDER BY evaluated_at ASC
                LIMIT ?
                """,
                (run_id, limit),
            ).fetchall()

        return [
            EvaluationResult.model_validate_json(row[0])
            for row in rows
        ]

    def save_judge_result(
        self,
        result: LLMJudgeResult,
    ) -> None:
        """Persist an LLM judge evaluation result."""

        with self._get_connection() as connection:
            connection.execute(
                """
                INSERT INTO llm_judge_results (
                    judge_result_id,
                    case_id,
                    run_id,
                    overall_score,
                    passed,
                    evaluated_at,
                    result_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.judge_result_id,
                    result.case_id,
                    result.run_id,
                    result.overall_score,
                    int(result.passed),
                    result.evaluated_at.isoformat(),
                    result.model_dump_json(),
                ),
            )

    def get_judge_result(
        self,
        judge_result_id: str,
    ) -> LLMJudgeResult | None:
        """Retrieve an LLM judge result by its ID."""

        with self._get_connection() as connection:
            row = connection.execute(
                """
                SELECT result_json
                FROM llm_judge_results
                WHERE judge_result_id = ?
                """,
                (judge_result_id,),
            ).fetchone()

        if row is None:
            return None

        return LLMJudgeResult.model_validate_json(row[0])

    def list_judge_results(
        self,
        limit: int = 100,
        run_id: str | None = None,
        case_id: str | None = None,
    ) -> list[LLMJudgeResult]:
        """Retrieve judge results with optional run and case filters."""

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        query = """
            SELECT result_json
            FROM llm_judge_results
        """

        conditions = []
        parameters = []

        if run_id is not None:
            conditions.append("run_id = ?")
            parameters.append(run_id)

        if case_id is not None:
            conditions.append("case_id = ?")
            parameters.append(case_id)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY evaluated_at DESC LIMIT ?"
        parameters.append(limit)

        with self._get_connection() as connection:
            rows = connection.execute(
                query,
                parameters,
            ).fetchall()

        return [
            LLMJudgeResult.model_validate_json(row[0])
            for row in rows
        ]

    def list_judge_results_for_run(
        self,
        run_id: str,
        limit: int = 10000,
    ) -> list[LLMJudgeResult]:
        """Retrieve all judge results belonging to one run."""

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        return self.list_judge_results(
            limit=limit,
            run_id=run_id,
        )

    def list_judge_results_for_case(
        self,
        case_id: str,
        limit: int = 100,
    ) -> list[LLMJudgeResult]:
        """Retrieve recent judge results for one case."""

        if limit < 1:
            raise ValueError("limit must be at least 1.")

        return self.list_judge_results(
            limit=limit,
            case_id=case_id,
        )

    def delete_judge_result(
        self,
        judge_result_id: str,
    ) -> bool:
        """Delete a judge result and return whether it existed."""

        with self._get_connection() as connection:
            cursor = connection.execute(
                """
                DELETE FROM llm_judge_results
                WHERE judge_result_id = ?
                """,
                (judge_result_id,),
            )

        return cursor.rowcount > 0

    def count_judge_results(self) -> int:
        """Return the total number of persisted judge results."""

        with self._get_connection() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM llm_judge_results"
            ).fetchone()

        return int(row[0])
