
from uuid import uuid4

from trace_to_eval.evaluation.evaluators import evaluate_agent_response
from trace_to_eval.schemas.evaluation import (
    EvaluationCase,
    EvaluationResult,
    EvaluationRun,
    EvaluationSummary,
    LLMJudgeResult,
)


class EvaluationRunner:
    """Execute deterministic and LLM-judge evaluations."""

    def __init__(
        self,
        agent,
        evaluation_store=None,
        llm_judge=None,
    ) -> None:
        self.agent = agent
        self.evaluation_store = evaluation_store
        self.llm_judge = llm_judge

    async def _execute_case(
        self,
        case: EvaluationCase,
        run_id: str,
        use_judge: bool = False,
        context: str | None = None,
    ) -> tuple[EvaluationResult, LLMJudgeResult | None]:
        """Execute one case and optionally evaluate it with an LLM judge."""

        response = await self.agent.run(case.input)

        result = evaluate_agent_response(
            case,
            response,
            model=self.agent.model,
        )
        result.run_id = run_id

        # Persist deterministic results independently of judge evaluation.
        if self.evaluation_store is not None:
            self.evaluation_store.save_result(result)

        judge_result = None

        if use_judge:
            if self.llm_judge is None:
                raise ValueError(
                    "LLM judge must be configured to run judge evaluations."
                )

            judge_result = await self.llm_judge.evaluate(
                case=case,
                actual_output=response.answer,
                context=context,
                run_id=run_id,
            )

            # Persist the judge result after successful evaluation.
            if self.evaluation_store is not None:
                self.evaluation_store.save_judge_result(judge_result)

        return result, judge_result

    async def run_case(
        self,
        case: EvaluationCase,
        run_id: str | None = None,
    ) -> EvaluationResult:
        """Run one deterministic evaluation."""

        current_run_id = run_id or str(uuid4())

        result, _ = await self._execute_case(
            case=case,
            run_id=current_run_id,
        )

        self._save_run([result], current_run_id)

        return result

    async def run_case_with_judge(
        self,
        case: EvaluationCase,
        run_id: str | None = None,
        context: str | None = None,
    ) -> tuple[EvaluationResult, LLMJudgeResult]:
        """Run deterministic and LLM-judge evaluations for one case."""

        current_run_id = run_id or str(uuid4())

        result, judge_result = await self._execute_case(
            case=case,
            run_id=current_run_id,
            use_judge=True,
            context=context,
        )

        self._save_run([result], current_run_id)

        if judge_result is None:
            raise RuntimeError("LLM judge did not return a result.")

        return result, judge_result

    async def run_dataset(
        self,
        cases: list[EvaluationCase] | None = None,
        run_id: str | None = None,
    ) -> list[EvaluationResult]:
        """Run deterministic evaluations for a dataset."""

        if cases is None:
            if self.evaluation_store is None:
                raise ValueError(
                    "An evaluation store is required to load saved cases."
                )

            cases = self.evaluation_store.list_all(limit=10000)

        current_run_id = run_id or str(uuid4())
        results = []

        for case in cases:
            result, _ = await self._execute_case(
                case=case,
                run_id=current_run_id,
            )
            results.append(result)

        self._save_run(results, current_run_id)

        return results

    async def run_dataset_with_judge(
        self,
        cases: list[EvaluationCase] | None = None,
        run_id: str | None = None,
        contexts: dict[str, str] | None = None,
    ) -> tuple[list[EvaluationResult], list[LLMJudgeResult]]:
        """Run deterministic and judge evaluations for a dataset."""

        if self.llm_judge is None:
            raise ValueError(
                "LLMJudge must be configured to run judge evaluations."
            )

        if cases is None:
            if self.evaluation_store is None:
                raise ValueError(
                    "An evaluation store is required to load saved cases."
                )

            cases = self.evaluation_store.list_all(limit=10000)

        current_run_id = run_id or str(uuid4())
        contexts = contexts or {}

        results: list[EvaluationResult] = []
        judge_results: list[LLMJudgeResult] = []

        for case in cases:
            result, judge_result = await self._execute_case(
                case=case,
                run_id=current_run_id,
                use_judge=True,
                context=contexts.get(case.case_id),
            )

            results.append(result)

            if judge_result is not None:
                judge_results.append(judge_result)

        self._save_run(results, current_run_id)

        return results, judge_results

    def _save_run(
        self,
        results: list[EvaluationResult],
        run_id: str,
    ) -> EvaluationRun:
        """Calculate and persist aggregate metrics for an evaluation run."""

        summary = self.summarize(results)

        run = EvaluationRun(
            run_id=run_id,
            model=self.agent.model,
            total_cases=summary.total_cases,
            passed_cases=summary.passed_cases,
            failed_cases=summary.failed_cases,
            pass_rate=summary.pass_rate,
            average_score=summary.average_score,
        )

        if self.evaluation_store is not None:
            self.evaluation_store.save_run(run)

        return run

    @staticmethod
    def summarize(
        results: list[EvaluationResult],
    ) -> EvaluationSummary:
        """Calculate aggregate evaluation metrics."""

        total_cases = len(results)

        if total_cases == 0:
            return EvaluationSummary(
                total_cases=0,
                passed_cases=0,
                failed_cases=0,
                pass_rate=0.0,
                average_score=0.0,
            )

        passed_cases = sum(1 for result in results if result.passed)
        failed_cases = total_cases - passed_cases

        pass_rate = passed_cases / total_cases
        average_score = (
            sum(result.score for result in results) / total_cases
        )

        return EvaluationSummary(
            total_cases=total_cases,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            pass_rate=pass_rate,
            average_score=average_score,
        )
