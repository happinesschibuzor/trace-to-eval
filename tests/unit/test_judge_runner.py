
from types import SimpleNamespace

import pytest

from trace_to_eval.evaluation.runner import EvaluationRunner
from trace_to_eval.schemas.evaluation import (
    EvaluationCase,
    LLMJudgeResult,
)


class FakeAgent:
    model = "test-agent-model"

    async def run(self, message):
        return SimpleNamespace(
            answer="4",
            tool_calls=[],
            iterations=1,
            success=True,
        )


class FakeJudge:
    async def evaluate(
        self,
        case,
        actual_output,
        context=None,
        run_id=None,
    ):
        return LLMJudgeResult(
            case_id=case.case_id,
            run_id=run_id,
            judge_model="test-judge-model",
            overall_score=1.0,
            passed=True,
            scores=[
                {
                    "criterion": "correctness",
                    "score": 1.0,
                    "reasoning": "Correct.",
                },
                {
                    "criterion": "relevance",
                    "score": 1.0,
                    "reasoning": "Relevant.",
                },
                {
                    "criterion": "completeness",
                    "score": 1.0,
                    "reasoning": "Complete.",
                },
                {
                    "criterion": "groundedness",
                    "score": 1.0,
                    "reasoning": "Grounded.",
                },
            ],
            reasoning="The answer is correct.",
        )


@pytest.fixture
def evaluation_case():
    return EvaluationCase(
        name="Arithmetic test",
        input="What is 2 + 2?",
        expected_output="4",
    )


@pytest.mark.asyncio
async def test_run_case_remains_deterministic(
    evaluation_case,
):
    runner = EvaluationRunner(
        agent=FakeAgent(),
    )

    result = await runner.run_case(evaluation_case)

    assert result.case_id == evaluation_case.case_id
    assert result.actual_output == "4"
    assert result.passed is True


@pytest.mark.asyncio
async def test_run_case_with_judge_returns_both_results(
    evaluation_case,
):
    runner = EvaluationRunner(
        agent=FakeAgent(),
        llm_judge=FakeJudge(),
    )

    result, judge_result = await runner.run_case_with_judge(
        evaluation_case,
    )

    assert result.case_id == evaluation_case.case_id
    assert result.passed is True

    assert isinstance(judge_result, LLMJudgeResult)
    assert judge_result.case_id == evaluation_case.case_id
    assert judge_result.passed is True


@pytest.mark.asyncio
async def test_judge_and_deterministic_results_share_run_id(
    evaluation_case,
):
    runner = EvaluationRunner(
        agent=FakeAgent(),
        llm_judge=FakeJudge(),
    )

    result, judge_result = await runner.run_case_with_judge(
        evaluation_case,
        run_id="shared-run-123",
    )

    assert result.run_id == "shared-run-123"
    assert judge_result.run_id == "shared-run-123"


@pytest.mark.asyncio
async def test_run_case_with_judge_requires_configured_judge(
    evaluation_case,
):
    runner = EvaluationRunner(
        agent=FakeAgent(),
    )

    with pytest.raises(
        ValueError,
        match="LLM judge must be configured",
    ):
        await runner.run_case_with_judge(evaluation_case)


@pytest.mark.asyncio
async def test_run_dataset_with_judge_returns_both_result_lists():
    cases = [
        EvaluationCase(
            name="First arithmetic test",
            input="What is 2 + 2?",
            expected_output="4",
        ),
        EvaluationCase(
            name="Second arithmetic test",
            input="What is 2 + 2?",
            expected_output="4",
        ),
    ]

    runner = EvaluationRunner(
        agent=FakeAgent(),
        llm_judge=FakeJudge(),
    )

    results, judge_results = (
        await runner.run_dataset_with_judge(cases)
    )

    assert len(results) == 2
    assert len(judge_results) == 2

    assert all(result.passed for result in results)
    assert all(result.passed for result in judge_results)

    assert results[0].run_id == results[1].run_id
    assert judge_results[0].run_id == judge_results[1].run_id


@pytest.mark.asyncio
async def test_judge_failure_does_not_change_deterministic_result(
    evaluation_case,
):
    class FailingJudge:
        async def evaluate(self, **kwargs):
            raise RuntimeError("Judge service unavailable")

    runner = EvaluationRunner(
        agent=FakeAgent(),
        llm_judge=FailingJudge(),
    )

    with pytest.raises(
        RuntimeError,
        match="Judge service unavailable",
    ):
        await runner.run_case_with_judge(evaluation_case)

    # The judge failure does not alter the deterministic
    # evaluator or its result calculation.
    from trace_to_eval.evaluation.evaluators import (
        evaluate_agent_response,
    )

    response = await FakeAgent().run(evaluation_case.input)

    deterministic_result = evaluate_agent_response(
        case=evaluation_case,
        response=response,
        model=FakeAgent.model,
    )

    assert deterministic_result.passed is True
