
from unittest.mock import AsyncMock

import pytest

from trace_to_eval.evaluation.runner import EvaluationRunner
from trace_to_eval.schemas.agent import AgentResponse, ToolExecution
from trace_to_eval.schemas.evaluation import (
    EvaluationCase,
    EvaluationResult,
)
from trace_to_eval.storage.evaluation_store import (
    SQLiteEvaluationStore,
)


@pytest.fixture
def evaluation_case():
    return EvaluationCase(
        name="Calculator evaluation",
        input="What is 2 + 2?",
        expected_output="4",
        expected_tools=["calculator"],
    )


@pytest.fixture
def mock_agent():
    agent = AsyncMock()
    agent.model = "gpt-4o-mini"
    agent.run.return_value = AgentResponse(
        answer="4",
        tool_calls=[
            ToolExecution(
                tool_name="calculator",
                arguments={"expression": "2 + 2"},
                result="4",
                success=True,
            )
        ],
        iterations=2,
        success=True,
    )
    return agent


@pytest.fixture
def evaluation_store(tmp_path):
    return SQLiteEvaluationStore(
        tmp_path / "evaluation_cases.db"
    )


@pytest.mark.asyncio
async def test_runner_executes_agent(evaluation_case, mock_agent):
    runner = EvaluationRunner(mock_agent)

    result = await runner.run_case(evaluation_case)

    mock_agent.run.assert_awaited_once_with(
        "What is 2 + 2?"
    )
    assert result.passed is True
    assert result.score == 1.0
    assert result.actual_output == "4"
    assert result.model == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_runner_returns_failed_evaluation(
    evaluation_case,
    mock_agent,
):
    mock_agent.run.return_value = AgentResponse(
        answer="5",
        tool_calls=[],
        iterations=1,
        success=True,
    )

    runner = EvaluationRunner(mock_agent)

    result = await runner.run_case(evaluation_case)

    assert result.passed is False
    assert result.score == 0.0
    assert result.actual_output == "5"
    assert "calculator" in result.feedback


@pytest.mark.asyncio
async def test_runner_propagates_agent_exception(
    evaluation_case,
    mock_agent,
):
    mock_agent.run.side_effect = RuntimeError(
        "Agent execution failed."
    )

    runner = EvaluationRunner(mock_agent)

    with pytest.raises(
        RuntimeError,
        match="Agent execution failed.",
    ):
        await runner.run_case(evaluation_case)


@pytest.mark.asyncio
async def test_runner_executes_supplied_dataset(
    evaluation_case,
    mock_agent,
):
    second_case = EvaluationCase(
        name="Second calculator test",
        input="What is 3 + 3?",
        expected_output="6",
    )

    mock_agent.run.side_effect = [
        AgentResponse(
            answer="4",
            tool_calls=[
                ToolExecution(
                    tool_name="calculator",
                    arguments={},
                    result="4",
                    success=True,
                )
            ],
            iterations=1,
            success=True,
        ),
        AgentResponse(
            answer="6",
            tool_calls=[],
            iterations=1,
            success=True,
        ),
    ]

    runner = EvaluationRunner(mock_agent)

    results = await runner.run_dataset(
        [evaluation_case, second_case]
    )

    assert len(results) == 2
    assert all(result.passed for result in results)
    assert mock_agent.run.await_count == 2


@pytest.mark.asyncio
async def test_runner_executes_stored_dataset(
    evaluation_case,
    mock_agent,
    evaluation_store,
):
    evaluation_store.save(evaluation_case)

    runner = EvaluationRunner(
        mock_agent,
        evaluation_store=evaluation_store,
    )

    results = await runner.run_dataset()

    assert len(results) == 1
    assert results[0].passed is True


@pytest.mark.asyncio
async def test_runner_requires_store_for_saved_dataset(
    mock_agent,
):
    runner = EvaluationRunner(mock_agent)

    with pytest.raises(ValueError, match="evaluation store"):
        await runner.run_dataset()


def test_runner_summarizes_results(mock_agent):
    runner = EvaluationRunner(mock_agent)

    results = [
        EvaluationResult(
            case_id="case-1",
            actual_output="4",
            passed=True,
            score=1.0,
            expected_output="4",
            feedback="Matched.",
        ),
        EvaluationResult(
            case_id="case-2",
            actual_output="5",
            passed=False,
            score=0.0,
            expected_output="6",
            feedback="Did not match.",
        ),
    ]

    summary = runner.summarize(results)

    assert summary.total_cases == 2
    assert summary.passed_cases == 1
    assert summary.failed_cases == 1
    assert summary.pass_rate == 0.5
    assert summary.average_score == 0.5


def test_runner_summarizes_empty_results(mock_agent):
    runner = EvaluationRunner(mock_agent)

    summary = runner.summarize([])

    assert summary.total_cases == 0
    assert summary.passed_cases == 0
    assert summary.failed_cases == 0
    assert summary.pass_rate == 0.0
    assert summary.average_score == 0.0



@pytest.mark.asyncio
async def test_runner_persists_single_case_result(
    evaluation_case,
    mock_agent,
    evaluation_store,
):
    runner = EvaluationRunner(
        agent=mock_agent,
        evaluation_store=evaluation_store,
    )

    result = await runner.run_case(evaluation_case)

    assert evaluation_store.count_results() == 1

    saved_result = evaluation_store.get_result(result.result_id)

    assert saved_result is not None
    assert saved_result.case_id == evaluation_case.case_id
    assert saved_result.actual_output == result.actual_output


@pytest.mark.asyncio
async def test_runner_persists_all_dataset_results(
    evaluation_case,
    mock_agent,
    evaluation_store,
):
    second_case = EvaluationCase(
        name="Second calculator test",
        input="What is 5 + 5?",
        expected_output="10",
        expected_tools=["calculator"],
    )

    runner = EvaluationRunner(
        agent=mock_agent,
        evaluation_store=evaluation_store,
    )

    results = await runner.run_dataset(
        cases=[evaluation_case, second_case]
    )

    assert len(results) == 2
    assert evaluation_store.count_results() == 2

    saved_results = evaluation_store.list_results()

    assert {result.case_id for result in saved_results} == {
        evaluation_case.case_id,
        second_case.case_id,
    }



# --------------------------------------------------
# Evaluation run tracking tests
# --------------------------------------------------


@pytest.mark.asyncio
async def test_dataset_results_share_same_run_id(
    evaluation_case,
    mock_agent,
    evaluation_store,
):
    second_case = EvaluationCase(
        name="Second calculator test",
        input="What is 5 + 5?",
        expected_output="10",
    )

    runner = EvaluationRunner(
        mock_agent,
        evaluation_store=evaluation_store,
    )

    results = await runner.run_dataset(
        [evaluation_case, second_case]
    )

    run_ids = {result.run_id for result in results}

    assert len(run_ids) == 1
    assert None not in run_ids


@pytest.mark.asyncio
async def test_dataset_execution_persists_run_metadata(
    evaluation_case,
    mock_agent,
    evaluation_store,
):
    runner = EvaluationRunner(
        mock_agent,
        evaluation_store=evaluation_store,
    )

    results = await runner.run_dataset([evaluation_case])

    run_id = results[0].run_id
    run = evaluation_store.get_run(run_id)

    assert run is not None
    assert run.total_cases == 1
    assert run.passed_cases == 1
    assert run.failed_cases == 0
    assert run.pass_rate == 1.0
    assert run.average_score == 1.0
    assert run.model == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_individual_case_execution_creates_own_run(
    evaluation_case,
    mock_agent,
    evaluation_store,
):
    runner = EvaluationRunner(
        mock_agent,
        evaluation_store=evaluation_store,
    )

    first_result = await runner.run_case(evaluation_case)
    second_result = await runner.run_case(evaluation_case)

    assert first_result.run_id is not None
    assert second_result.run_id is not None
    assert first_result.run_id != second_result.run_id

    first_run = evaluation_store.get_run(first_result.run_id)
    second_run = evaluation_store.get_run(second_result.run_id)

    assert first_run is not None
    assert second_run is not None
    assert first_run.total_cases == 1
    assert second_run.total_cases == 1


@pytest.mark.asyncio
async def test_dataset_run_metrics_match_results(
    evaluation_case,
    mock_agent,
    evaluation_store,
):
    second_case = EvaluationCase(
        name="Incorrect answer test",
        input="What is 3 + 3?",
        expected_output="6",
    )

    mock_agent.run.side_effect = [
        AgentResponse(
            answer="4",
            tool_calls=[
                ToolExecution(
                    tool_name="calculator",
                    arguments={},
                    result="4",
                    success=True,
                )
            ],
            iterations=1,
            success=True,
        ),
        AgentResponse(
            answer="5",
            tool_calls=[],
            iterations=1,
            success=True,
        ),
    ]

    runner = EvaluationRunner(
        mock_agent,
        evaluation_store=evaluation_store,
    )

    results = await runner.run_dataset(
        [evaluation_case, second_case]
    )

    run = evaluation_store.get_run(results[0].run_id)

    assert run is not None
    assert run.total_cases == len(results)
    assert run.passed_cases == sum(
        result.passed for result in results
    )
    assert run.failed_cases == sum(
        not result.passed for result in results
    )
    assert run.average_score == pytest.approx(
        sum(result.score for result in results) / len(results)
    )


@pytest.mark.asyncio
async def test_empty_dataset_creates_empty_run(
    mock_agent,
    evaluation_store,
):
    runner = EvaluationRunner(
        mock_agent,
        evaluation_store=evaluation_store,
    )

    results = await runner.run_dataset([])

    assert results == []

    runs = evaluation_store.list_runs()

    assert len(runs) == 1
    assert runs[0].total_cases == 0
    assert runs[0].passed_cases == 0
    assert runs[0].failed_cases == 0
    assert runs[0].pass_rate == 0.0
    assert runs[0].average_score == 0.0
