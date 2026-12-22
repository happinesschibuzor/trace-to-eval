
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from trace_to_eval.evaluation.llm_judge import LLMJudge
from trace_to_eval.schemas.evaluation import (
    EvaluationCase,
    LLMJudgeResult,
)


def make_case() -> EvaluationCase:
    """Create a verified evaluation case for testing."""

    return EvaluationCase(
        name="Basic arithmetic",
        input="What is 2 + 2?",
        expected_output="4",
        expected_tools=["calculator"],
    )


def make_assessment(
    scores: list[dict] | None = None,
) -> dict:
    """Create a valid LLM judge assessment."""

    if scores is None:
        scores = [
            {
                "criterion": "correctness",
                "score": 1.0,
                "reasoning": "The answer is correct.",
            },
            {
                "criterion": "relevance",
                "score": 1.0,
                "reasoning": "The response addresses the question.",
            },
            {
                "criterion": "completeness",
                "score": 1.0,
                "reasoning": "The response provides the required answer.",
            },
            {
                "criterion": "groundedness",
                "score": 1.0,
                "reasoning": "The response is supported by the evidence.",
            },
        ]

    return {
        "scores": scores,
        "reasoning": "The response satisfies all evaluation criteria.",
    }


class FakeCompletions:
    """Mock the OpenAI chat completions endpoint."""

    def __init__(self, content: str | None):
        self.content = content
        self.call_arguments = None

    async def create(self, **kwargs):
        self.call_arguments = kwargs

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=self.content
                    )
                )
            ]
        )


class FakeOpenAIClient:
    """Mock asynchronous OpenAI client."""

    def __init__(self, content: str | None):
        self.chat = SimpleNamespace(
            completions=FakeCompletions(content)
        )


@pytest.fixture
def valid_judge_response() -> str:
    """Return a valid JSON assessment."""

    return json.dumps(make_assessment())


@pytest.fixture
def judge(valid_judge_response):
    """Create a judge using a mocked OpenAI client."""

    client = FakeOpenAIClient(valid_judge_response)

    return LLMJudge(
        model="test-judge-model",
        client=client,
    )


@pytest.mark.asyncio
async def test_judge_returns_valid_result(
    judge,
):
    case = make_case()

    result = await judge.evaluate(
        case=case,
        actual_output="4",
    )

    assert isinstance(result, LLMJudgeResult)
    assert result.case_id == case.case_id
    assert result.judge_model == "test-judge-model"
    assert result.overall_score == 1.0
    assert result.passed is True
    assert len(result.scores) == 4
    assert result.reasoning


@pytest.mark.asyncio
async def test_judge_calculates_average_score():
    scores = make_assessment()["scores"]

    scores[0]["score"] = 1.0
    scores[1]["score"] = 0.8
    scores[2]["score"] = 0.6
    scores[3]["score"] = 0.8

    client = FakeOpenAIClient(
        json.dumps(make_assessment(scores))
    )

    judge = LLMJudge(client=client)

    result = await judge.evaluate(
        case=make_case(),
        actual_output="4",
    )

    assert result.overall_score == pytest.approx(0.8)
    assert result.passed is True


@pytest.mark.asyncio
async def test_judge_fails_below_pass_threshold():
    scores = make_assessment()["scores"]

    for item in scores:
        item["score"] = 0.5

    client = FakeOpenAIClient(
        json.dumps(make_assessment(scores))
    )

    judge = LLMJudge(
        pass_threshold=0.8,
        client=client,
    )

    result = await judge.evaluate(
        case=make_case(),
        actual_output="Incorrect answer",
    )

    assert result.overall_score == 0.5
    assert result.passed is False


@pytest.mark.asyncio
async def test_judge_preserves_run_id():
    client = FakeOpenAIClient(
        json.dumps(make_assessment())
    )

    judge = LLMJudge(client=client)

    result = await judge.evaluate(
        case=make_case(),
        actual_output="4",
        run_id="test-run-123",
    )

    assert result.run_id == "test-run-123"


@pytest.mark.asyncio
async def test_judge_passes_context_to_openai(judge):
    await judge.evaluate(
        case=make_case(),
        actual_output="4",
        context="The calculator returned 4.",
    )

    arguments = (
        judge.client.chat.completions.call_arguments
    )

    assert arguments is not None
    assert arguments["model"] == "test-judge-model"
    assert arguments["temperature"] == 0
    assert arguments["response_format"] == {
        "type": "json_object"
    }

    prompt = arguments["messages"][1]["content"]

    assert "The calculator returned 4." in prompt


@pytest.mark.asyncio
async def test_judge_rejects_empty_response():
    client = FakeOpenAIClient(None)
    judge = LLMJudge(client=client)

    with pytest.raises(
        ValueError,
        match="empty response",
    ):
        await judge.evaluate(
            case=make_case(),
            actual_output="4",
        )


@pytest.mark.asyncio
async def test_judge_rejects_malformed_json():
    client = FakeOpenAIClient(
        '{"scores": invalid json}'
    )

    judge = LLMJudge(client=client)

    with pytest.raises(ValidationError):
        await judge.evaluate(
            case=make_case(),
            actual_output="4",
        )


@pytest.mark.asyncio
async def test_judge_rejects_missing_criteria():
    scores = make_assessment()["scores"][:3]

    client = FakeOpenAIClient(
        json.dumps(make_assessment(scores))
    )

    judge = LLMJudge(client=client)

    with pytest.raises(ValidationError):
        await judge.evaluate(
            case=make_case(),
            actual_output="4",
        )


@pytest.mark.asyncio
async def test_judge_rejects_duplicate_criteria():
    scores = make_assessment()["scores"]

    scores[3]["criterion"] = "correctness"

    client = FakeOpenAIClient(
        json.dumps(make_assessment(scores))
    )

    judge = LLMJudge(client=client)

    with pytest.raises(
        ValueError,
        match="Invalid judge criteria",
    ):
        await judge.evaluate(
            case=make_case(),
            actual_output="4",
        )


@pytest.mark.asyncio
async def test_judge_rejects_invalid_score():
    scores = make_assessment()["scores"]

    scores[0]["score"] = 1.5

    client = FakeOpenAIClient(
        json.dumps(make_assessment(scores))
    )

    judge = LLMJudge(client=client)

    with pytest.raises(ValidationError):
        await judge.evaluate(
            case=make_case(),
            actual_output="4",
        )


def test_judge_rejects_invalid_pass_threshold():
    with pytest.raises(
        ValueError,
        match="pass_threshold",
    ):
        LLMJudge(
            pass_threshold=1.5,
            client=FakeOpenAIClient(
                json.dumps(make_assessment())
            ),
        )
