
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class FailureEvaluationCaseRequest(BaseModel):
    """Human-verified information required to convert a failure."""

    name: str = Field(min_length=1)
    expected_output: str = Field(min_length=1)
    expected_tools: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)




class EvaluationCase(BaseModel):
    """A verified test case used to evaluate agent behavior."""

    case_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    name: str = Field(min_length=1)
    input: str = Field(min_length=1)

    expected_output: str = Field(min_length=1)

    expected_output_contains: list[str] = Field(
        default_factory=list
    )

    expected_tools: list[str] = Field(default_factory=list)

    source_failure_id: str | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )


    expected_tools: list[str] = Field(default_factory=list)

    source_failure_id: str | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )



class EvaluationResult(BaseModel):
    """The outcome of running an evaluation case against an agent."""

    result_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    run_id: str | None = None
    case_id: str
    actual_output: str

    passed: bool
    score: float = Field(ge=0.0, le=1.0)

    expected_output: str
    feedback: str

    expected_tools: list[str] = Field(default_factory=list)
    actual_tools: list[str] = Field(default_factory=list)

    model: str | None = None
    iterations: int | None = None

    evaluated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )


class EvaluationSummary(BaseModel):
    """Aggregate metrics for an evaluation run."""

    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)

    pass_rate: float = Field(ge=0.0, le=1.0)
    average_score: float = Field(ge=0.0, le=1.0)


class EvaluationRun(BaseModel):
    """Metadata and aggregate metrics for one evaluation execution."""

    run_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    model: str | None = None

    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)

    pass_rate: float = Field(ge=0.0, le=1.0)
    average_score: float = Field(ge=0.0, le=1.0)

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )


class QualityGateCheck(BaseModel):
    """One individual quality-gate condition."""

    name: str
    passed: bool

    actual_value: float | int | None = None
    required_value: float | int | None = None

    message: str


class QualityGateResult(BaseModel):
    """Complete result of evaluating an agent quality gate."""

    gate_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    passed: bool

    total_cases: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    average_score: float = Field(ge=0.0, le=1.0)

    regression_count: int | None = Field(
        default=None,
        ge=0,
    )

    checks: list[QualityGateCheck] = Field(
        default_factory=list
    )

    failure_reasons: list[str] = Field(
        default_factory=list
    )

    evaluated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )


class JudgeCriterionScore(BaseModel):
    """Score and reasoning for one LLM judge criterion."""

    criterion: str
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str


class LLMJudgeResult(BaseModel):
    """LLM-as-a-Judge evaluation for one agent response."""

    judge_result_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    case_id: str
    run_id: str | None = None

    judge_model: str
    overall_score: float = Field(ge=0.0, le=1.0)

    passed: bool
    scores: list[JudgeCriterionScore] = Field(
        default_factory=list
    )

    reasoning: str
    evaluated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )