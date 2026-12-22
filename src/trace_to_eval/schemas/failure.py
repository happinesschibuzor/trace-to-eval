from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from trace_to_eval.schemas.agent import ToolExecution


class FailureRecord(BaseModel):
    """Structured record of an unsuccessful agent execution."""

    failure_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    message: str = Field(min_length=1)
    failure_type: str
    error_message: str

    expected_output: str | None = None
    actual_output: str | None = None

    tool_calls: list[ToolExecution] = Field(
        default_factory=list
    )

    iterations: int | None = None
    model: str | None = None
    session_id: str | None = None

    trace_id: str | None = None
    observation_id: str | None = None

    metadata: dict[str, Any] = Field(
        default_factory=dict
    )

    captured_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )
