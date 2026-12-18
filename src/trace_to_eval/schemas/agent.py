
from pydantic import BaseModel, Field


class AgentRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    session_id: str | None = None


class ToolExecution(BaseModel):
    tool_name: str
    arguments: dict
    result: str
    success: bool


class AgentResponse(BaseModel):
    answer: str
    tool_calls: list[ToolExecution] = Field(default_factory=list)
    iterations: int
    success: bool
