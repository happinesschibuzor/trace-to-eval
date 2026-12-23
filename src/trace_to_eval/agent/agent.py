import json
import logging
from typing import Any

from openai import AsyncOpenAI

from trace_to_eval.agent.tool_definitions import TOOLS
from trace_to_eval.agent.tools import execute_tool
from trace_to_eval.config import get_settings
from trace_to_eval.instrumentation.tracing import trace_operation
from trace_to_eval.schemas.agent import (
    AgentResponse,
    ToolExecution,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are an AI assistant with access to tools.

Rules:
1. Use the calculator for arithmetic calculations.
2. Use the knowledge base for employee policy questions.
3. Never invent results from tool executions.
4. If a tool fails, explain the failure honestly.
5. Provide a concise and accurate final answer.
"""


class TraceableAgent:
    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        model: str = "gpt-4o-mini",
        max_iterations: int = 5,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        settings = get_settings()

        self.client = client or AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = model
        self.max_iterations = max_iterations

    async def run(self, message: str) -> AgentResponse:
        """Execute an agent request inside an observability span."""

        with trace_operation(
            name="agent.run",
            metadata={
                "agent.model": self.model,
                "agent.max_iterations": self.max_iterations,
            },
        ):
            return await self._run(message)

    async def _run(self, message: str) -> AgentResponse:
        """Execute the agent's LLM and tool-calling loop."""

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": message,
            },
        ]

        executions: list[ToolExecution] = []

        for iteration in range(1, self.max_iterations + 1):
            with trace_operation(
                name="llm.request",
                metadata={
                    "llm.model": self.model,
                    "agent.iteration": iteration,
                },
            ):
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=TOOLS,
                    tool_choice="auto",
                    temperature=0,
                )

            assistant_message = response.choices[0].message

            if not assistant_message.tool_calls:
                return AgentResponse(
                    answer=assistant_message.content or "",
                    tool_calls=executions,
                    iterations=iteration,
                    success=True,
                )

            messages.append(assistant_message.model_dump(exclude_none=True))

            for tool_call in assistant_message.tool_calls:
                tool_name = tool_call.function.name
                arguments: dict[str, Any] = {}

                try:
                    with trace_operation(
                        name="tool.execute",
                        metadata={
                            "tool.name": tool_name,
                            "agent.iteration": iteration,
                        },
                    ):
                        arguments = json.loads(tool_call.function.arguments)

                        result = execute_tool(
                            tool_name,
                            arguments,
                        )

                        result_text = json.dumps(result)

                    executions.append(
                        ToolExecution(
                            tool_name=tool_name,
                            arguments=arguments,
                            result=result_text,
                            success=True,
                        )
                    )

                except (ValueError, TypeError, KeyError) as exc:
                    logger.warning(
                        "Tool execution failed: %s",
                        tool_name,
                        exc_info=True,
                    )

                    result_text = json.dumps(
                        {
                            "error": str(exc),
                            "tool": tool_name,
                        }
                    )

                    executions.append(
                        ToolExecution(
                            tool_name=tool_name,
                            arguments=arguments,
                            result=result_text,
                            success=False,
                        )
                    )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result_text,
                    }
                )

        return AgentResponse(
            answer=("Agent stopped because the maximum iteration limit was reached."),
            tool_calls=executions,
            iterations=self.max_iterations,
            success=False,
        )
