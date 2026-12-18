
from types import SimpleNamespace

import pytest

from trace_to_eval.agent.agent import TraceableAgent


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none=True):
        return {
            "role": "assistant",
            "content": self.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in (self.tool_calls or [])
            ],
        }


class FakeCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        return next(self.responses)


class FakeClient:
    def __init__(self, responses):
        self.chat = SimpleNamespace(
            completions=FakeCompletions(responses)
        )


def make_response(content=None, tool_calls=None):
    message = FakeMessage(
        content=content,
        tool_calls=tool_calls,
    )

    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=message)
        ]
    )


def make_tool_call(name, arguments, call_id="call_1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=arguments,
        ),
    )


@pytest.mark.asyncio
async def test_agent_executes_calculator_tool():
    responses = [
        make_response(
            tool_calls=[
                make_tool_call(
                    "calculate",
                    '{"operation":"add","a":10,"b":5}',
                )
            ]
        ),
        make_response(content="The answer is 15."),
    ]

    client = FakeClient(responses)

    agent = TraceableAgent(client=client)

    result = await agent.run("What is 10 + 5?")

    assert result.success is True
    assert result.answer == "The answer is 15."
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].tool_name == "calculate"
    assert result.tool_calls[0].success is True
    assert result.iterations == 2


@pytest.mark.asyncio
async def test_agent_handles_tool_failure():
    responses = [
        make_response(
            tool_calls=[
                make_tool_call(
                    "calculate",
                    '{"operation":"divide","a":10,"b":0}',
                )
            ]
        ),
        make_response(content="Division by zero is not allowed."),
    ]

    client = FakeClient(responses)

    agent = TraceableAgent(client=client)

    result = await agent.run("Divide 10 by zero.")

    assert result.success is True
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].success is False
    assert "Division by zero" in result.tool_calls[0].result


@pytest.mark.asyncio
async def test_agent_returns_direct_answer():
    responses = [
        make_response(content="Hello! How can I help you?")
    ]

    client = FakeClient(responses)

    agent = TraceableAgent(client=client)

    result = await agent.run("Hello")

    assert result.success is True
    assert result.answer == "Hello! How can I help you?"
    assert result.tool_calls == []
    assert result.iterations == 1


@pytest.mark.asyncio
async def test_agent_stops_at_iteration_limit():
    responses = [
        make_response(
            tool_calls=[
                make_tool_call(
                    "calculate",
                    '{"operation":"add","a":1,"b":2}',
                    "call_1",
                )
            ]
        ),
        make_response(
            tool_calls=[
                make_tool_call(
                    "calculate",
                    '{"operation":"add","a":3,"b":4}',
                    "call_2",
                )
            ]
        ),
    ]

    client = FakeClient(responses)

    agent = TraceableAgent(
        client=client,
        max_iterations=2,
    )

    result = await agent.run("Keep calculating.")

    assert result.success is False
    assert result.iterations == 2
    assert len(result.tool_calls) == 2
