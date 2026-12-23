from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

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
        self.chat = SimpleNamespace(completions=FakeCompletions(responses))


def make_response(content=None, tool_calls=None):
    message = FakeMessage(
        content=content,
        tool_calls=tool_calls,
    )

    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_tool_call(name, arguments, call_id="call_1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=name,
            arguments=arguments,
        ),
    )


@pytest.fixture
def otel_agent_tracing(monkeypatch):
    """Provide an isolated in-memory OpenTelemetry provider."""

    exporter = InMemorySpanExporter()
    provider = TracerProvider()

    provider.add_span_processor(SimpleSpanProcessor(exporter))

    monkeypatch.setattr(
        "trace_to_eval.instrumentation.tracing.get_tracer_provider",
        lambda: provider,
    )

    monkeypatch.setattr(
        "trace_to_eval.instrumentation.tracing.get_tracing_client",
        lambda: None,
    )

    yield exporter

    provider.shutdown()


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
    responses = [make_response(content="Hello! How can I help you?")]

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


@pytest.mark.asyncio
async def test_agent_creates_nested_spans_for_direct_answer(
    otel_agent_tracing,
):
    client = FakeClient([make_response(content="Hello!")])

    agent = TraceableAgent(client=client)
    result = await agent.run("Hello")

    assert result.success is True

    spans = otel_agent_tracing.get_finished_spans()

    assert len(spans) == 2

    agent_span = next(span for span in spans if span.name == "agent.run")

    llm_span = next(span for span in spans if span.name == "llm.request")

    assert agent_span.parent is None
    assert llm_span.parent.span_id == agent_span.context.span_id
    assert llm_span.context.trace_id == agent_span.context.trace_id


@pytest.mark.asyncio
async def test_agent_creates_nested_spans_for_tool_execution(
    otel_agent_tracing,
):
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

    spans = otel_agent_tracing.get_finished_spans()

    agent_span = next(span for span in spans if span.name == "agent.run")

    llm_spans = [span for span in spans if span.name == "llm.request"]

    tool_spans = [span for span in spans if span.name == "tool.execute"]

    assert len(llm_spans) == 2
    assert len(tool_spans) == 1

    assert agent_span.parent is None

    for span in llm_spans + tool_spans:
        assert span.parent.span_id == agent_span.context.span_id
        assert span.context.trace_id == agent_span.context.trace_id

    assert tool_spans[0].attributes["tool.name"] == "calculate"


@pytest.mark.asyncio
async def test_agent_records_llm_request_failure(
    monkeypatch,
    otel_agent_tracing,
):
    from opentelemetry.trace import StatusCode

    class FailingCompletions:
        async def create(self, **kwargs):
            raise RuntimeError("LLM request failed")

    client = FakeClient([])
    client.chat.completions = FailingCompletions()

    agent = TraceableAgent(client=client)

    with pytest.raises(RuntimeError, match="LLM request failed"):
        await agent.run("Test failed request")

    spans = otel_agent_tracing.get_finished_spans()

    agent_span = next(span for span in spans if span.name == "agent.run")

    llm_span = next(span for span in spans if span.name == "llm.request")

    assert agent_span.status.status_code == StatusCode.ERROR
    assert llm_span.status.status_code == StatusCode.ERROR

    assert agent_span.attributes["error.type"] == "RuntimeError"
    assert llm_span.attributes["error.type"] == "RuntimeError"

    assert llm_span.parent.span_id == agent_span.context.span_id
    assert llm_span.context.trace_id == agent_span.context.trace_id


@pytest.mark.asyncio
async def test_agent_records_tool_execution_failure(
    otel_agent_tracing,
):
    from opentelemetry.trace import StatusCode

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
    assert result.tool_calls[0].success is False

    spans = otel_agent_tracing.get_finished_spans()

    agent_span = next(span for span in spans if span.name == "agent.run")

    tool_span = next(span for span in spans if span.name == "tool.execute")

    assert tool_span.status.status_code == StatusCode.ERROR
    assert tool_span.attributes["error.type"] == "ValueError"

    assert tool_span.parent.span_id == agent_span.context.span_id
    assert tool_span.context.trace_id == agent_span.context.trace_id
