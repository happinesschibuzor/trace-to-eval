import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode

from trace_to_eval.config import Settings
from trace_to_eval.instrumentation import otel
from trace_to_eval.instrumentation.otel import (
    create_tracer_provider,
)
from trace_to_eval.instrumentation.tracing import trace_operation


@pytest.fixture
def otel_setup():
    """Create an isolated OpenTelemetry provider for testing."""

    exporter = InMemorySpanExporter()
    provider = TracerProvider()

    provider.add_span_processor(SimpleSpanProcessor(exporter))

    yield provider, exporter

    provider.shutdown()


def test_opentelemetry_creates_span_when_langfuse_is_disabled(
    monkeypatch,
    otel_setup,
):
    provider, exporter = otel_setup

    monkeypatch.setattr(
        "trace_to_eval.instrumentation.tracing.get_tracer_provider",
        lambda: provider,
    )

    monkeypatch.setattr(
        "trace_to_eval.instrumentation.tracing.get_tracing_client",
        lambda: None,
    )

    with trace_operation(
        name="agent.run",
        metadata={
            "agent.model": "gpt-4o-mini",
            "agent.iteration": 1,
        },
    ) as span:
        assert span is not None

    spans = exporter.get_finished_spans()

    assert len(spans) == 1
    assert spans[0].name == "agent.run"
    assert spans[0].attributes["operation.name"] == "agent.run"
    assert spans[0].attributes["agent.model"] == "gpt-4o-mini"
    assert spans[0].attributes["agent.iteration"] == 1


def test_opentelemetry_records_application_exceptions(
    monkeypatch,
    otel_setup,
):
    provider, exporter = otel_setup

    monkeypatch.setattr(
        "trace_to_eval.instrumentation.tracing.get_tracer_provider",
        lambda: provider,
    )

    monkeypatch.setattr(
        "trace_to_eval.instrumentation.tracing.get_tracing_client",
        lambda: None,
    )

    with (
        pytest.raises(RuntimeError, match="Agent execution failed"),
        trace_operation("agent.run"),
    ):
        raise RuntimeError("Agent execution failed")

    spans = exporter.get_finished_spans()

    assert len(spans) == 1
    assert spans[0].name == "agent.run"
    assert spans[0].status.status_code == StatusCode.ERROR
    assert spans[0].attributes["error.type"] == "RuntimeError"


def test_opentelemetry_does_not_record_raw_input(
    monkeypatch,
    otel_setup,
):
    provider, exporter = otel_setup

    monkeypatch.setattr(
        "trace_to_eval.instrumentation.tracing.get_tracer_provider",
        lambda: provider,
    )

    monkeypatch.setattr(
        "trace_to_eval.instrumentation.tracing.get_tracing_client",
        lambda: None,
    )

    with trace_operation(
        name="agent.run",
        input_data={"message": "confidential employee information"},
    ):
        pass

    spans = exporter.get_finished_spans()

    assert len(spans) == 1
    assert "input" not in spans[0].attributes
    assert "confidential employee information" not in str(spans[0].attributes)


def test_opentelemetry_survives_langfuse_initialization_failure(
    monkeypatch,
    otel_setup,
):
    provider, exporter = otel_setup

    monkeypatch.setattr(
        "trace_to_eval.instrumentation.tracing.get_tracer_provider",
        lambda: provider,
    )

    def fail_langfuse_initialization():
        raise RuntimeError("Langfuse unavailable")

    monkeypatch.setattr(
        "trace_to_eval.instrumentation.tracing.get_tracing_client",
        fail_langfuse_initialization,
    )

    with trace_operation("agent.run") as span:
        assert span is not None

    spans = exporter.get_finished_spans()

    assert len(spans) == 1
    assert spans[0].name == "agent.run"


def test_create_tracer_provider_uses_batch_span_processor():
    exporter = InMemorySpanExporter()

    settings = Settings(
        otel_enabled=True,
        otel_service_name="trace-to-eval-test",
        app_env="testing",
    )

    provider = create_tracer_provider(
        settings=settings,
        exporter=exporter,
    )

    try:
        processors = provider._active_span_processor._span_processors

        assert any(
            isinstance(processor, BatchSpanProcessor) for processor in processors
        )

        with provider.get_tracer("test").start_as_current_span("test.operation"):
            pass

        provider.force_flush()

        spans = exporter.get_finished_spans()

        assert len(spans) == 1
        assert spans[0].name == "test.operation"

    finally:
        provider.shutdown()


def test_create_tracer_provider_configures_otlp_endpoint(
    monkeypatch,
):
    exporter = InMemorySpanExporter()
    received_endpoints = []

    def fake_otlp_exporter(endpoint):
        received_endpoints.append(endpoint)
        return exporter

    monkeypatch.setattr(
        otel,
        "OTLPSpanExporter",
        fake_otlp_exporter,
    )

    settings = Settings(
        otel_enabled=True,
        otel_service_name="trace-to-eval-test",
        app_env="testing",
        otel_exporter_otlp_endpoint="http://localhost:4318/v1/traces",
    )

    provider = create_tracer_provider(settings)

    try:
        assert received_endpoints == ["http://localhost:4318/v1/traces"]

        with provider.get_tracer("test").start_as_current_span("otlp.test"):
            pass

        provider.force_flush()

        spans = exporter.get_finished_spans()

        assert len(spans) == 1
        assert spans[0].name == "otlp.test"

    finally:
        provider.shutdown()


def test_create_tracer_provider_sets_resource_attributes():
    settings = Settings(
        otel_enabled=True,
        otel_service_name="trace-to-eval-test",
        app_env="testing",
    )

    provider = create_tracer_provider(settings)

    try:
        attributes = dict(provider.resource.attributes)

        assert attributes["service.name"] == "trace-to-eval-test"
        assert attributes["deployment.environment.name"] == "testing"

    finally:
        provider.shutdown()
