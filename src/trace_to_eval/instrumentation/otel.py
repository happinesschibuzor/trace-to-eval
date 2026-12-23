import logging
from threading import Lock
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
    OTLPSpanExporter,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SpanExporter,
)

from trace_to_eval.config import Settings, get_settings

logger = logging.getLogger(__name__)

_provider: TracerProvider | None = None
_provider_lock = Lock()


def create_tracer_provider(
    settings: Settings,
    exporter: SpanExporter | None = None,
) -> TracerProvider:
    """Create an OpenTelemetry provider with configured service metadata."""

    resource = Resource.create(
        {
            "service.name": settings.otel_service_name,
            "deployment.environment.name": settings.app_env,
        }
    )

    provider = TracerProvider(resource=resource)

    if exporter is not None:
        provider.add_span_processor(BatchSpanProcessor(exporter))

    elif settings.otel_exporter_otlp_endpoint:
        otlp_exporter = OTLPSpanExporter(
            endpoint=settings.otel_exporter_otlp_endpoint,
        )

        provider.add_span_processor(BatchSpanProcessor(otlp_exporter))

    else:
        logger.warning(
            "OpenTelemetry is enabled, but no exporter endpoint "
            "is configured. Spans will not be exported."
        )

    return provider


def get_tracer_provider() -> TracerProvider | None:
    """Return the shared provider, initializing it lazily when enabled."""

    global _provider

    settings = get_settings()

    if not settings.otel_enabled:
        return None

    if _provider is not None:
        return _provider

    with _provider_lock:
        if _provider is None:
            try:
                _provider = create_tracer_provider(settings)

                logger.info(
                    "OpenTelemetry initialized for service: %s",
                    settings.otel_service_name,
                )

            except Exception:
                logger.exception("Failed to initialize OpenTelemetry.")
                return None

    return _provider


def get_tracer(name: str = "trace_to_eval") -> Any:
    """Return a tracer from the configured provider."""

    provider = get_tracer_provider()

    if provider is None:
        return trace.get_tracer(name)

    return provider.get_tracer(name)


def shutdown_tracing() -> None:
    """Flush and shut down the shared OpenTelemetry provider."""

    global _provider

    with _provider_lock:
        if _provider is None:
            return

        try:
            _provider.force_flush()
            _provider.shutdown()

            logger.info("OpenTelemetry provider shut down.")

        except Exception:
            logger.exception("Failed to flush or shut down OpenTelemetry.")

        finally:
            _provider = None
