import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from langfuse import get_client
from opentelemetry.trace import Status, StatusCode

from trace_to_eval.config import get_settings
from trace_to_eval.instrumentation.otel import get_tracer_provider

logger = logging.getLogger(__name__)


def get_tracing_client():
    """Return the Langfuse client when enabled and configured."""

    settings = get_settings()

    if not settings.langfuse_enabled:
        return None

    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        logger.warning(
            "Langfuse credentials are missing. Langfuse tracing is disabled."
        )
        return None

    return get_client()


def _get_span_attributes(
    name: str,
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """Convert safe metadata values into OpenTelemetry span attributes."""

    attributes: dict[str, Any] = {
        "operation.name": name,
    }

    if not metadata:
        return attributes

    for key, value in metadata.items():
        is_scalar = isinstance(value, (str, bool, int, float))
        is_sequence = isinstance(value, (list, tuple)) and all(
            isinstance(item, (str, bool, int, float)) for item in value
        )

        if is_scalar or is_sequence:
            attributes[str(key)] = value

    return attributes


@contextmanager
def trace_operation(
    name: str,
    as_type: str = "span",
    input_data: Any = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Create Langfuse and OpenTelemetry spans independently."""

    otel_context = None
    otel_span = None
    langfuse_context = None
    langfuse_observation = None

    # Initialize OpenTelemetry independently of Langfuse.
    try:
        provider = get_tracer_provider()

        if provider is not None:
            tracer = provider.get_tracer("trace_to_eval")

            otel_context = tracer.start_as_current_span(
                name,
                attributes=_get_span_attributes(name, metadata),
                record_exception=False,
                set_status_on_exception=False,
            )
            otel_span = otel_context.__enter__()

    except Exception:
        logger.exception(
            "Failed to start OpenTelemetry span: %s",
            name,
        )
        otel_context = None
        otel_span = None

    # Initialize Langfuse independently of OpenTelemetry.
    try:
        client = get_tracing_client()

        if client is not None:
            langfuse_context = client.start_as_current_observation(
                as_type=as_type,
                name=name,
                input=input_data,
                metadata=metadata or {},
            )
            langfuse_observation = langfuse_context.__enter__()

    except Exception:
        logger.exception(
            "Failed to start Langfuse observation: %s",
            name,
        )
        langfuse_context = None
        langfuse_observation = None

    # Preserve the existing Langfuse return value when available.
    # Otherwise, return the OpenTelemetry span.
    active_observation = (
        langfuse_observation if langfuse_observation is not None else otel_span
    )

    try:
        yield active_observation

    except BaseException as exc:
        # Record the error in OpenTelemetry without attaching raw exception
        # messages or potentially sensitive application data.
        if otel_span is not None:
            try:
                otel_span.set_attribute(
                    "error.type",
                    type(exc).__name__,
                )
                otel_span.set_status(
                    Status(
                        StatusCode.ERROR,
                        description=type(exc).__name__,
                    )
                )
            except Exception:
                logger.exception(
                    "Failed to record OpenTelemetry error: %s",
                    name,
                )

        if langfuse_observation is not None:
            try:
                langfuse_observation.update(
                    level="ERROR",
                    status_message=str(exc),
                )
            except Exception:
                logger.exception(
                    "Failed to record Langfuse error: %s",
                    name,
                )

        # Close Langfuse while preserving the original application exception.
        if langfuse_context is not None:
            try:
                langfuse_context.__exit__(
                    type(exc),
                    exc,
                    exc.__traceback__,
                )
            except Exception:
                logger.exception(
                    "Failed to close Langfuse observation after an error: %s",
                    name,
                )

        if otel_context is not None:
            try:
                otel_context.__exit__(
                    type(exc),
                    exc,
                    exc.__traceback__,
                )
            except Exception:
                logger.exception(
                    "Failed to close OpenTelemetry span after an error: %s",
                    name,
                )

        raise

    else:
        # Close both tracing contexts without breaking successful operations.
        if langfuse_context is not None:
            try:
                langfuse_context.__exit__(None, None, None)
            except Exception:
                logger.exception(
                    "Failed to close Langfuse observation: %s",
                    name,
                )

        if otel_context is not None:
            try:
                otel_context.__exit__(None, None, None)
            except Exception:
                logger.exception(
                    "Failed to close OpenTelemetry span: %s",
                    name,
                )
