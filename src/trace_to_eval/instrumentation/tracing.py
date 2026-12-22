
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from langfuse import get_client

from trace_to_eval.config import get_settings

logger = logging.getLogger(__name__)


def get_tracing_client():
    settings = get_settings()

    if not settings.tracing_enabled:
        return None

    if not (
        settings.langfuse_public_key
        and settings.langfuse_secret_key
    ):
        logger.warning(
            "Langfuse credentials are missing. Tracing is disabled."
        )
        return None

    return get_client()


@contextmanager
def trace_operation(
    name: str,
    as_type: str = "span",
    input_data: Any = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[Any]:
    # Tracing initialization must never prevent the application from running.
    try:
        client = get_tracing_client()
    except Exception:
        logger.exception(
            "Failed to initialize tracing for operation: %s",
            name,
        )
        yield None
        return

    if client is None:
        yield None
        return

    # Start the Langfuse observation.
    try:
        observation_context = client.start_as_current_observation(
            as_type=as_type,
            name=name,
            input=input_data,
            metadata=metadata or {},
        )
        observation = observation_context.__enter__()

    except Exception:
        logger.exception(
            "Failed to start tracing operation: %s",
            name,
        )
        yield None
        return

    # Execute the application operation.
    try:
        yield observation

    except BaseException as exc:
        # Record application errors, but never replace the original exception
        # with a tracing error.
        try:
            observation.update(
                level="ERROR",
                status_message=str(exc),
            )
        except Exception:
            logger.exception(
                "Failed to record error for tracing operation: %s",
                name,
            )

        try:
            observation_context.__exit__(
                type(exc),
                exc,
                exc.__traceback__,
            )
        except Exception:
            logger.exception(
                "Failed to close tracing operation after an error: %s",
                name,
            )

        raise

    else:
        # A failure while closing a trace must not break successful work.
        try:
            observation_context.__exit__(None, None, None)
        except Exception:
            logger.exception(
                "Failed to close tracing operation: %s",
                name,
            )
