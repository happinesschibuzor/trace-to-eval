
from unittest.mock import MagicMock, patch

import pytest

from trace_to_eval.instrumentation.tracing import (
    get_tracing_client,
    trace_operation,
)


def test_tracing_disabled_returns_no_client():
    with patch(
        "trace_to_eval.instrumentation.tracing.get_settings"
    ) as mock_settings:
        mock_settings.return_value.tracing_enabled = False

        assert get_tracing_client() is None


def test_missing_credentials_returns_no_client():
    with patch(
        "trace_to_eval.instrumentation.tracing.get_settings"
    ) as mock_settings:
        mock_settings.return_value.tracing_enabled = True
        mock_settings.return_value.langfuse_public_key = None
        mock_settings.return_value.langfuse_secret_key = None

        assert get_tracing_client() is None


def test_langfuse_client_initializes_successfully():
    mock_client = MagicMock()

    with (
        patch(
            "trace_to_eval.instrumentation.tracing.get_settings"
        ) as mock_settings,
        patch(
            "trace_to_eval.instrumentation.tracing.get_client",
            return_value=mock_client,
        ) as mock_get_client,
    ):
        mock_settings.return_value.tracing_enabled = True
        mock_settings.return_value.langfuse_public_key = "public"
        mock_settings.return_value.langfuse_secret_key = "secret"

        client = get_tracing_client()

        assert client is mock_client
        mock_get_client.assert_called_once()


def test_trace_operation_works_without_credentials():
    with (
        patch(
            "trace_to_eval.instrumentation.tracing.get_tracing_client",
            return_value=None,
        ),
        trace_operation(
            name="test.operation",
            input_data={"message": "hello"},
        ) as span,
    ):
        assert span is None


def test_trace_operation_creates_langfuse_observation():
    mock_client = MagicMock()
    mock_observation = MagicMock()

    mock_client.start_as_current_observation.return_value.__enter__.return_value = (
        mock_observation
    )

    with (
        patch(
            "trace_to_eval.instrumentation.tracing.get_tracing_client",
            return_value=mock_client,
        ),
        trace_operation(
            name="test.operation",
            input_data={"message": "hello"},
            metadata={"environment": "test"},
        ) as span,
    ):
        assert span is mock_observation

    mock_client.start_as_current_observation.assert_called_once_with(
        as_type="span",
        name="test.operation",
        input={"message": "hello"},
        metadata={"environment": "test"},
    )


def test_trace_operation_records_exceptions():
    mock_client = MagicMock()
    mock_observation = MagicMock()

    mock_client.start_as_current_observation.return_value.__enter__.return_value = (
        mock_observation
    )

    with (
        patch(
            "trace_to_eval.instrumentation.tracing.get_tracing_client",
            return_value=mock_client,
        ),
        pytest.raises(RuntimeError, match="Test failure"),
        trace_operation("test.operation") as span,
    ):
        assert span is mock_observation
        raise RuntimeError("Test failure")

    mock_observation.update.assert_called_once_with(
        level="ERROR",
        status_message="Test failure",
    )


def test_tracing_initialization_failure_does_not_break_operation():
    with (
        patch(
            "trace_to_eval.instrumentation.tracing.get_tracing_client",
            side_effect=RuntimeError("Langfuse unavailable"),
        ),
        trace_operation("test.operation") as span,
    ):
        assert span is None


def test_observation_start_failure_does_not_break_operation():
    mock_client = MagicMock()
    mock_client.start_as_current_observation.side_effect = RuntimeError(
        "Failed to start observation"
    )

    with (
        patch(
            "trace_to_eval.instrumentation.tracing.get_tracing_client",
            return_value=mock_client,
        ),
        trace_operation("test.operation") as span,
    ):
        assert span is None


def test_observation_close_failure_does_not_break_operation():
    mock_client = MagicMock()
    mock_observation = MagicMock()
    mock_context = MagicMock()

    mock_context.__enter__.return_value = mock_observation
    mock_context.__exit__.side_effect = RuntimeError(
        "Failed to close observation"
    )
    mock_client.start_as_current_observation.return_value = mock_context

    with (
        patch(
            "trace_to_eval.instrumentation.tracing.get_tracing_client",
            return_value=mock_client,
        ),
        trace_operation("test.operation") as span,
    ):
        assert span is mock_observation

    mock_context.__exit__.assert_called_once_with(None, None, None)


def test_tracing_failure_does_not_replace_application_exception():
    mock_client = MagicMock()
    mock_observation = MagicMock()
    mock_context = MagicMock()

    mock_context.__enter__.return_value = mock_observation
    mock_observation.update.side_effect = RuntimeError(
        "Failed to update observation"
    )
    mock_context.__exit__.return_value = False
    mock_client.start_as_current_observation.return_value = mock_context

    with (
        patch(
            "trace_to_eval.instrumentation.tracing.get_tracing_client",
            return_value=mock_client,
        ),
        pytest.raises(ValueError, match="Application failure"),
        trace_operation("test.operation"),
    ):
        raise ValueError("Application failure")
