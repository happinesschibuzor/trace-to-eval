from trace_to_eval.config import Settings


def test_default_tracing_configuration():
    settings = Settings(_env_file=None)

    assert settings.langfuse_enabled is True
    assert settings.otel_enabled is False
    assert settings.otel_service_name == "trace-to-eval"


def test_custom_opentelemetry_configuration():
    settings = Settings(
        _env_file=None,
        otel_enabled=True,
        otel_service_name="trace-to-eval-test",
        otel_exporter_otlp_endpoint="http://localhost:4318",
    )

    assert settings.otel_enabled is True
    assert settings.otel_service_name == "trace-to-eval-test"
    assert settings.otel_exporter_otlp_endpoint == "http://localhost:4318"


def test_langfuse_can_be_disabled():
    settings = Settings(
        _env_file=None,
        langfuse_enabled=False,
    )

    assert settings.langfuse_enabled is False
