"""Tests for the one-call OTLP provider helper."""

from __future__ import annotations

from types import SimpleNamespace

from dspy_rlm_hooks import otel
from dspy_rlm_hooks.tracing import otel_integration as integration


class _FakeProvider:
    def __init__(self, resource=None):
        self.resource = resource
        self.processors = []

    def add_span_processor(self, processor):
        self.processors.append(processor)


def _install_fake_otel(monkeypatch):
    class ProxyTracerProvider:
        pass

    calls = {"provider": None}
    trace_module = SimpleNamespace(
        ProxyTracerProvider=ProxyTracerProvider,
        get_tracer_provider=lambda: ProxyTracerProvider(),
        set_tracer_provider=lambda provider: calls.__setitem__("provider", provider),
    )
    exporter_calls = []
    processor_calls = []

    class FakeExporter:
        def __init__(self, **kwargs):
            exporter_calls.append(kwargs)

    class FakeProcessor:
        def __init__(self, exporter):
            processor_calls.append(exporter)

    sdk_trace = SimpleNamespace(TracerProvider=_FakeProvider)
    sdk_export = SimpleNamespace(
        BatchSpanProcessor=FakeProcessor, OTLPSpanExporter=FakeExporter
    )
    exporter_module = SimpleNamespace(OTLPSpanExporter=FakeExporter)
    resources = SimpleNamespace(
        Resource=SimpleNamespace(create=lambda attrs: SimpleNamespace(attributes=attrs))
    )
    modules = {
        "opentelemetry.trace": trace_module,
        "opentelemetry.sdk.trace": sdk_trace,
        "opentelemetry.sdk.trace.export": sdk_export,
        "opentelemetry.sdk.resources": resources,
        "opentelemetry.exporter.otlp.proto.http.trace_exporter": exporter_module,
    }
    monkeypatch.setattr(
        integration,
        "_import_required",
        lambda module_name, extra: modules[module_name],
    )
    return calls, exporter_calls, processor_calls


def test_configure_otel_installs_provider_with_endpoint(monkeypatch):
    calls, exporter_calls, processor_calls = _install_fake_otel(monkeypatch)
    monkeypatch.delenv("OTEL_SERVICE_NAME", raising=False)

    provider = integration.configure_otel_tracing(
        "http://collector:4318/v1/traces",
        service_name="my-service",
        headers={"x-token": "abc"},
    )

    assert isinstance(provider, _FakeProvider)
    assert calls["provider"] is provider
    assert exporter_calls == [
        {"endpoint": "http://collector:4318/v1/traces", "headers": {"x-token": "abc"}}
    ]
    assert len(processor_calls) == 1
    assert provider.resource.attributes == {"service.name": "my-service"}


def test_configure_otel_preserves_existing_provider(monkeypatch):
    class ProxyTracerProvider:
        pass

    existing = SimpleNamespace(kind="existing")
    set_calls = []
    trace_module = SimpleNamespace(
        ProxyTracerProvider=ProxyTracerProvider,
        get_tracer_provider=lambda: existing,
        set_tracer_provider=lambda provider: set_calls.append(provider),
    )
    monkeypatch.setattr(
        integration,
        "_import_required",
        lambda module_name, extra: trace_module,
    )

    assert integration.configure_otel_tracing("http://ignored") is existing
    assert set_calls == []


def test_public_otel_helper_forwards_arguments(monkeypatch):
    captured = {}

    def fake_configure(**kwargs):
        captured["kwargs"] = kwargs
        return "provider"

    monkeypatch.setattr(integration, "configure_otel_tracing", fake_configure)

    result = otel(
        endpoint="http://collector:4318",
        service_name="svc",
        headers={"a": "b"},
    )

    assert result == "provider"
    assert captured["kwargs"] == {
        "endpoint": "http://collector:4318",
        "tracer_provider": None,
        "service_name": "svc",
        "headers": {"a": "b"},
    }


def test_import_required_loads_each_otel_module_and_rejects_unknown():
    import opentelemetry.exporter.otlp.proto.http.trace_exporter as exporter
    import opentelemetry.sdk.resources as resources
    import opentelemetry.sdk.trace as sdk_trace
    import opentelemetry.sdk.trace.export as sdk_export
    import opentelemetry.trace as otel_trace

    assert integration._import_required("opentelemetry.trace", "otel") is otel_trace
    assert integration._import_required("opentelemetry.sdk.trace", "otel") is sdk_trace
    assert (
        integration._import_required("opentelemetry.sdk.trace.export", "otel")
        is sdk_export
    )
    assert (
        integration._import_required("opentelemetry.sdk.resources", "otel") is resources
    )
    assert (
        integration._import_required(
            "opentelemetry.exporter.otlp.proto.http.trace_exporter", "otel"
        )
        is exporter
    )
    import pytest

    with pytest.raises(
        ImportError, match="bogus is required for OpenTelemetry tracing"
    ):
        integration._import_required("bogus", "otel")


def test_configure_otel_uses_explicit_tracer_provider(monkeypatch):
    set_calls = []
    trace_module = SimpleNamespace(
        set_tracer_provider=lambda provider: set_calls.append(provider)
    )
    monkeypatch.setattr(
        integration, "_import_required", lambda module_name, extra: trace_module
    )

    provider = object()
    result = integration.configure_otel_tracing(tracer_provider=provider)

    assert result is provider
    assert set_calls == [provider]
