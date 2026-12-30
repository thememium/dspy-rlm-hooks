"""Optional one-call OpenTelemetry OTLP setup.

Install the tracing extra::

    uv add "dspy-rlm-hooks[tracing]"

Then point traces at any OTLP/HTTP endpoint::

    from dspy_rlm_hooks import enable_rlm_hooks, otel

    otel(endpoint="http://localhost:4318")
    enable_rlm_hooks(rlm, pre_iteration_hook=...)
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def _import_required(module_name: str, extra: str) -> Any:
    try:
        if module_name == "opentelemetry.trace":
            from opentelemetry import trace as otel_trace

            return otel_trace
        if module_name == "opentelemetry.sdk.trace":
            import opentelemetry.sdk.trace as sdk_trace

            return sdk_trace
        if module_name == "opentelemetry.sdk.trace.export":
            import opentelemetry.sdk.trace.export as sdk_export

            return sdk_export
        if module_name == "opentelemetry.sdk.resources":
            import opentelemetry.sdk.resources as resources

            return resources
        if module_name == "opentelemetry.exporter.otlp.proto.http.trace_exporter":
            import opentelemetry.exporter.otlp.proto.http.trace_exporter as exporter

            return exporter
        raise ImportError(f"unsupported optional dependency: {module_name}")
    except ImportError as exc:
        raise ImportError(
            f"{module_name} is required for OpenTelemetry tracing. "
            f"Install it with: pip install 'dspy-rlm-hooks[{extra}]'"
        ) from exc


def _is_unset_provider(otel_trace: Any, provider: Any) -> bool:
    proxy_type = getattr(otel_trace, "ProxyTracerProvider", None)
    return proxy_type is not None and isinstance(provider, proxy_type)


def configure_otel_tracing(
    endpoint: str | None = None,
    *,
    tracer_provider: Any | None = None,
    service_name: str | None = None,
    headers: dict[str, str] | None = None,
) -> Any:
    """Install an OTLP/HTTP ``TracerProvider`` when none is configured.

    ``endpoint`` is passed to ``OTLPSpanExporter``; when omitted, the exporter
    uses the standard ``OTEL_EXPORTER_OTLP_ENDPOINT`` environment variable.
    An application-provided global provider is preserved. Returns the provider.
    """
    otel_trace = _import_required("opentelemetry.trace", "tracing")

    if tracer_provider is not None:
        otel_trace.set_tracer_provider(tracer_provider)
        return tracer_provider

    current = otel_trace.get_tracer_provider()
    if not _is_unset_provider(otel_trace, current):
        return current

    sdk_trace = _import_required("opentelemetry.sdk.trace", "tracing")
    sdk_export = _import_required("opentelemetry.sdk.trace.export", "tracing")
    exporter_module = _import_required(
        "opentelemetry.exporter.otlp.proto.http.trace_exporter", "tracing"
    )

    exporter_kwargs: dict[str, Any] = {}
    if endpoint:
        exporter_kwargs["endpoint"] = endpoint
    if headers:
        exporter_kwargs["headers"] = headers
    exporter = exporter_module.OTLPSpanExporter(**exporter_kwargs)

    service = service_name or os.environ.get("OTEL_SERVICE_NAME")
    resource = None
    if service:
        resources = _import_required("opentelemetry.sdk.resources", "tracing")
        resource = resources.Resource.create({"service.name": service})

    provider = sdk_trace.TracerProvider(resource=resource)
    provider.add_span_processor(sdk_export.BatchSpanProcessor(exporter))
    otel_trace.set_tracer_provider(provider)
    return provider
