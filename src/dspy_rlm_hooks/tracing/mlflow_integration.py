"""Optional MLflow tracing setup.

Install the optional extra::

    uv add "dspy-rlm-hooks[mlflow]"

Then call the package-level helper before enabling hooks::

    from dspy_rlm_hooks import enable_rlm_hooks, mlflow

    mlflow(
        tracking_uri="http://localhost:5000",
        experiment="RLM-Optimization",
    )
    enable_rlm_hooks(rlm, pre_iteration_hook=...)

The helper installs an OpenTelemetry ``TracerProvider`` only when the process
has not configured one, points MLflow at the selected experiment, and enables
DSPy/MLflow autologging (all three autolog flags default to ``True``).
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_QUIET_MLFLOW_LOGGERS = (
    "mlflow",
    "mlflow.tracing.export.async_export_queue",
)


def _quiet_mlflow_logging() -> None:
    for name in _QUIET_MLFLOW_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)


def _import_required(module_name: str, extra: str) -> Any:
    try:
        if module_name == "opentelemetry.trace":
            from opentelemetry import trace as otel_trace

            return otel_trace
        if module_name == "opentelemetry.sdk.trace":
            import opentelemetry.sdk.trace as sdk_trace

            return sdk_trace
        if module_name == "mlflow":
            import mlflow

            return mlflow
        if module_name == "mlflow.entities.trace_location":
            import mlflow.entities.trace_location as location_module

            return location_module
        raise ImportError(f"unsupported optional dependency: {module_name}")
    except ImportError as exc:
        raise ImportError(
            f"{module_name} is required for MLflow tracing. "
            f"Install it with: pip install 'dspy-rlm-hooks[{extra}]'"
        ) from exc


def _is_unset_provider(otel_trace: Any, provider: Any) -> bool:
    proxy_type = getattr(otel_trace, "ProxyTracerProvider", None)
    return proxy_type is not None and isinstance(provider, proxy_type)


def _ensure_tracer_provider(otel_trace: Any, tracer_provider: Any | None) -> None:
    if tracer_provider is not None:
        otel_trace.set_tracer_provider(tracer_provider)
        return
    current = otel_trace.get_tracer_provider()
    if _is_unset_provider(otel_trace, current):
        sdk_trace = _import_required("opentelemetry.sdk.trace", "mlflow")
        otel_trace.set_tracer_provider(sdk_trace.TracerProvider())


def configure_mlflow_tracing(
    *,
    tracking_uri: str | None = None,
    experiment: str | None = None,
    tracer_provider: Any | None = None,
    autolog: bool = True,
    log_compiles: bool = True,
    log_evals: bool = True,
    log_traces_from_compile: bool = True,
    quiet: bool = True,
) -> Any:
    """Configure MLflow tracing around the shared global OTEL provider.

    Idempotent for the provider: an already configured application provider is
    left untouched. Returns the MLflow experiment object (or ``None`` when the
    installed MLflow version does not expose experiments). When ``quiet`` is
    true, the ``mlflow`` logger is raised to ``ERROR`` to hide MLflow's INFO
    and WARNING messages.
    """
    if quiet:
        _quiet_mlflow_logging()

    os.environ.setdefault("MLFLOW_USE_DEFAULT_TRACER_PROVIDER", "false")

    otel_trace = _import_required("opentelemetry.trace", "mlflow")
    _ensure_tracer_provider(otel_trace, tracer_provider)

    mlflow = _import_required("mlflow", "mlflow")

    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        mlflow.set_tracking_uri(uri)

    experiment_name = (
        experiment or os.environ.get("MLFLOW_EXPERIMENT_NAME") or "RLM-Optimization"
    )
    exp = mlflow.set_experiment(experiment_name)

    try:
        location_module = _import_required("mlflow.entities.trace_location", "mlflow")
        location = location_module.MlflowExperimentLocation(exp.experiment_id)
        mlflow.tracing.set_destination(location)
    except (ImportError, AttributeError) as exc:
        logger.warning(
            "MLflow tracing destination setup is unavailable in this MLflow "
            "version; install a recent MLflow release. (%s)",
            exc,
        )

    if autolog:
        try:
            mlflow.dspy.autolog(
                log_compiles=log_compiles,
                log_evals=log_evals,
                log_traces_from_compile=log_traces_from_compile,
            )
        except AttributeError as exc:
            logger.warning(
                "MLflow DSPy autologging is unavailable in this MLflow "
                "version; install mlflow with DSPy support. (%s)",
                exc,
            )

    if quiet:
        # MLflow import/autolog may reconfigure its loggers; reapply last.
        _quiet_mlflow_logging()

    return exp
