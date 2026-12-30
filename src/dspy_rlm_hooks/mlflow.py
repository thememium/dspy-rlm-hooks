"""Optional one-import MLflow tracing setup.

Install the optional extra::

    uv add "dspy-rlm-hooks[mlflow]"

Then import this module before running RLM::

    import dspy_rlm_hooks.mlflow  # configures the shared OTEL provider + MLflow
    from dspy_rlm_hooks import enable_rlm_hooks

    enable_rlm_hooks(rlm, pre_iteration_hook=...)

The import installs an OpenTelemetry ``TracerProvider`` only when the process
has not configured one, points MLflow at the selected experiment, and enables
DSPy/MLflow autologging. Configuration is read from these environment variables
when no explicit arguments are passed:

* ``MLFLOW_TRACKING_URI``
* ``MLFLOW_EXPERIMENT_NAME`` (default: ``RLM-Optimization``)
* ``DSPY_RLM_HOOKS_MLFLOW_AUTOCONFIGURE`` (set to ``0``/``false`` to disable
  import-time setup and call :func:`configure_mlflow_tracing` manually)

Disable MLflow's automatic provider install before importing MLflow, as
``MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false`` is set automatically here.
"""

from __future__ import annotations

import importlib
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def _import_required(module_name: str, extra: str) -> Any:
    try:
        return importlib.import_module(module_name)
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
) -> Any:
    """Configure MLflow tracing around the shared global OTEL provider.

    Idempotent for the provider: an already configured application provider is
    left untouched. Returns the MLflow experiment object (or ``None`` when the
    installed MLflow version does not expose experiments).
    """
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
        location_module = importlib.import_module("mlflow.entities.trace_location")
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

    return exp


def _auto_configure_enabled() -> bool:
    value = os.environ.get("DSPY_RLM_HOOKS_MLFLOW_AUTOCONFIGURE", "1")
    return value.strip().lower() not in ("0", "false", "no", "off")


if _auto_configure_enabled():
    configure_mlflow_tracing()
