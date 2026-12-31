"""DSPy RLM Hooks — lifecycle instrumentation for :class:`~dspy.RLM`.

This package monkey-patches the internal iteration loop of DSPy's
:class:`~dspy.RLM` (Recursive Language Model) to expose *lifecycle hooks* at
every stage of an iteration:

1. **pre_iteration** – before the LLM generates the next action
2. **pre_execution** – after code generation, before running it
3. **post_execution** – after code runs, before the result is recorded
4. **post_iteration** – after the result is folded into history

Hooks may be synchronous **or** asynchronous.  The system auto-detects
coroutine return values and handles both paths transparently.

Compatibility
-------------
Tested against **DSPy 3.1+**.  Because the package instruments *private*
DSPy internals, future DSPy releases may require updates.  A runtime
validation check raises :class:`AttributeError` if the RLM instance does
not expose the expected API.

Quick start
-----------
::

    import dspy
    from dspy_rlm_hooks import enable_rlm_hooks, PreIterationOutput

    rlm = dspy.RLM(...)

    def inject_debug(iteration, variables, history, input_args):
        return PreIterationOutput(extra_vars={"debug": True})

    enable_rlm_hooks(rlm, pre_iteration_hook=inject_debug)

    # Use rlm normally — hooks fire automatically.
    result = rlm(question="What is 2 + 2?")

Public API
----------
"""

from __future__ import annotations

from typing import Any

from dspy_rlm_hooks.core import (
    PostExecutionHook,
    PostExecutionOutput,
    PostIterationHook,
    PostIterationOutput,
    PreExecutionHook,
    PreExecutionOutput,
    PreIterationHook,
    PreIterationOutput,
    RLMHook,
    disable_rlm_hooks,
    enable_rlm_hooks_with_tracing,
)
from dspy_rlm_hooks.core.tracing import OtelConfig, TracingConfig
from dspy_rlm_hooks.speculation.config import SpeculationConfig, SpeculationPolicy
from dspy_rlm_hooks.speculation.integration import (
    disable_rlm_speculation,
    enable_rlm_speculation,
)
from dspy_rlm_hooks.speculation.session import SpecSession, StreamTurn
from dspy_rlm_hooks.speculation.speculator import Speculator
from dspy_rlm_hooks.speculation.tool import Spec, SpecTool, speculate, speculative


def enable_rlm_hooks(
    rlm: Any,
    *,
    pre_iteration_hook: PreIterationHook | None = None,
    pre_execution_hook: PreExecutionHook | None = None,
    post_execution_hook: PostExecutionHook | None = None,
    post_iteration_hook: PostIterationHook | None = None,
    otel: OtelConfig | None = None,
) -> None:
    """Enable RLM lifecycle hooks with native OpenTelemetry instrumentation.

    No provider is required: when the application has not configured an OTEL
    ``TracerProvider``/``MeterProvider``, spans and metrics are no-ops. The
    library never installs, replaces, flushes, or shuts down global providers.
    """
    from dspy_rlm_hooks.core.patcher import enable_rlm_hooks as _native_enable

    _native_enable(
        rlm,
        pre_iteration_hook=pre_iteration_hook,
        pre_execution_hook=pre_execution_hook,
        post_execution_hook=post_execution_hook,
        post_iteration_hook=post_iteration_hook,
        otel=otel,
    )


def otel(
    endpoint: str | None = None,
    *,
    tracer_provider: Any | None = None,
    service_name: str | None = None,
    headers: dict[str, str] | None = None,
) -> Any:
    """Send traces to any OTLP/HTTP backend with one call.

    Installs a ``TracerProvider`` with an OTLP HTTP exporter only when the
    process does not already have one. Requires the optional tracing extra:
    ``dspy-rlm-hooks[otel]``.
    """
    from dspy_rlm_hooks.tracing.otel_integration import configure_otel_tracing

    return configure_otel_tracing(
        endpoint=endpoint,
        tracer_provider=tracer_provider,
        service_name=service_name,
        headers=headers,
    )


def mlflow(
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
    """Configure MLflow tracing on the shared global OpenTelemetry provider.

    Requires the optional MLflow extra: ``dspy-rlm-hooks[mlflow]``. Leaves an
    existing application tracer provider untouched and returns the MLflow
    experiment. ``quiet`` (default ``True``) sets the ``mlflow`` logger level to
    ``ERROR`` so MLflow's INFO and WARNING messages are hidden.
    """
    from dspy_rlm_hooks.tracing.mlflow_integration import configure_mlflow_tracing

    return configure_mlflow_tracing(
        tracking_uri=tracking_uri,
        experiment=experiment,
        tracer_provider=tracer_provider,
        autolog=autolog,
        log_compiles=log_compiles,
        log_evals=log_evals,
        log_traces_from_compile=log_traces_from_compile,
        quiet=quiet,
    )


try:
    from importlib.metadata import version

    __version__ = version("dspy-rlm-hooks")
except ImportError:
    __version__ = "unknown"

__all__ = [
    "PreIterationHook",
    "PreExecutionHook",
    "PostExecutionHook",
    "PostIterationHook",
    "PreIterationOutput",
    "PreExecutionOutput",
    "PostExecutionOutput",
    "PostIterationOutput",
    "RLMHook",
    "OtelConfig",
    "TracingConfig",
    "enable_rlm_hooks",
    "enable_rlm_hooks_with_tracing",
    "otel",
    "mlflow",
    "disable_rlm_hooks",
    "enable_rlm_speculation",
    "disable_rlm_speculation",
    "SpeculationConfig",
    "SpeculationPolicy",
    "speculate",
    "speculative",
    "Spec",
    "SpecTool",
    "Speculator",
    "SpecSession",
    "StreamTurn",
]

# PredictRLM compatibility — available when predict-rlm is installed
try:
    from dspy_rlm_hooks.core.predict_rlm_compat import _is_predict_rlm

    __all__ = [*__all__, "_is_predict_rlm"]
except ImportError:
    pass
