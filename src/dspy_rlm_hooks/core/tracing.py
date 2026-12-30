"""Native OpenTelemetry instrumentation for DSPy RLM lifecycle hooks.

OpenTelemetry is optional: install ``dspy-rlm-hooks[tracing]`` (or
``opentelemetry-api``) to emit spans and metrics. Without it, or without a
configured provider, all helpers are no-ops and hooks behave normally.
Applications own the SDK, exporters, samplers and
``TracerProvider``/``MeterProvider`` configuration.

Instrumentation scope: ``dspy_rlm_hooks``.  Default capture is metadata-only
(no code, variables, history, tool arguments, prompts or exception text).
Content capture is opt-in through :class:`OtelConfig`.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import time
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from opentelemetry.trace import Span, SpanContext


def _load_otel_modules() -> tuple[Any, Any, Any]:
    import opentelemetry.context as otel_context
    import opentelemetry.metrics as otel_metrics
    import opentelemetry.trace as otel_trace

    return otel_context, otel_metrics, otel_trace


try:
    _otel_context, _otel_metrics, _otel_trace = _load_otel_modules()
    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised without opentelemetry installed
    _otel_context = None
    _otel_metrics = None
    _otel_trace = None
    _OTEL_AVAILABLE = False

try:
    _PACKAGE_VERSION = version("dspy-rlm-hooks")
except Exception:  # pragma: no cover - editable/source tree without metadata
    _PACKAGE_VERSION = "unknown"

INSTRUMENTATION_NAME = "dspy_rlm_hooks"

InterpreterSpans = Literal["auto", "local", "external"]


@dataclass(frozen=True)
class OtelConfig:
    """Per-instance tracing policy.

    ``interpreter_spans`` controls who owns the interpreter execution span:

    * ``"auto"`` — emit ``rlm.execute_code`` unless an integration marked the
      interpreter as externally instrumented.
    * ``"local"`` — always emit the local ``rlm.execute_code`` span.
    * ``"external"`` — never emit it (e.g. DSPy interpreter callbacks own it).

    Content fields default to on; captures are bounded and sanitized. Override
    individual fields to disable them for a specific RLM instance.
    """

    enabled: bool = True
    capture_code: bool = True
    capture_inputs: bool = True
    capture_outputs: bool = True
    interpreter_spans: InterpreterSpans = "auto"

    def __post_init__(self) -> None:
        if self.interpreter_spans not in ("auto", "local", "external"):
            raise ValueError(
                "interpreter_spans must be 'auto', 'local', or 'external', "
                f"got {self.interpreter_spans!r}"
            )


DEFAULT_TRACING_CONFIG = OtelConfig()
# Backwards-compatible alias; new code should use OtelConfig.
TracingConfig = OtelConfig

_CONTENT_LIMIT = 4096


class _NoopMetric:
    """Absorbs metric measurements when OpenTelemetry is not installed."""

    def add(self, *args: Any, **kwargs: Any) -> None:
        return None

    def record(self, *args: Any, **kwargs: Any) -> None:
        return None


_NOOP_METRIC = _NoopMetric()


@functools.lru_cache(maxsize=1)
def _tracer() -> Any:
    if not _OTEL_AVAILABLE:
        return None
    assert _otel_trace is not None
    return _otel_trace.get_tracer(INSTRUMENTATION_NAME, _PACKAGE_VERSION)


@functools.lru_cache(maxsize=1)
def _instruments() -> dict[str, Any]:
    assert _otel_metrics is not None
    meter = _otel_metrics.get_meter(INSTRUMENTATION_NAME, _PACKAGE_VERSION)
    return {
        "iteration.count": meter.create_counter(
            "rlm.iteration.count", unit="1", description="RLM iterations"
        ),
        "iteration.duration": meter.create_histogram(
            "rlm.iteration.duration", unit="s", description="Iteration duration"
        ),
        "hook.calls": meter.create_counter(
            "rlm.hook.calls", unit="1", description="Lifecycle hook calls"
        ),
        "hook.duration": meter.create_histogram(
            "rlm.hook.duration", unit="s", description="Lifecycle hook duration"
        ),
        "speculation.dispatched": meter.create_counter(
            "rlm.speculation.dispatched", unit="1", description="Accepted dispatches"
        ),
        "speculation.executed": meter.create_counter(
            "rlm.speculation.executed", unit="1", description="Started workers"
        ),
        "speculation.claimed": meter.create_counter(
            "rlm.speculation.claimed", unit="1", description="Claim outcomes"
        ),
        "speculation.evicted": meter.create_counter(
            "rlm.speculation.evicted", unit="1", description="Evictions"
        ),
        "speculation.failed": meter.create_counter(
            "rlm.speculation.failed", unit="1", description="Worker failures"
        ),
        "speculation.active": meter.create_up_down_counter(
            "rlm.speculation.active", unit="1", description="In-flight workers"
        ),
        "speculation.queue.duration": meter.create_histogram(
            "rlm.speculation.queue.duration",
            unit="s",
            description="Dispatch to worker start",
        ),
        "speculation.execution.duration": meter.create_histogram(
            "rlm.speculation.execution.duration",
            unit="s",
            description="Worker execution wall time",
        ),
        "speculation.claim.wait.duration": meter.create_histogram(
            "rlm.speculation.claim.wait.duration",
            unit="s",
            description="Interpreter wait on speculation",
        ),
    }


def _instrument(name: str) -> Any:
    if not _OTEL_AVAILABLE:
        return _NOOP_METRIC
    return _instruments()[name]


def _duration_attrs(attributes: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in attributes.items() if v is not None}


_EXTERNAL_INTERPRETER = contextvars.ContextVar(
    "dspy_rlm_hooks_external_interpreter", default=False
)


@contextmanager
def external_interpreter_spans() -> Iterator[None]:
    """Mark interpreter execution spans as owned by an external integration."""
    token = _EXTERNAL_INTERPRETER.set(True)
    try:
        yield
    finally:
        _EXTERNAL_INTERPRETER.reset(token)


def interpreter_span_is_external() -> bool:
    return _EXTERNAL_INTERPRETER.get()


def get_tracing_config(rlm: Any) -> OtelConfig:
    config = getattr(rlm, "_hook_tracing_config", None)
    return config if isinstance(config, OtelConfig) else DEFAULT_TRACING_CONFIG


def _truncate(text: str, limit: int = _CONTENT_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"...[truncated {len(text) - limit} chars]"


def sanitize_text(value: Any) -> str:
    """Bounded string rendering for opt-in content capture."""
    try:
        text = value if isinstance(value, str) else repr(value)
    except Exception:
        text = f"<unrepresentable {type(value).__name__}>"
    return _truncate(text)


def sanitize_value(value: Any) -> Any:
    """Bounded, JSON-ish rendering for opt-in content capture."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, dict):
        return {str(k)[:128]: sanitize_value(v) for k, v in list(value.items())[:64]}
    if isinstance(value, (list, tuple)):
        return [sanitize_value(v) for v in list(value)[:64]]
    return sanitize_text(value)


class TraceScope:
    """Handle yielded by scope context managers; safe when tracing is disabled."""

    __slots__ = ("span", "config", "start", "_termination", "_outcome")

    def __init__(
        self, span: Span | None, config: OtelConfig, start: float | None = None
    ) -> None:
        self.span = span
        self.config = config
        self.start = start
        self._termination: str | None = None
        self._outcome: str = "ok"

    def set_attribute(self, key: str, value: Any) -> None:
        if self.span is not None and value is not None:
            self.span.set_attribute(key, value)

    def set_termination(self, reason: str) -> None:
        self._termination = reason
        self.set_attribute("rlm.termination.reason", reason)

    def set_outcome(self, outcome: str) -> None:
        self._outcome = outcome
        self.set_attribute("rlm.outcome", outcome)


class _NoopScope(TraceScope):
    def __init__(self) -> None:
        super().__init__(None, DEFAULT_TRACING_CONFIG)

    def set_attribute(self, key: str, value: Any) -> None:
        return None


def _start_scope(
    name: str,
    attributes: dict[str, Any],
    config: OtelConfig,
) -> tuple[TraceScope, Any]:
    if not config.enabled or not _OTEL_AVAILABLE:
        return _NoopScope(), None
    assert _otel_context is not None and _otel_trace is not None
    span = _tracer().start_span(name, attributes=_duration_attrs(attributes))
    token = _otel_context.attach(_otel_trace.set_span_in_context(span))
    return TraceScope(span, config, time.perf_counter()), token


def _finish_scope(
    scope: TraceScope, token: Any, error: BaseException | None = None
) -> float | None:
    if scope.span is None:
        return None
    assert _otel_trace is not None and _otel_context is not None
    if error is not None and not isinstance(error, asyncio.CancelledError):
        scope.span.set_attribute("error.type", type(error).__name__)
        scope.span.set_status(_otel_trace.Status(_otel_trace.StatusCode.ERROR, ""))
    if token is not None:
        _otel_context.detach(token)
    scope.span.end()
    return time.perf_counter() - scope.start if scope.start is not None else 0.0


@contextmanager
def iteration_scope(
    config: OtelConfig, iteration: int, max_iters: int
) -> Iterator[TraceScope]:
    """Span/metrics for one complete RLM iteration (sync and async)."""
    scope, token = _start_scope(
        "rlm.iteration",
        {
            "rlm.iteration.index": iteration,
            "rlm.max_iterations": max_iters,
        },
        config,
    )
    error: BaseException | None = None
    try:
        yield scope
    except BaseException as exc:
        error = exc
        raise
    finally:
        duration = _finish_scope(scope, token, error)
        if scope.span is not None and duration is not None:
            attrs = {"termination.reason": scope._termination or "unknown"}
            _instrument("iteration.count").add(1, attrs)
            _instrument("iteration.duration").record(duration, attrs)


@contextmanager
def hook_scope(
    config: OtelConfig, hook_name: str, iteration: int
) -> Iterator[TraceScope]:
    """Span/metrics for a single lifecycle hook invocation."""
    scope, token = _start_scope(
        f"rlm.hook.{hook_name}",
        {
            "rlm.hook.name": hook_name,
            "rlm.iteration.index": iteration + 1,
        },
        config,
    )
    error: BaseException | None = None
    try:
        yield scope
    except BaseException as exc:
        error = exc
        raise
    finally:
        duration = _finish_scope(scope, token, error)
        if scope.span is not None and duration is not None:
            attrs = {"hook.name": hook_name, "outcome": scope._outcome}
            _instrument("hook.calls").add(1, attrs)
            _instrument("hook.duration").record(duration, attrs)


def _count_items(value: Any) -> int | None:
    entries = getattr(value, "entries", value)
    try:
        return len(entries)
    except (TypeError, AttributeError):
        return None


def _annotate_hook(
    scope: TraceScope,
    hook_name: str,
    args: tuple[Any, ...],
    result: Any,
    config: OtelConfig,
) -> None:
    """Record bounded metadata for a completed hook call."""
    if scope.span is None:
        return
    # Common shape: (iteration, ..., variables, history, ...)
    variables = history = code = None
    if hook_name == "pre_iteration" and len(args) >= 4:
        iteration, variables, history, input_args = args[:4]
    elif hook_name == "pre_execution" and len(args) >= 5:
        iteration, code, variables, history, input_args = args[:5]
    elif hook_name == "post_execution" and len(args) >= 6:
        iteration, code, raw_result, variables, history, input_args = args[:6]
        if config.capture_outputs:
            scope.set_attribute("rlm.result.preview", sanitize_value(raw_result))
    elif hook_name == "post_iteration" and len(args) >= 5:
        iteration, pred, code, raw_result, history = args[:5]
        if config.capture_outputs:
            scope.set_attribute("rlm.result.preview", sanitize_value(raw_result))
    else:
        return

    scope.set_attribute("rlm.iteration.index", iteration + 1)
    scope.set_attribute("rlm.variables.count", _count_items(variables))
    scope.set_attribute("rlm.history.count", _count_items(history))
    if code is not None:
        scope.set_attribute("rlm.code.bytes", len(code))

    if result is None:
        return
    if hook_name == "pre_iteration":
        extra_vars = getattr(result, "extra_vars", None)
        if isinstance(extra_vars, dict):
            scope.set_attribute("rlm.variables.injected", len(extra_vars))
        out_code = getattr(result, "python_code", None)
        if out_code:
            scope.set_attribute("rlm.code.bytes", len(out_code))
        if getattr(result, "persistent_python_code", None) is not None:
            scope.set_attribute("rlm.code.persistent", True)
        if config.capture_code:
            if out_code:
                scope.set_attribute("rlm.code", sanitize_text(out_code))
        if config.capture_outputs:
            prompt_context = getattr(result, "prompt_context", None)
            if prompt_context:
                scope.set_attribute("rlm.prompt_context", sanitize_text(prompt_context))
    elif hook_name == "pre_execution":
        new_code = getattr(result, "code", None)
        if isinstance(new_code, str) and isinstance(code, str):
            scope.set_attribute("rlm.code.changed", new_code != code)
            scope.set_attribute("rlm.code.bytes", len(new_code))
            if config.capture_code:
                scope.set_attribute("rlm.code", sanitize_text(new_code))
    elif hook_name == "post_execution":
        new_result = getattr(result, "result", None)
        scope.set_attribute("rlm.result.changed", new_result is not raw_result)
        if config.capture_outputs:
            scope.set_attribute("rlm.result.preview", sanitize_value(new_result))
    elif hook_name == "post_iteration":
        stop = bool(getattr(result, "stop", False))
        scope.set_attribute("rlm.stop.requested", stop)
        new_history = getattr(result, "history", None)
        count = _count_items(new_history)
        if count is not None:
            scope.set_attribute("rlm.history.count", count)


def _run_sync(awaitable: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    new_loop = asyncio.new_event_loop()
    try:
        return new_loop.run_until_complete(awaitable)
    finally:
        new_loop.close()


def invoke_hook(
    config: OtelConfig,
    hook_name: str,
    hook: Callable[..., Any],
    *args: Any,
) -> Any:
    """Invoke a sync hook inside its span, awaiting coroutine results inside."""
    with hook_scope(config, hook_name, args[0] if args else 0) as scope:
        try:
            result = hook(*args)
            if asyncio.iscoroutine(result):
                result = _run_sync(result)
        except BaseException as exc:
            scope.set_outcome("error")
            raise exc
        _annotate_hook(scope, hook_name, args, result, config)
        return result


async def ainvoke_hook(
    config: OtelConfig,
    hook_name: str,
    hook: Callable[..., Any],
    *args: Any,
) -> Any:
    """Invoke an async hook inside its span, awaiting results inside."""
    with hook_scope(config, hook_name, args[0] if args else 0) as scope:
        try:
            result = hook(*args)
            if asyncio.iscoroutine(result):
                result = await result
        except BaseException as exc:
            scope.set_outcome("error")
            raise exc
        _annotate_hook(scope, hook_name, args, result, config)
        return result


@contextmanager
def execute_code_scope(config: OtelConfig, code: str) -> Iterator[TraceScope]:
    """Fallback span around interpreter execution when locally owned."""
    if config.interpreter_spans == "external" or (
        config.interpreter_spans == "auto" and interpreter_span_is_external()
    ):
        yield _NoopScope()
        return
    scope, token = _start_scope(
        "rlm.execute_code",
        {"rlm.code.bytes": len(code) if isinstance(code, str) else 0},
        config,
    )
    error: BaseException | None = None
    try:
        yield scope
    except BaseException as exc:
        error = exc
        raise
    finally:
        _finish_scope(scope, token, error)


# -- speculation helpers ----------------------------------------------------


def record_speculation_dispatched(tool_name: str, source: str) -> None:
    _instrument("speculation.dispatched").add(
        1, {"tool.name": tool_name, "source": source}
    )


def record_speculation_budget_denied(tool_name: str, source: str) -> None:
    _instrument("speculation.dispatched").add(
        0, {"tool.name": tool_name, "source": source, "outcome": "budget_denied"}
    )


def record_speculation_queue_wait(tool_name: str, seconds: float) -> None:
    if seconds >= 0:
        _instrument("speculation.queue.duration").record(
            seconds, {"tool.name": tool_name}
        )


def record_speculation_evicted(tool_name: str, reason: str) -> None:
    _instrument("speculation.evicted").add(
        1, {"tool.name": tool_name, "reason": reason}
    )


def record_speculation_failed(tool_name: str, error_type: str) -> None:
    _instrument("speculation.failed").add(
        1, {"tool.name": tool_name, "error.type": error_type}
    )


@contextmanager
def speculation_execute_scope(
    tool_name: str, seq: int, source: str
) -> Iterator[TraceScope]:
    """Span/metrics for an actual worker execution."""
    scope, token = _start_scope(
        "rlm.speculation.execute",
        {
            "rlm.speculation.tool": tool_name,
            "rlm.speculation.seq": seq,
            "rlm.speculation.source": source,
        },
        DEFAULT_TRACING_CONFIG,
    )
    attrs = {"tool.name": tool_name, "source": source}
    if scope.span is not None:
        _instrument("speculation.executed").add(1, attrs)
        _instrument("speculation.active").add(1, {"tool.name": tool_name})
    error: BaseException | None = None
    try:
        yield scope
    except BaseException as exc:
        error = exc
        raise
    finally:
        duration = _finish_scope(scope, token, error)
        if scope.span is not None and duration is not None:
            _instrument("speculation.active").add(-1, {"tool.name": tool_name})
            status = "failed" if error is not None else "completed"
            if isinstance(error, asyncio.CancelledError):
                status = "cancelled"
            scope.span.set_attribute("rlm.speculation.status", status)
            _instrument("speculation.execution.duration").record(
                duration, {**attrs, "status": status}
            )
            if error is not None and not isinstance(error, asyncio.CancelledError):
                record_speculation_failed(tool_name, type(error).__name__)


@contextmanager
def speculation_claim_scope(tool_name: str) -> Iterator[TraceScope]:
    """Span/metrics for a claim attempt and its wait."""
    scope, token = _start_scope(
        "rlm.speculation.claim",
        {"rlm.speculation.tool": tool_name},
        DEFAULT_TRACING_CONFIG,
    )
    error: BaseException | None = None
    try:
        yield scope
    except BaseException as exc:
        error = exc
        raise
    finally:
        duration = _finish_scope(scope, token, error)
        if scope.span is not None and duration is not None:
            attrs = {"tool.name": tool_name, "outcome": scope._outcome}
            _instrument("speculation.claimed").add(1, attrs)
            _instrument("speculation.claim.wait.duration").record(duration, attrs)


def link_claim_to_execution(
    scope: TraceScope, span_context: SpanContext | None
) -> None:
    if scope.span is None or span_context is None or not span_context.is_valid:
        return
    try:
        scope.span.add_link(span_context)
    except Exception:
        pass


def current_span_context() -> SpanContext | None:
    if not _OTEL_AVAILABLE:
        return None
    assert _otel_trace is not None
    span = _otel_trace.get_current_span()
    ctx = span.get_span_context() if span is not None else None
    return ctx if ctx is not None and ctx.is_valid else None


def enable_rlm_hooks_with_tracing(
    rlm: Any,
    *,
    pre_iteration_hook: Any = None,
    pre_execution_hook: Any = None,
    post_execution_hook: Any = None,
    post_iteration_hook: Any = None,
    otel: OtelConfig | None = None,
) -> None:
    """Deprecated forwarding alias for :func:`enable_rlm_hooks`.

    Native OpenTelemetry replaces the old MLflow-only wrapper.  This alias no
    longer requires MLflow and simply enables hooks with tracing enabled.
    """
    warnings.warn(
        "enable_rlm_hooks_with_tracing is deprecated; use enable_rlm_hooks",
        DeprecationWarning,
        stacklevel=2,
    )
    from dspy_rlm_hooks.core.patcher import enable_rlm_hooks

    enable_rlm_hooks(
        rlm,
        pre_iteration_hook=pre_iteration_hook,
        pre_execution_hook=pre_execution_hook,
        post_execution_hook=post_execution_hook,
        post_iteration_hook=post_iteration_hook,
        otel=otel,
    )
