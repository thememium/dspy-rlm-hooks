"""Native OpenTelemetry tracing tests."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from dspy_rlm_hooks import (
    OtelConfig,
    PostExecutionOutput,
    PostIterationOutput,
    PreExecutionOutput,
    PreIterationOutput,
    disable_rlm_hooks,
    enable_rlm_hooks,
)
from dspy_rlm_hooks.core.tracing import external_interpreter_spans
from dspy_rlm_hooks.speculation.hooks import make_real_hooks
from dspy_rlm_hooks.speculation.session import Launcher, ToolRegistry
from dspy_rlm_hooks.speculation.store import SpecStore


@pytest.fixture(scope="module")
def otel_env():
    """Configure SDK providers once for this module's process."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    reader = InMemoryMetricReader()
    metrics.set_meter_provider(MeterProvider(metric_readers=[reader]))
    yield exporter, reader
    exporter.clear()


@pytest.fixture(autouse=True)
def clear_spans(otel_env):
    exporter, _ = otel_env
    exporter.clear()
    yield
    exporter.clear()


def _action(code="x = 1"):
    action = MagicMock()
    action.code = code
    action.reasoning = "reasoning"
    return action


def _make_rlm(mock_repl, mock_history, processed=None, action=None):
    rlm = MagicMock()
    rlm._execute_iteration = MagicMock()
    rlm._aexecute_iteration = MagicMock()
    rlm._process_execution_result = MagicMock(
        return_value=processed if processed is not None else mock_history
    )
    action = action or _action()
    rlm.generate_action = MagicMock(return_value=action)
    rlm.generate_action.acall = AsyncMock(return_value=action)
    rlm.max_iters = 2
    rlm.verbose = False
    rlm._execute_code = MagicMock(return_value="mock_result")
    return rlm


def _spans(otel_env):
    exporter, _ = otel_env
    return exporter.get_finished_spans()


def _by_name(otel_env, name):
    return [s for s in _spans(otel_env) if s.name == name]


def test_no_provider_is_noop_and_disable_restores(mock_repl, mock_history):
    rlm = _make_rlm(mock_repl, mock_history)
    enable_rlm_hooks(rlm)
    result = rlm._execute_iteration(mock_repl, [], mock_history, 0, {}, ["answer"])
    assert result is mock_history
    disable_rlm_hooks(rlm)
    assert "_execute_iteration" not in rlm.__dict__
    disable_rlm_hooks(rlm)  # idempotent


def test_iteration_hook_and_execute_spans(otel_env, mock_repl, mock_history):
    rlm = _make_rlm(mock_repl, mock_history)

    def pre_iteration(iteration, variables, history, input_args):
        return PreIterationOutput(extra_vars={"a": 1}, python_code="y = 2")

    def pre_execution(iteration, code, variables, history, input_args):
        return PreExecutionOutput(code=code + "\nz = 3")

    def post_execution(iteration, code, result, variables, history, input_args):
        return PostExecutionOutput(result=result)

    def post_iteration(iteration, pred, code, result, history):
        return PostIterationOutput(history=history)

    enable_rlm_hooks(
        rlm,
        pre_iteration_hook=pre_iteration,
        pre_execution_hook=pre_execution,
        post_execution_hook=post_execution,
        post_iteration_hook=post_iteration,
    )
    result = rlm._execute_iteration(
        mock_repl, [], mock_history, 0, {"q": "x"}, ["answer"]
    )
    assert result is mock_history

    spans = _spans(otel_env)
    names = [s.name for s in spans]
    assert names.count("rlm.iteration") == 1
    for hook in ("pre_iteration", "pre_execution", "post_execution", "post_iteration"):
        assert names.count(f"rlm.hook.{hook}") == 1
    assert names.count("rlm.execute_code") == 1

    iteration = _by_name(otel_env, "rlm.iteration")[0]
    assert iteration.attributes["rlm.iteration.index"] == 1
    assert iteration.attributes["rlm.termination.reason"] == "continue"
    assert iteration.parent is None
    for span in spans:
        if span is iteration:
            continue
        assert span.parent is not None
        assert span.parent.span_id == iteration.context.span_id
        assert span.context.trace_id == iteration.context.trace_id


def test_async_hooks_complete_inside_spans(otel_env, mock_repl, mock_history):
    rlm = _make_rlm(mock_repl, mock_history)

    async def pre_iteration(iteration, variables, history, input_args):
        await asyncio.sleep(0)
        return PreIterationOutput()

    async def post_execution(iteration, code, result, variables, history, input_args):
        await asyncio.sleep(0)
        return PostExecutionOutput(result=result)

    enable_rlm_hooks(
        rlm,
        pre_iteration_hook=pre_iteration,
        post_execution_hook=post_execution,
    )
    result = asyncio.run(
        rlm._aexecute_iteration(mock_repl, [], mock_history, 0, {}, ["answer"])
    )
    assert result is mock_history
    assert len(_by_name(otel_env, "rlm.iteration")) == 1
    pre = _by_name(otel_env, "rlm.hook.pre_iteration")[0]
    assert pre.end_time >= pre.start_time
    assert _by_name(otel_env, "rlm.hook.post_execution")


def test_default_telemetry_contains_no_content(otel_env, mock_repl, mock_history):
    secret = "SECRET_CANARY_123"
    rlm = _make_rlm(mock_repl, mock_history, action=_action(f"print('{secret}')"))

    def pre_iteration(iteration, variables, history, input_args):
        return PreIterationOutput(
            extra_vars={"secret": secret},
            python_code=f"value = '{secret}'",
            prompt_context=secret,
        )

    enable_rlm_hooks(
        rlm,
        pre_iteration_hook=pre_iteration,
        otel=OtelConfig(
            capture_code=False, capture_inputs=False, capture_outputs=False
        ),
    )
    rlm._execute_iteration(mock_repl, [], mock_history, 0, {"q": secret}, ["answer"])
    exported = _spans(otel_env)
    assert exported
    for span in exported:
        for key, value in (span.attributes or {}).items():
            assert secret not in str(value), f"{key} leaked content"


def test_opt_in_content_capture_is_never_truncated(otel_env, mock_repl, mock_history):
    rlm = _make_rlm(mock_repl, mock_history)

    long_code = "y = 2\n" * 1000
    long_context = "context " * 1000

    def pre_iteration(iteration, variables, history, input_args):
        return PreIterationOutput(
            python_code=long_code,
            prompt_context=long_context,
        )

    enable_rlm_hooks(
        rlm,
        pre_iteration_hook=pre_iteration,
        otel=OtelConfig(capture_code=True, capture_inputs=True),
    )
    rlm._execute_iteration(mock_repl, [], mock_history, 0, {}, ["answer"])
    pre = _by_name(otel_env, "rlm.hook.pre_iteration")[0]
    assert pre.attributes["rlm.code"] == long_code
    assert pre.attributes["rlm.prompt_context"] == long_context
    assert pre.attributes["rlm.variables.injected"] == 0


def test_hook_exception_records_type_not_message(otel_env, mock_repl, mock_history):
    rlm = _make_rlm(mock_repl, mock_history)

    def pre_iteration(iteration, variables, history, input_args):
        raise ValueError("SECRET_ERROR_TEXT")

    enable_rlm_hooks(rlm, pre_iteration_hook=pre_iteration)
    with pytest.raises(ValueError):
        rlm._execute_iteration(mock_repl, [], mock_history, 0, {}, ["answer"])
    pre = _by_name(otel_env, "rlm.hook.pre_iteration")[0]
    assert pre.attributes["error.type"] == "ValueError"
    assert pre.status.status_code.name == "ERROR"
    assert "SECRET_ERROR_TEXT" not in str(pre.events)
    assert pre.status.description in (None, "")


def test_external_interpreter_spans_suppressed(otel_env, mock_repl, mock_history):
    rlm = _make_rlm(mock_repl, mock_history)
    enable_rlm_hooks(rlm)
    with external_interpreter_spans():
        rlm._execute_iteration(mock_repl, [], mock_history, 0, {}, ["answer"])
    assert not _by_name(otel_env, "rlm.execute_code")


def test_disable_flag_emits_no_spans(otel_env, mock_repl, mock_history):
    rlm = _make_rlm(mock_repl, mock_history)
    enable_rlm_hooks(rlm, otel=OtelConfig(enabled=False))
    rlm._execute_iteration(mock_repl, [], mock_history, 0, {}, ["answer"])
    assert not _spans(otel_env)


def test_iteration_and_hook_metrics(otel_env, mock_repl, mock_history):
    _, reader = otel_env
    rlm = _make_rlm(mock_repl, mock_history)

    def pre_iteration(iteration, variables, history, input_args):
        return PreIterationOutput()

    enable_rlm_hooks(rlm, pre_iteration_hook=pre_iteration)
    rlm._execute_iteration(mock_repl, [], mock_history, 0, {}, ["answer"])
    metric_names = set()
    for rm in reader.get_metrics_data().resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                metric_names.add(metric.name)
    assert "rlm.iteration.count" in metric_names
    assert "rlm.iteration.duration" in metric_names
    assert "rlm.hook.calls" in metric_names
    assert "rlm.hook.duration" in metric_names


def test_speculation_spans_parent_link_and_metrics(otel_env):
    _, reader = otel_env
    registry = ToolRegistry()
    registry.register(
        "lookup",
        lambda x: (time.sleep(0.01), x * 2)[1],
        speculatable=True,
        pure=True,
    )
    store = SpecStore()
    bus = MagicMock()
    launcher = Launcher(store, bus=bus, latency_aware=False)
    try:
        with trace.get_tracer("test").start_as_current_span("test.parent"):
            tool_spec = registry.get("lookup")
            assert tool_spec is not None
            spec = launcher.dispatch(tool_spec, (3,), {}, "shadow")
            assert spec is not None
            assert spec.wait(2.0)
        hooks = make_real_hooks(registry, store, launcher, bus)
        assert hooks["lookup"](3) == 6

        spans = _spans(otel_env)
        worker = [s for s in spans if s.name == "rlm.speculation.execute"][0]
        parent = [s for s in spans if s.name == "test.parent"][0]
        assert worker.parent.span_id == parent.context.span_id
        claim = [s for s in spans if s.name == "rlm.speculation.claim"]
        assert claim
        assert claim[0].links
        assert claim[0].links[0].context.span_id == worker.context.span_id
        assert claim[0].links[0].context.trace_id == worker.context.trace_id
    finally:
        launcher.shutdown()

    evicted = 0
    for rm in reader.get_metrics_data().resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                if metric.name == "rlm.speculation.executed":
                    evicted += 1
    assert evicted == 1


def test_event_bus_unsubscribe_and_bounded_history():
    from dspy_rlm_hooks.speculation.session import EventBus

    bus = EventBus(max_history=2)
    calls = []
    fn = lambda kind, data: calls.append(kind)  # noqa: E731
    bus.subscribe(fn)
    bus.emit("a")
    bus.emit("b")
    bus.emit("c")
    assert [kind for kind, _ in bus.history] == ["b", "c"]
    bus.unsubscribe(fn)
    bus.unsubscribe(fn)
    bus.emit("d")
    assert calls == ["a", "b", "c"]


def test_package_works_without_opentelemetry_installed():
    """Importing and running hooks must not require the optional OTEL extra."""
    import subprocess
    import sys

    script = """
import sys
from unittest.mock import MagicMock

class BlockOTel:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "opentelemetry" or fullname.startswith("opentelemetry."):
            raise ModuleNotFoundError(
                "No module named 'opentelemetry'", name="opentelemetry"
            )
        return None

sys.meta_path.insert(0, BlockOTel())

from dspy_rlm_hooks import (
    PreIterationOutput,
    OtelConfig,
    disable_rlm_hooks,
    enable_rlm_hooks,
)
from dspy_rlm_hooks.core import tracing

assert tracing._OTEL_AVAILABLE is False

rlm = MagicMock()
rlm._execute_iteration = MagicMock()
rlm._aexecute_iteration = MagicMock()
rlm._process_execution_result = MagicMock(return_value=MagicMock())
action = MagicMock()
action.code = "x = 1"
action.reasoning = "r"
rlm.generate_action = MagicMock(return_value=action)
rlm.max_iters = 2
rlm.verbose = False
rlm._execute_code = MagicMock(return_value="ok")
repl = MagicMock()
repl.repl_globals = ""
repl.execute = MagicMock(return_value="ok")
history = MagicMock()
history.entries = []

def pre_iteration(iteration, variables, history, input_args):
    return PreIterationOutput(extra_vars={"a": 1})

enable_rlm_hooks(
    rlm,
    pre_iteration_hook=pre_iteration,
    otel=OtelConfig(capture_code=True),
)
result = rlm._execute_iteration(repl, [], history, 0, {}, ["answer"])
assert result is rlm._process_execution_result.return_value
disable_rlm_hooks(rlm)
print("ok")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")
