"""Tests for the optional one-import MLflow setup."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

from dspy_rlm_hooks import mlflow as configure_mlflow
from dspy_rlm_hooks.tracing import mlflow_integration as integration


def _install_fake_mlflow(monkeypatch):
    fake_mlflow = types.ModuleType("mlflow")
    setattr(fake_mlflow, "set_tracking_uri", MagicMock())
    setattr(
        fake_mlflow,
        "set_experiment",
        MagicMock(return_value=SimpleNamespace(experiment_id="exp-1")),
    )
    setattr(fake_mlflow, "tracing", SimpleNamespace(set_destination=MagicMock()))
    setattr(fake_mlflow, "dspy", SimpleNamespace(autolog=MagicMock()))

    fake_entities = types.ModuleType("mlflow.entities")
    fake_location = types.ModuleType("mlflow.entities.trace_location")
    setattr(
        fake_location,
        "MlflowExperimentLocation",
        lambda exp_id: ("location", exp_id),
    )

    for name, module in (
        ("mlflow", fake_mlflow),
        ("mlflow.entities", fake_entities),
        ("mlflow.entities.trace_location", fake_location),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return fake_mlflow


def test_configure_sets_provider_tracking_destination_and_autolog(monkeypatch):
    fake_mlflow = _install_fake_mlflow(monkeypatch)
    ensure_calls = []
    monkeypatch.setattr(
        integration,
        "_ensure_tracer_provider",
        lambda otel_trace, provider: ensure_calls.append(provider),
    )
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "My-Experiment")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_USE_DEFAULT_TRACER_PROVIDER", raising=False)

    exp = integration.configure_mlflow_tracing(
        tracking_uri="http://mlflow:5000",
        tracer_provider="provided-provider",
    )

    assert exp.experiment_id == "exp-1"
    assert ensure_calls == ["provided-provider"]
    fake_mlflow.set_tracking_uri.assert_called_once_with("http://mlflow:5000")
    fake_mlflow.set_experiment.assert_called_once_with("My-Experiment")
    fake_mlflow.tracing.set_destination.assert_called_once_with(("location", "exp-1"))
    fake_mlflow.dspy.autolog.assert_called_once_with(
        log_compiles=True,
        log_evals=True,
        log_traces_from_compile=True,
    )
    assert os.environ["MLFLOW_USE_DEFAULT_TRACER_PROVIDER"] == "false"


def test_configure_quiets_mlflow_logger_by_default(monkeypatch):
    _install_fake_mlflow(monkeypatch)
    monkeypatch.setattr(integration, "_ensure_tracer_provider", lambda *a: None)
    mlflow_logger = logging.getLogger("mlflow")
    async_logger = logging.getLogger("mlflow.tracing.export.async_export_queue")
    previous = mlflow_logger.level
    previous_async = async_logger.level
    mlflow_logger.setLevel(logging.WARNING)
    async_logger.setLevel(logging.INFO)
    try:
        integration.configure_mlflow_tracing()
        assert mlflow_logger.level == logging.ERROR
        assert async_logger.level == logging.ERROR
    finally:
        mlflow_logger.setLevel(previous)
        async_logger.setLevel(previous_async)


def test_configure_quiet_false_leaves_mlflow_logger_level(monkeypatch):
    _install_fake_mlflow(monkeypatch)
    monkeypatch.setattr(integration, "_ensure_tracer_provider", lambda *a: None)
    mlflow_logger = logging.getLogger("mlflow")
    previous = mlflow_logger.level
    mlflow_logger.setLevel(logging.WARNING)
    try:
        integration.configure_mlflow_tracing(quiet=False)
        assert mlflow_logger.level == logging.WARNING
    finally:
        mlflow_logger.setLevel(previous)


def test_public_mlflow_helper_forwards_quiet(monkeypatch):
    calls = []
    monkeypatch.setattr(
        integration,
        "configure_mlflow_tracing",
        lambda **kwargs: calls.append(kwargs) or "experiment",
    )

    result = configure_mlflow(quiet=False)

    assert result == "experiment"
    assert calls[0]["quiet"] is False


def test_configure_skips_autolog_when_disabled(monkeypatch):
    fake_mlflow = _install_fake_mlflow(monkeypatch)
    monkeypatch.setattr(integration, "_ensure_tracer_provider", lambda *a: None)

    integration.configure_mlflow_tracing(autolog=False)
    fake_mlflow.dspy.autolog.assert_not_called()


def test_ensure_provider_installs_sdk_when_unset(monkeypatch):
    class ProxyTracerProvider:
        pass

    set_calls = []
    fake_trace = SimpleNamespace(
        ProxyTracerProvider=ProxyTracerProvider,
        get_tracer_provider=lambda: ProxyTracerProvider(),
        set_tracer_provider=lambda p: set_calls.append(p),
    )
    monkeypatch.setattr(
        integration,
        "_import_required",
        lambda name, extra: SimpleNamespace(TracerProvider=lambda: "sdk-provider"),
    )

    integration._ensure_tracer_provider(fake_trace, None)
    assert set_calls == ["sdk-provider"]


def test_ensure_provider_preserves_existing_provider(monkeypatch):
    class ProxyTracerProvider:
        pass

    existing = SimpleNamespace(kind="existing")
    set_calls = []
    fake_trace = SimpleNamespace(
        ProxyTracerProvider=ProxyTracerProvider,
        get_tracer_provider=lambda: existing,
        set_tracer_provider=lambda p: set_calls.append(p),
    )
    monkeypatch.setattr(
        integration,
        "_import_required",
        lambda name, extra: (_ for _ in ()).throw(AssertionError("should not load")),
    )

    integration._ensure_tracer_provider(fake_trace, None)
    assert set_calls == []


def test_public_mlflow_helper_uses_explicit_arguments(monkeypatch):
    fake_mlflow = _install_fake_mlflow(monkeypatch)
    monkeypatch.setattr(integration, "_ensure_tracer_provider", lambda *a: None)

    exp = configure_mlflow(
        tracking_uri="http://localhost:5000",
        experiment="RLM-Optimization",
    )

    assert exp.experiment_id == "exp-1"
    fake_mlflow.set_tracking_uri.assert_called_once_with("http://localhost:5000")
    fake_mlflow.set_experiment.assert_called_once_with("RLM-Optimization")
    fake_mlflow.dspy.autolog.assert_called_once_with(
        log_compiles=True,
        log_evals=True,
        log_traces_from_compile=True,
    )


def test_public_mlflow_helper_requires_call():
    script = """
import sys
import types
from types import SimpleNamespace

calls = []
fake = types.ModuleType("mlflow")
fake.set_tracking_uri = lambda uri: calls.append(("uri", uri))
fake.set_experiment = lambda name: (
    calls.append(("experiment", name)),
    SimpleNamespace(experiment_id="42"),
)[1]
fake.tracing = SimpleNamespace(
    set_destination=lambda loc: calls.append(("destination", loc))
)
fake.dspy = SimpleNamespace(autolog=lambda **kw: calls.append(("autolog", kw)))
entities = types.ModuleType("mlflow.entities")
location = types.ModuleType("mlflow.entities.trace_location")

class MlflowExperimentLocation:
    def __init__(self, experiment_id):
        self.experiment_id = experiment_id

location.MlflowExperimentLocation = MlflowExperimentLocation

sys.modules["mlflow"] = fake
sys.modules["mlflow.entities"] = entities
sys.modules["mlflow.entities.trace_location"] = location

from dspy_rlm_hooks import mlflow
assert calls == []

mlflow(
    tracking_uri="http://localhost:5000",
    experiment="RLM-Optimization",
)

assert ("uri", "http://localhost:5000") in calls
assert ("experiment", "RLM-Optimization") in calls
assert any(kind == "destination" for kind, _ in calls)
autolog = [data for kind, data in calls if kind == "autolog"][0]
assert autolog == {
    "log_compiles": True,
    "log_evals": True,
    "log_traces_from_compile": True,
}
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


def test_import_required_loads_sdk_trace_and_rejects_unknown():
    import opentelemetry.sdk.trace as sdk_trace
    import pytest

    assert (
        integration._import_required("opentelemetry.sdk.trace", "mlflow") is sdk_trace
    )
    with pytest.raises(ImportError, match="bogus is required for MLflow tracing"):
        integration._import_required("bogus", "mlflow")


def test_ensure_provider_uses_explicit_tracer_provider():
    set_calls = []
    fake_trace = SimpleNamespace(
        set_tracer_provider=lambda provider: set_calls.append(provider)
    )

    integration._ensure_tracer_provider(fake_trace, "explicit-provider")
    assert set_calls == ["explicit-provider"]


def test_configure_warns_when_trace_location_unavailable(monkeypatch, caplog):
    import logging

    fake_mlflow = _install_fake_mlflow(monkeypatch)
    monkeypatch.setattr(integration, "_ensure_tracer_provider", lambda *a: None)
    location_module = sys.modules["mlflow.entities.trace_location"]
    delattr(location_module, "MlflowExperimentLocation")

    with caplog.at_level(logging.WARNING):
        exp = integration.configure_mlflow_tracing(autolog=False)

    assert exp.experiment_id == "exp-1"
    fake_mlflow.tracing.set_destination.assert_not_called()
    assert "tracing destination setup is unavailable" in caplog.text


def test_configure_warns_when_dspy_autolog_unavailable(monkeypatch, caplog):
    import logging

    fake_mlflow = _install_fake_mlflow(monkeypatch)
    monkeypatch.setattr(integration, "_ensure_tracer_provider", lambda *a: None)
    fake_mlflow.dspy = SimpleNamespace()

    with caplog.at_level(logging.WARNING):
        exp = integration.configure_mlflow_tracing()

    assert exp.experiment_id == "exp-1"
    assert "DSPy autologging is unavailable" in caplog.text
