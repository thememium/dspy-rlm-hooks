"""Tests for the optional one-import MLflow setup."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

# Keep collection from auto-configuring with no mlflow installed.
os.environ["DSPY_RLM_HOOKS_MLFLOW_AUTOCONFIGURE"] = "0"

from dspy_rlm_hooks import mlflow as integration  # noqa: E402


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


def test_auto_configure_flag(monkeypatch):
    monkeypatch.setenv("DSPY_RLM_HOOKS_MLFLOW_AUTOCONFIGURE", "0")
    assert integration._auto_configure_enabled() is False
    monkeypatch.setenv("DSPY_RLM_HOOKS_MLFLOW_AUTOCONFIGURE", "1")
    assert integration._auto_configure_enabled() is True


def test_simple_import_auto_configures(monkeypatch):
    script = """
import os
import sys
import types
from types import SimpleNamespace

os.environ["DSPY_RLM_HOOKS_MLFLOW_AUTOCONFIGURE"] = "1"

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
os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow:5000"

import dspy_rlm_hooks.mlflow  # noqa: F401

assert ("uri", "http://mlflow:5000") in calls
assert ("experiment", "RLM-Optimization") in calls
assert any(kind == "destination" for kind, _ in calls)
assert any(kind == "autolog" for kind, _ in calls)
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
