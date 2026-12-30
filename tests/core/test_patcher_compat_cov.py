"""Coverage tests for patcher.py and predict_rlm_compat.py fallback branches.

Targets the remaining uncovered lines:

- ``patcher._max_iterations`` raising ``AttributeError`` when neither
  ``max_iters`` nor ``max_iterations`` is present (line 75)
- ``predict_rlm_compat``'s async ``_wrapped_aexecute_iteration`` persistent
  ``repl_globals`` replacement (lines 238-239)
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from dspy.primitives.repl_types import REPLHistory

from dspy_rlm_hooks.core.patcher import _max_iterations
from dspy_rlm_hooks.core.predict_rlm_compat import enable_predict_rlm_hooks
from dspy_rlm_hooks.core.types import PreIterationOutput


class TestMaxIterations:
    def test_max_iterations_raises_when_missing(self):
        """``_max_iterations`` raises when neither iteration-cap attribute exists."""

        class NoMax:
            pass

        with pytest.raises(AttributeError, match="max_iters"):
            _max_iterations(NoMax())


class TestAsyncPersistentPythonCode:
    @pytest.mark.asyncio
    async def test_async_persistent_python_code_sets_repl_globals(self):
        """The async pre-iteration wrapper replaces ``repl.repl_globals`` when the
        hook supplies explicit persistent code."""
        mock = MagicMock(name="PredictRLM_instance")
        mock._execute_iteration = MagicMock(return_value="result")
        mock._aexecute_iteration = AsyncMock(return_value="async_result")
        mock._process_execution_result = MagicMock(return_value="processed_result")
        mock.generate_action = MagicMock()
        mock.generate_action.forward = MagicMock(
            return_value=MagicMock(code="generated code", reasoning="thinking"),
        )
        mock.generate_action.aforward = AsyncMock(
            return_value=MagicMock(code="generated async code", reasoning="thinking"),
        )
        mock.max_iterations = 10
        mock.verbose = False

        def code_hook(iteration, variables, history, input_args):
            return PreIterationOutput(persistent_python_code="import os")

        async def mock_aexecute(
            self,
            repl,
            variables,
            history,
            iteration,
            input_args,
            output_field_names,
            **kw,
        ):
            return "result"

        mock._aexecute_iteration = mock_aexecute
        enable_predict_rlm_hooks(mock, pre_iteration_hook=code_hook)

        repl = MagicMock()
        repl.repl_globals = None
        await mock._aexecute_iteration(  # ty: ignore[missing-argument]
            repl, [], MagicMock(), 0, {}, ["answer"]
        )

        assert repl.repl_globals == "import os"


class TestTerminationReason:
    def test_history_type_import_failure_falls_back_to_submitted(self, monkeypatch):
        from types import SimpleNamespace

        from dspy_rlm_hooks.core import patcher

        def broken_history_type():
            raise RuntimeError("no dspy")

        monkeypatch.setattr(patcher, "_repl_history_type", broken_history_type)
        assert (
            patcher._termination_reason(SimpleNamespace(), "result", 0) == "submitted"
        )

    def test_history_at_last_iteration_returns_max_iterations(self):
        from types import SimpleNamespace

        from dspy.primitives.repl_types import REPLHistory

        from dspy_rlm_hooks.core import patcher

        rlm = SimpleNamespace(max_iters=1)
        assert (
            patcher._termination_reason(rlm, REPLHistory(entries=[]), 0)
            == "max_iterations"
        )


class TestIterationCancellationAndFailure:
    def test_sync_iteration_records_cancel_and_reraises(self, monkeypatch):
        import asyncio
        from types import SimpleNamespace

        from dspy_rlm_hooks.core import patcher

        def boom(*args, **kwargs):
            raise asyncio.CancelledError()

        monkeypatch.setattr(patcher, "_execute_iteration_impl", boom)
        rlm = SimpleNamespace(max_iters=2)
        with pytest.raises(asyncio.CancelledError):
            patcher._execute_iteration(
                rlm, None, [], REPLHistory(entries=[]), 0, {}, []
            )

    @pytest.mark.asyncio
    async def test_async_iteration_records_cancel_and_reraises(self, monkeypatch):
        import asyncio
        from types import SimpleNamespace

        from dspy_rlm_hooks.core import patcher

        async def boom(*args, **kwargs):
            raise asyncio.CancelledError()

        monkeypatch.setattr(patcher, "_aexecute_iteration_impl", boom)
        rlm = SimpleNamespace(max_iters=2)
        with pytest.raises(asyncio.CancelledError):
            await patcher._aexecute_iteration(
                rlm, None, [], REPLHistory(entries=[]), 0, {}, []
            )

    @pytest.mark.asyncio
    async def test_async_iteration_records_failure_and_reraises(self, monkeypatch):
        from types import SimpleNamespace

        from dspy_rlm_hooks.core import patcher

        async def boom(*args, **kwargs):
            raise RuntimeError("iteration failed")

        monkeypatch.setattr(patcher, "_aexecute_iteration_impl", boom)
        rlm = SimpleNamespace(max_iters=2)
        with pytest.raises(RuntimeError, match="iteration failed"):
            await patcher._aexecute_iteration(
                rlm, None, [], REPLHistory(entries=[]), 0, {}, []
            )


def test_enable_rlm_hooks_reattaches_speculation_wrappers(mock_rlm):
    from dspy_rlm_hooks import disable_rlm_hooks, enable_rlm_hooks

    spec_iter = MagicMock()
    spec_aiter = MagicMock()
    mock_rlm._speculation_execute_iteration_wrapper = spec_iter
    mock_rlm._speculation_aexecute_iteration_wrapper = spec_aiter

    enable_rlm_hooks(mock_rlm)

    try:
        assert mock_rlm._execute_iteration is spec_iter
        assert mock_rlm._aexecute_iteration is spec_aiter
        assert mock_rlm._speculation_original_execute_iteration is not None
        assert mock_rlm._speculation_original_aexecute_iteration is not None
    finally:
        disable_rlm_hooks(mock_rlm)
