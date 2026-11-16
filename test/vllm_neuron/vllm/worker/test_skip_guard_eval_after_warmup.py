# SPDX-License-Identifier: Apache-2.0
"""model_forward_context with VLLM_NEURON_BACKEND_SKIP_GUARD_EVAL_AFTER_WARMUP.

Before the worker's warm-up ends (mark_warmup_done), and with the flag off, a model forward runs under
set_stance("fail_on_recompile"). After the warm-up, with the flag on, it also skips the dynamo guard evaluation
(skip_guard_eval_unsafe=True). A function compiled during the warm-up gives the same results with the guard evaluation
skipped.

Run:
    pytest test/vllm_neuron/vllm/worker/test_skip_guard_eval_after_warmup.py -v
"""
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import vllm_neuron.utils.neuron_utils as nu

CONFIG = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False))


@pytest.fixture(autouse=True)
def _reset_warmup(monkeypatch):
    monkeypatch.setattr(nu, "_warmup_done", False)
    monkeypatch.setattr(nu.envs, "VLLM_NEURON_CPU_MODE", False, raising=False)


def _stance_args(warmed):
    if warmed:
        nu.mark_warmup_done()
    with mock.patch.object(torch.compiler, "set_stance") as stance:
        nu.model_forward_context(CONFIG)
    return stance.call_args


@pytest.mark.parametrize("flag,warmed,skip", [(False, False, False), (False, True, False), (True, False, False),
                                              (True, True, True)])
def test_stance(monkeypatch, flag, warmed, skip):
    monkeypatch.setattr(nu.envs, "VLLM_NEURON_BACKEND_SKIP_GUARD_EVAL_AFTER_WARMUP", flag, raising=False)
    args = _stance_args(warmed)
    assert args.args == ("fail_on_recompile",)
    assert args.kwargs == ({"skip_guard_eval_unsafe": True} if skip else {})


def test_compiled_function_after_warmup(monkeypatch):
    """A function compiled during the warm-up gives the same results with the guard evaluation skipped."""
    monkeypatch.setattr(nu.envs, "VLLM_NEURON_BACKEND_SKIP_GUARD_EVAL_AFTER_WARMUP", True, raising=False)
    f = torch.compile(lambda a: a * 2 + 1, backend="eager", dynamic=False, fullgraph=True)
    x = torch.arange(4.0)
    ref = f(x)  # warm-up: compile, outside the forward stance (as the worker's warm-up)
    nu.mark_warmup_done()
    with nu.model_forward_context(CONFIG):
        assert torch.equal(f(x), ref)
        assert torch.equal(f(x + 1), x * 2 + 3)  # new values, same graph


def test_unwarmed_shape_after_warmup_raises(monkeypatch):
    """With the guard evaluation skipped, a shape that no warm-up compiled still fails (fail_on_recompile) instead of
    running one of the warmed graphs: the guards that tell the compiled graphs apart (here the input shapes) still
    run."""
    monkeypatch.setattr(nu.envs, "VLLM_NEURON_BACKEND_SKIP_GUARD_EVAL_AFTER_WARMUP", True, raising=False)
    f = torch.compile(lambda a: a * 2 + 1, backend="eager", dynamic=False, fullgraph=True)
    a4, a8 = torch.arange(4.0), torch.arange(8.0)
    f(a4), f(a8)  # warm-up: two graphs, outside the forward stance (as the worker's warm-up)
    nu.mark_warmup_done()
    with nu.model_forward_context(CONFIG):
        assert torch.equal(f(a4 + 1), a4 * 2 + 3) and torch.equal(f(a8 + 1), a8 * 2 + 3)
    with pytest.raises(RuntimeError, match="recompil"):
        with nu.model_forward_context(CONFIG):
            f(torch.arange(16.0))


def test_mark_warmup_done_false_restores_full_guards(monkeypatch):
    monkeypatch.setattr(nu.envs, "VLLM_NEURON_BACKEND_SKIP_GUARD_EVAL_AFTER_WARMUP", True, raising=False)
    nu.mark_warmup_done()
    nu.mark_warmup_done(False)  # a new warm-up starts
    with mock.patch.object(torch.compiler, "set_stance") as stance:
        nu.model_forward_context(CONFIG)
    assert stance.call_args.kwargs == {}
