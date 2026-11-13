# SPDX-License-Identifier: Apache-2.0
"""``VLLM_NEURON_WORKER_GC_FREEZE=1`` freezes the worker heap after the warm-up (vllm/worker/worker_gc.py).

On the GLM branches a composite once dropped the caller, so the knob did nothing. This test runs the worker's warm-up
entry on its early-return path (no model loaded) and checks the freeze ran: the log line and the collect + freeze calls.
It fails when the caller is missing.
"""

from __future__ import annotations

import logging

import pytest

from vllm_neuron.vllm.worker import neuron_worker, worker_gc


class _Gc:
    def __init__(self):
        self.calls = []

    def collect(self):
        self.calls.append("collect")

    def freeze(self):
        self.calls.append("freeze")

    def get_freeze_count(self):
        return 42

    def isenabled(self):
        return True

    def get_threshold(self):
        return (2000, 10, 10)


@pytest.mark.parametrize("on", [True, False])
def test_the_warm_up_freezes_the_worker_heap(monkeypatch, caplog, on):
    fake = _Gc()
    monkeypatch.setattr(worker_gc, "gc", fake)
    monkeypatch.delenv(worker_gc.POLICY_ENV, raising=False)
    monkeypatch.delenv(worker_gc.LOG_ENV, raising=False)
    monkeypatch.setenv(worker_gc.FREEZE_ENV, "1" if on else "0")
    monkeypatch.setattr(worker_gc, "_WORKER_GC", None)
    worker = neuron_worker.NeuronWorker.__new__(neuron_worker.NeuronWorker)
    worker.model_runner = None  # the warm-up's first early return
    with caplog.at_level(logging.INFO, logger=worker_gc.logger.name):
        times = worker.compile_or_warm_up_model()
    assert times.language_model == 0.0
    frozen = [r for r in caplog.records if "worker GC heap frozen" in r.getMessage()]
    if on:
        assert (
            fake.calls == ["collect", "freeze"]
            and frozen
            and "42 objects" in frozen[0].getMessage()
        )
    else:
        assert fake.calls == [] and not frozen
