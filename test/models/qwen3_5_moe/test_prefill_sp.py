# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP (CPU): which prefills run sequence-parallel (prefill_sp_rows), and the
mixer / MoE all-reduce helper: an all-reduce outside a sequence-parallel prefill, a reduce-scatter of the rows inside
one. The in-model check is token identity with the all-reduce run as reduce-scatter + all-gather (same sums).

Run:
    pytest test/models/qwen3_5_moe/test_prefill_sp.py -v
"""
import pytest
import torch

import vllm_neuron.model.qwen3_5_moe.model_bf16 as m

H = 64
FLAGS = ("VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP", "VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL",
         "VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR")


class _Group:
    """Records the collectives; world_size ranks of which this is one."""

    def __init__(self, world_size):
        self.world_size = world_size
        self.calls = []

    def all_reduce(self, t):
        self.calls.append(("all_reduce", tuple(t.shape)))
        return t * self.world_size

    def reduce_scatter(self, t, dim=0):
        self.calls.append(("reduce_scatter", tuple(t.shape), dim))
        return t.chunk(self.world_size, dim=dim)[0] * self.world_size


@pytest.mark.parametrize("sp,fused,fused_dec,rows,world,expect", [
    ("1", "1", None, 8192, 128, True),     # MOE_FUSED_AR is on unless set to 0
    ("1", "1", None, 4096, 128, True),
    ("1", "1", None, 2176, 128, True),     # a b1 production-length prefill (17 rows per rank)
    ("1", "1", None, 1024, 128, False),    # below the default 2048 rows
    ("1", "1", None, 4224, 128, True),
    ("1", "1", None, 4100, 128, False),    # not a multiple of the TP size
    ("1", None, None, 8192, 128, False),   # needs the fused MoE all-reduce in prefill
    ("1", "1", "0", 8192, 128, False),     # ... and the fused MoE all-reduce itself
    (None, "1", None, 8192, 128, False),
    ("1", "1", None, 8192, 1, False),
])
def test_prefill_sp_rows(monkeypatch, sp, fused, fused_dec, rows, world, expect):
    for name, v in zip(FLAGS, (sp, fused, fused_dec)):
        if v is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, v)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP_MIN_ROWS", raising=False)
    assert m.prefill_sp_rows(torch.zeros(rows, H), world) is expect


def test_prefill_sp_min_rows_env(monkeypatch):
    for name in FLAGS:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP_MIN_ROWS", "1024")
    assert m.prefill_sp_rows(torch.zeros(1024, H), 128)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP_MIN_ROWS", "4096")
    assert not m.prefill_sp_rows(torch.zeros(2176, H), 128)


def test_prefill_all_reduce(monkeypatch):
    g = _Group(4)
    t = torch.arange(8 * H, dtype=torch.float32).reshape(1, 8, H)
    monkeypatch.setattr(m, "_PREFILL_SP", False)
    assert torch.equal(m.prefill_all_reduce(g, t), t * 4)
    monkeypatch.setattr(m, "_PREFILL_SP", True)
    out = m.prefill_all_reduce(g, t)
    assert out.shape == (2, H) and torch.equal(out, t.reshape(8, H)[:2] * 4)
    assert g.calls == [("all_reduce", (1, 8, H)), ("reduce_scatter", (8, H), 0)]
