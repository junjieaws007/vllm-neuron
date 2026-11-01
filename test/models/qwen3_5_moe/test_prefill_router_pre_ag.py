# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_PRE_AG (CPU): the sequence-parallel prefill router run on this rank's own
normed rows before the MoE all-gather (Qwen3_5MoeExperts._prefill_router_local) gives exactly the affinities of
_prefill_router on the gathered rows (router-SP selects the same rows out of the gathered tensor), on 4 TP ranks run as
threads with an in-process all_gather. Also the gate (off by default, None below the router-SP row minimum) and the
order edge in front of the MoE all-gather (x - |nan_to_num(a[0] * 0)|), which must return x bit for bit.

Run:
    pytest test/models/qwen3_5_moe/test_prefill_router_pre_ag.py -v
"""
import threading

import pytest
import torch
import torch.nn as nn

import vllm_neuron.model.qwen3_5_moe.model_bf16 as mb
from vllm_neuron import envs

FLAG = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_PRE_AG"
W, H, E, K = 4, 64, 16, 4  # TP ranks, hidden, experts, top-k


class _Comm:
    def __init__(self, n):
        self.n, self.barrier, self.slots = n, threading.Barrier(n), [None] * n

    def exchange(self, rank, x):
        self.barrier.wait()
        self.slots[rank] = x.clone()
        self.barrier.wait()
        parts = list(self.slots)
        self.barrier.wait()
        return parts


class _Group:
    def __init__(self, comm, rank):
        self.comm, self.world_size, self.rank_in_group, self.rank, self.local_rank = comm, comm.n, rank, rank, rank
        self.rank_in_group_tensor = torch.tensor([rank], dtype=torch.int32)
        self.unique_name = "tp"

    def all_gather(self, x, dim=0):
        return torch.cat(self.comm.exchange(self.rank_in_group, x), dim=dim)


def _experts(group, router_weight):
    moe = mb.Qwen3_5MoeExperts.__new__(mb.Qwen3_5MoeExperts)
    nn.Module.__init__(moe)
    moe.tp_group = group
    moe.router_weight = router_weight
    moe.num_experts_per_token = K
    return moe


def _run(rows_per_rank, fn):
    comm = _Comm(W)
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(W * rows_per_rank, H, generator=g)).to(torch.bfloat16)
    w = (torch.randn(H, E, generator=g) * 0.1).to(torch.bfloat16)  # router weight [H, E]
    out, errors = [None] * W, []

    def rank_fn(r):
        try:
            moe = _experts(_Group(comm, r), w)
            out[r] = fn(moe, x, x[r * rows_per_rank:(r + 1) * rows_per_rank])
        except BaseException as e:  # surface a rank's failure (a thread's exception would be lost)
            errors.append(e)
            comm.barrier.abort()

    threads = [threading.Thread(target=rank_fn, args=(r,)) for r in range(W)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    real = [e for e in errors if not isinstance(e, threading.BrokenBarrierError)]
    if real or errors:
        raise (real or errors)[0]
    return out


@pytest.fixture
def router_sp(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_SP", "1")
    monkeypatch.setattr(mb, "ROUTER_SP_MIN_ROWS", W * 8)


def test_pre_ag_routing_equals_router_sp_on_the_gathered_rows(monkeypatch, router_sp):
    monkeypatch.setenv(FLAG, "1")
    ref = _run(8, lambda moe, gathered, local: moe._prefill_router(gathered))
    got = _run(8, lambda moe, gathered, local: moe._prefill_router_local(local))
    for r in range(W):
        assert got[r] is not None
        assert got[r].shape == ref[r].shape == (W * 8, E)
        assert torch.equal(got[r], ref[r]), r


def test_pre_ag_gate(monkeypatch, router_sp):
    monkeypatch.delenv(FLAG, raising=False)
    assert envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_PRE_AG is False
    assert _run(8, lambda moe, gathered, local: moe._prefill_router_local(local)) == [None] * W  # off by default
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(mb, "ROUTER_SP_MIN_ROWS", W * 8 + 1)
    assert _run(8, lambda moe, gathered, local: moe._prefill_router_local(local)) == [None] * W  # below router-SP's minimum


@pytest.mark.parametrize("dep_value", [0.25, -0.0, float("nan"), float("inf"), -float("inf")])
def test_order_edge_is_exact(dep_value):
    """The order edge x - |nan_to_num(dep[0] * 0)| returns x bit for bit, also for -0 entries of x and any dep."""
    x = torch.tensor([[1.5, -0.0, 0.0, -2.25], [3.0, -1.0, 65504.0, -0.5]], dtype=torch.bfloat16)
    dep = torch.full((3, 2), dep_value, dtype=torch.bfloat16)
    dep0 = torch.nan_to_num(dep.reshape(-1)[:1] * 0).abs()
    y = x - dep0.to(x.dtype)
    assert torch.equal(y.view(torch.int16), x.view(torch.int16))
