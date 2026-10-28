# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_SP (CPU): Qwen3_5MoeExperts._prefill_router routes only the TP rank's own
T/TP rows (shard_select on the group's stamped rank tensor) and all-gathers the affinities. Each rank's rows must equal
the same rows of routing all T rows (the router is per-row math), and the all-gather's result is returned. Without the
flag, or with T below ROUTER_SP_MIN_ROWS or not a multiple of the TP size, all rows are routed on every rank and nothing
is gathered.

Run:
    pytest test/models/qwen3_5_moe/test_prefill_router_sp.py -v
"""
import pytest
import torch
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeExperts

H, E, W = 256, 64, 4
FLAG = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_SP"


class _Group:
    """TP group stand-in: all_gather records its input and returns a marker of the gathered shape; rank_in_group_tensor
    is the stamped int32[1] rank that shard_select reads."""

    world_size = W

    def __init__(self):
        self.gathered = []
        self.rank_in_group_tensor = torch.tensor([0], dtype=torch.int32)

    def all_gather(self, x, dim=0):
        self.gathered.append(x)
        return torch.full((x.shape[0] * W, x.shape[1]), 7.0, dtype=x.dtype)


def _experts():
    ex = Qwen3_5MoeExperts.__new__(Qwen3_5MoeExperts)
    nn.Module.__init__(ex)
    g = torch.Generator().manual_seed(4)
    ex.router_weight = nn.Parameter((torch.randn(H, E, generator=g) * H ** -0.5).to(torch.bfloat16))
    ex.num_experts_per_token = 10
    ex.tp_group = _Group()
    return ex


@pytest.mark.parametrize("T", [4096, 8192])
def test_each_rank_routes_its_rows(monkeypatch, T):
    ex = _experts()
    normed = torch.randn(T, H, generator=torch.Generator().manual_seed(T)).to(torch.bfloat16)
    monkeypatch.delenv(FLAG, raising=False)
    full = ex._prefill_router(normed)
    assert full.shape == (T, E) and not ex.tp_group.gathered
    monkeypatch.setenv(FLAG, "1")
    rows = T // W
    for r in range(W):
        ex.tp_group.rank_in_group_tensor = torch.tensor([r], dtype=torch.int32)
        out = ex._prefill_router(normed)
        shard = ex.tp_group.gathered[-1]
        assert torch.equal(shard, full[r * rows:(r + 1) * rows]), f"rank {r}"
        assert torch.equal(out, torch.full((T, E), 7.0, dtype=out.dtype))


@pytest.mark.parametrize("T", [128, 2176, 4098])
def test_small_or_uneven_batches_route_all_rows(monkeypatch, T):
    ex = _experts()
    monkeypatch.setenv(FLAG, "1")
    out = ex._prefill_router(torch.randn(T, H).to(torch.bfloat16))
    assert out.shape == (T, E) and not ex.tp_group.gathered
