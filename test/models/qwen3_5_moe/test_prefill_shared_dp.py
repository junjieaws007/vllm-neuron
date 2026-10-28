# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_SHARED_DP (CPU): the data-parallel shared expert of a sequence-parallel prefill.
The full-weight loaders (num_shards 1) return the checkpoint's gate | up and down unsharded; _shared_expert_dp on a
rank's rows is HF's bf16 Qwen3_5MoeMLP times sigmoid(shared_expert_gate(x)), and equals the sum over TP ranks of the
TP-sharded path's gated partials (up to bf16 rounding). The in-model check is the token gate + CPU score.

Run:
    pytest test/models/qwen3_5_moe/test_prefill_shared_dp.py -v
"""
import pytest
import torch
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeExperts
from vllm_neuron.model.qwen3_5_moe.weight_loaders_bf16 import (shared_expert_down_weight_loader,
                                                               shared_expert_gate_up_weight_loader)

H, I, TP = 256, 64, 8
bf = torch.bfloat16


def _ckpt(seed=0):
    g = torch.Generator().manual_seed(seed)
    gate = (torch.randn(I, H, generator=g) * H ** -0.5).to(bf)
    up = (torch.randn(I, H, generator=g) * H ** -0.5).to(bf)
    down = (torch.randn(H, I, generator=g) * I ** -0.5).to(bf)
    sg = (torch.randn(1, H, generator=g) * H ** -0.5).to(bf)
    return gate, up, down, sg


def _experts(gate, up, down, sg, rank=None):
    """rank None: the full (DP) copy; else that TP rank's shard, as the loaders build them."""
    ex = Qwen3_5MoeExperts.__new__(Qwen3_5MoeExperts)
    nn.Module.__init__(ex)
    ex.shared_expert_gate = nn.Linear(H, 1, bias=False, dtype=bf)
    ex.shared_expert_gate.weight.data.copy_(sg)
    if rank is None:
        ex.shared_gate_up_full_weight = nn.Parameter(
            shared_expert_gate_up_weight_loader(shard_size=2 * I, num_shards=1).transform([gate, up], 5))
        ex.shared_down_full_weight = nn.Parameter(
            shared_expert_down_weight_loader(shard_size=I, num_shards=1).transform([down], 5))
    else:
        ex.shared_intermediate_size_per_rank = I // TP
        ex.shared_gate_up_proj_weight = nn.Parameter(
            shared_expert_gate_up_weight_loader(shard_size=2 * I // TP, num_shards=TP).transform([gate, up], rank))
        ex.shared_down_proj_weight = nn.Parameter(
            shared_expert_down_weight_loader(shard_size=I // TP, num_shards=TP).transform([down], rank))
    return ex


def test_full_weight_loaders_return_the_unsharded_weights():
    gate, up, down, sg = _ckpt()
    ex = _experts(gate, up, down, sg)
    assert torch.equal(ex.shared_gate_up_full_weight, torch.cat([gate, up], dim=0).T)
    assert torch.equal(ex.shared_down_full_weight, down.T)


def _hf(x, gate, up, down, sg):
    """HF Qwen3_5MoeSparseMoeBlock's shared expert in bf16: separate Linears, as in the reference."""
    gp, upp, dp, sgl = (nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=bf) for w in (gate, up, down, sg))
    for lin, w in ((gp, gate), (upp, up), (dp, down), (sgl, sg)):
        lin.weight.data.copy_(w)
    out = dp(torch.nn.functional.silu(gp(x)) * upp(x))
    return torch.sigmoid(sgl(x)) * out


@pytest.mark.parametrize("rows", [17, 64])
def test_dp_shared_expert_is_hf_bf16(rows):
    gate, up, down, sg = _ckpt(rows)
    x = torch.randn(rows, H, generator=torch.Generator().manual_seed(1)).to(bf)
    with torch.no_grad():
        got = _experts(gate, up, down, sg)._shared_expert_dp(x)
        ref = _hf(x, gate, up, down, sg)
    assert got.dtype == bf and got.shape == (rows, H)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-3)


def test_dp_shared_expert_equals_the_sum_of_the_tp_partials():
    """The full weights are the TP shards side by side: in fp32 the full-weight math equals the sum of the TP path's
    gated fp32 partials; the bf16 DP result is within bf16 rounding of it."""
    gate, up, down, sg = _ckpt(3)
    x = torch.randn(64, H, generator=torch.Generator().manual_seed(2)).to(bf)
    with torch.no_grad():
        full = _experts(gate, up, down, sg)
        gu = x.float() @ full.shared_gate_up_full_weight.float()
        ref = (torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]) @ full.shared_down_full_weight.float()
        ref = torch.sigmoid(full.shared_expert_gate(x)).float() * ref
        tp = sum(_experts(gate, up, down, sg, rank=r)._shared_expert_forward(x, reduce=False) for r in range(TP))
        dp = full._shared_expert_dp(x).float()
    torch.testing.assert_close(tp, ref, rtol=1e-5, atol=1e-6)
    assert ((dp - ref).norm() / ref.norm()).item() < 1e-2
