# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_BF16_MM (CPU): a prefill-size input (more than 128 tokens) runs the DeltaNet
out_proj and the shared expert as HF's bf16 modules (nn.Linear in bf16, down_proj(act_fn(gate_proj(x)) * up_proj(x))),
and a decode-size input keeps the fp32 matmuls, flag or not.

Run:
    pytest test/models/qwen3_5_moe/test_prefill_bf16_mm.py -v
"""
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeExperts, Qwen3_5MoeGatedDeltaNet

H, DV, I = 256, 64, 96
FLAG = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_BF16_MM"


def _deltanet(g):
    la = Qwen3_5MoeGatedDeltaNet.__new__(Qwen3_5MoeGatedDeltaNet)
    nn.Module.__init__(la)
    w = (torch.randn(H, DV, generator=g) * DV ** -0.5).to(torch.bfloat16)  # out_proj.weight [H, Dv], bf16 checkpoint
    la.w_out = nn.Parameter(w.float().t().contiguous())  # as the model holds it: fp32 [Dv, H]
    return la, w


def _experts(g):
    ex = Qwen3_5MoeExperts.__new__(Qwen3_5MoeExperts)
    nn.Module.__init__(ex)
    bf = torch.bfloat16
    gate_w, up_w = ((torch.randn(I, H, generator=g) * H ** -0.5).to(bf) for _ in range(2))  # gate/up_proj.weight
    down_w = (torch.randn(H, I, generator=g) * I ** -0.5).to(bf)  # down_proj.weight
    ex.shared_intermediate_size_per_rank = I
    ex.shared_gate_up_proj_weight = nn.Parameter(torch.cat([gate_w.t(), up_w.t()], dim=1).contiguous())
    ex.shared_down_proj_weight = nn.Parameter(down_w.t().contiguous())
    ex.shared_expert_gate = nn.Linear(H, 1, bias=False, dtype=bf)
    ex.tp_group = types.SimpleNamespace(world_size=1)
    return ex, (gate_w, up_w, down_w)


@pytest.mark.parametrize("rows", [129, 2176])
def test_prefill_runs_the_hf_bf16_modules(monkeypatch, rows):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_AR_BF16", raising=False)
    g = torch.Generator().manual_seed(1)
    la, w = _deltanet(g)
    o = torch.randn(1, rows, DV, generator=g).to(torch.bfloat16)
    out = la._out_proj(o)
    assert out.dtype == torch.float32 and torch.equal(out, F.linear(o, w).float())

    ex, (gate_w, up_w, down_w) = _experts(g)
    x = torch.randn(rows, H, generator=g).to(torch.bfloat16)
    with torch.no_grad():
        partial = ex._shared_expert_forward(x, reduce=False)
        y = ex._shared_expert_forward(x)
        hf = F.linear(F.silu(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)
        gate = torch.sigmoid(ex.shared_expert_gate(x))
    assert torch.equal(partial, gate.float() * hf.float())
    assert torch.equal(y, gate * hf)


@pytest.mark.parametrize("value", [None, "1"])
@pytest.mark.parametrize("rows", [1, 128])
def test_decode_keeps_fp32(monkeypatch, value, rows):
    if value is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, value)
    g = torch.Generator().manual_seed(2)
    la, _ = _deltanet(g)
    o = torch.randn(rows, 1, DV, generator=g).to(torch.bfloat16)
    assert torch.equal(la._out_proj(o), torch.matmul(o.float(), la.w_out))

    ex, _ = _experts(g)
    x = torch.randn(rows, H, generator=g).to(torch.bfloat16)
    with torch.no_grad():
        partial = ex._shared_expert_forward(x, reduce=False)
        gu = x.float() @ ex.shared_gate_up_proj_weight.float()
        ref = (F.silu(gu[:, :I]) * gu[:, I:]) @ ex.shared_down_proj_weight.float()
        ref = torch.sigmoid(ex.shared_expert_gate(x)).float() * ref
    assert torch.equal(partial, ref)
