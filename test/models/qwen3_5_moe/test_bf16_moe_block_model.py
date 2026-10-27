# SPDX-License-Identifier: Apache-2.0
"""Qwen3_5MoeExperts.forward_decode with VLLM_NEURON_BACKEND_QWEN35_BF16_MOE_BLOCK=1 at LNC-1, in the NKI CPU
simulator: the model's norm and router, this rank's affinity columns (row_block_kernel), the model's weight
parameters in the kernel, and the fused all-reduce. The reference is the model's own norm, router and
_shared_expert_forward plus the HF routed-expert math on this rank's columns.

Run:
    VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1 pytest test/models/qwen3_5_moe/test_bf16_moe_block_model.py -v
"""
import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1" or os.environ.get("VLLM_NEURON_CPU_MODE") != "1",
    reason="needs the NKI CPU simulator (VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1)",
)

bf16 = torch.bfloat16
T, H, I, E, E_L, IS, TOP_K = 32, 1024, 512, 8, 2, 8, 2


class _Group:
    world_size = E // E_L

    def all_reduce(self, x):
        return x


def _experts():
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeExperts, Qwen3_5MoeRMSNorm

    torch.manual_seed(42)
    ex = Qwen3_5MoeExperts.__new__(Qwen3_5MoeExperts)
    nn.Module.__init__(ex)
    ex.tp_group = ex.moe_group = _Group()
    ex.ep_enabled, ex.ep_degree, ex.tp_degree = True, E // E_L, 1
    ex.total_num_experts, ex.num_local_experts, ex.num_experts_per_token = E, E_L, TOP_K
    ex.hidden_size, ex.rms_norm_eps, ex.norm_topk_prob = H, 1e-6, True
    ex.intermediate_size_per_rank, ex.shared_intermediate_size_per_rank = I, IS
    ex.post_attention_layernorm = Qwen3_5MoeRMSNorm(H, 1e-6, bf16)
    with torch.no_grad():
        ex.post_attention_layernorm.weight.copy_(torch.randn(H) * 0.1)
    ex.router_weight = nn.Parameter(torch.randn(H, E).to(bf16) * 0.05)
    ex.gate_up_proj_weight = nn.Parameter((torch.randn(E_L, H, 2 * I) * H ** -0.5).to(bf16))
    ex.down_proj_weight = nn.Parameter((torch.randn(E_L, I, H) * I ** -0.5).to(bf16))
    ex.shared_gate_up_proj_weight = nn.Parameter((torch.randn(H, 2 * IS) * H ** -0.5).to(bf16))
    ex.shared_down_proj_weight = nn.Parameter((torch.randn(IS, H) * IS ** -0.5).to(bf16))
    ex.shared_expert_gate = nn.Linear(H, 1, bias=False, dtype=bf16)
    return ex


def _reference(ex, h, ep):
    from vllm_neuron import functional as NF
    from vllm_neuron.functional.moe.router import RouterComputationOrder

    normed = ex.post_attention_layernorm(h)
    aff = NF.router(hidden_states=normed, router_weights=ex.router_weight, top_k=TOP_K, activation="softmax",
                    computation_dtype=bf16,
                    router_computation_order=RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER)
    aff = aff[:, ep * E_L:(ep + 1) * E_L].float()
    routed = torch.zeros(T, H)
    for e in range(E_L):
        gu = (normed.float() @ ex.gate_up_proj_weight[e].float()).to(bf16)
        hh = (F.silu(gu[:, :I].float()).to(bf16).float() * gu[:, I:].float()).to(bf16)
        down = (hh.float() @ ex.down_proj_weight[e].float()).to(bf16)
        routed += (down.float() * aff[:, e:e + 1]).to(bf16).float()
    return (routed + ex._shared_expert_forward(normed, reduce=False)).to(bf16), aff


@pytest.mark.parametrize("rank,n_tok,batched", [(0, T, False), (3, T, False), (3, 1, True), (0, 6, False)],
                         ids=["r0_t32", "r3_t32", "r3_t1_3d", "r0_t6"])
def test_bf16_moe_block_decode_matches_model_math(monkeypatch, rank, n_tok, batched):
    """T = 1 (one decode sequence) and T = 6 pad to a multiple of 4 rows; a [1, T, H] input keeps its shape."""
    import vllm_neuron.model.qwen3_5_moe.model_bf16 as mb

    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_BF16_MOE_BLOCK", "1")
    monkeypatch.setattr(mb, "get_logical_nc_config", lambda: 1)
    ex = _experts()
    torch.manual_seed(7)
    h = torch.randn(T, H).to(bf16)
    ref, aff = _reference(ex, h, rank)
    h, ref, aff = h[:n_tok], ref[:n_tok], aff[:n_tok]  # row-local math: the first rows of the T-row reference
    if batched:
        h = h.unsqueeze(0)
    assert ex._use_bf16_moe_block(h)
    out = ex.forward_decode(h, torch.tensor([rank], dtype=torch.int32))
    assert out.shape == h.shape and out.dtype == bf16
    out = out.reshape(n_tok, H)
    assert (aff > 0).any() or n_tok < 4, "the test needs tokens routed to this rank's experts"
    rel = ((out.double() - ref.double()).abs().max() / ref.double().abs().max()).item()
    assert rel < 2e-2
    assert ((out.float() - ref.float()).abs().mean() / ref.float().abs().mean()).item() < 2e-3


@pytest.mark.parametrize("env,lnc,n_tok,expected", [(None, 1, T, True), ("0", 1, T, False), (None, 2, T, False),
                                                    (None, 1, 129, False)],
                         ids=["default_lnc1", "switch_0", "lnc2", "t129"])
def test_bf16_moe_block_gate(monkeypatch, env, lnc, n_tok, expected):
    """On by default at LNC-1 decode with T <= 128; off with the switch at 0, at LNC-2 and for T > 128."""
    import vllm_neuron.model.qwen3_5_moe.model_bf16 as mb

    if env is None:
        monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_BF16_MOE_BLOCK", raising=False)
    else:
        monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_BF16_MOE_BLOCK", env)
    monkeypatch.setattr(mb, "get_logical_nc_config", lambda: lnc)
    assert _experts()._use_bf16_moe_block(torch.zeros(n_tok, H, dtype=bf16)) is expected
