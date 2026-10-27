# SPDX-License-Identifier: Apache-2.0
"""bf16_moe_block_prequant_kernel (LNC-1 bf16 MoE block: routed experts + gated shared expert) vs the HF expert math
in torch, in the NKI CPU simulator. Small shapes with the real T, Is and the kernel's tiling.

Run:
    VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1 pytest test/models/qwen3_5_moe/test_bf16_moe_block_kernel.py -v
"""
import os

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1" or os.environ.get("VLLM_NEURON_CPU_MODE") != "1",
    reason="needs the NKI CPU simulator (VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1)",
)

bf16 = torch.bfloat16


def _inputs(T, H, I, E_L, Is, top_frac=0.5):
    torch.manual_seed(42)
    x = torch.randn(T, H).to(bf16)
    wgu = (torch.randn(E_L, H, 2 * I) * H ** -0.5).to(bf16)
    wd = (torch.randn(E_L, I, H) * I ** -0.5).to(bf16)
    # bf16 affinities, 0 where a token did not select the expert
    aff = torch.rand(T, E_L) * (torch.rand(T, E_L) < top_frac)
    aff = aff.to(bf16).float()
    sh_gu = (torch.randn(H, 2 * Is) * H ** -0.5).to(bf16)
    sh_d = (torch.randn(Is, H) * Is ** -0.5).to(bf16)
    sh_g = (torch.randn(H, 1) * H ** -0.5).to(bf16)
    return x, aff, wgu, wd, sh_gu, sh_d, sh_g


def reference(x, aff, wgu, wd, sh_gu, sh_d, sh_g):
    """HF Qwen3.5 MoE expert math (bf16 Linear outputs) + the model's _shared_expert_forward(reduce=False)."""
    I = wd.shape[1]
    routed = torch.zeros(x.shape, dtype=torch.float32)
    for e in range(wgu.shape[0]):
        gu = (x.float() @ wgu[e].float()).to(bf16)
        h = (F.silu(gu[:, :I].float()).to(bf16).float() * gu[:, I:].float()).to(bf16)
        down = (h.float() @ wd[e].float()).to(bf16)
        routed += (down.float() * aff[:, e:e + 1]).to(bf16).float()
    Is = sh_d.shape[0]
    gu = x.float() @ sh_gu.float()
    o = (F.silu(gu[:, :Is]) * gu[:, Is:]) @ sh_d.float()
    gate = torch.sigmoid((x.float() @ sh_g.float()).to(bf16)).float()
    return routed + gate * o


def _rel(a, r):
    return ((a.double() - r.double()).abs().max() / r.double().abs().max()).item()


@pytest.mark.parametrize("T,H,I,E_L,Is", [(128, 1024, 512, 2, 8), (128, 1024, 512, 3, 8), (32, 1536, 1024, 2, 16)],
                         ids=["t128_e2", "t128_e3", "t32_i1024"])
def test_bf16_moe_block_matches_hf_math(T, H, I, E_L, Is):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.model.qwen3_5_moe.bf16_moe_block import bf16_moe_block_prequant_kernel

    ins = _inputs(T, H, I, E_L, Is)
    ref = reference(*ins)
    out = wrap_nki(bf16_moe_block_prequant_kernel)[1](*ins).float()
    assert out.shape == (T, H)
    # fp32 PSUM sums in a different order than torch, so a bf16 rounding can flip: 1 bf16 ulp scale
    assert _rel(out, ref) < 1e-2
    assert (out - ref).abs().mean() / ref.abs().mean() < 1e-3


@pytest.mark.parametrize("T,H,I,E,E_L,Is,ep", [(128, 1024, 512, 8, 2, 8, 3), (32, 1024, 512, 16, 4, 8, 1)],
                         ids=["t128_e2_ep3", "t32_e4_ep1"])
def test_bf16_moe_block_full_form_matches_model_norm_and_router(T, H, I, E, E_L, Is, ep):
    """bf16_moe_block_kernel (norm + router in-kernel) vs Qwen3_5MoeRMSNorm + NF.router of the model and the HF expert
    math on this rank's experts [ep * E_L, (ep + 1) * E_L)."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron import functional as NF
    from vllm_neuron.functional.moe.router import RouterComputationOrder
    from vllm_neuron.model.qwen3_5_moe.bf16_moe_block import bf16_moe_block_kernel
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeRMSNorm
    from vllm_neuron.model.qwen3_5_moe.moe_block_common import split_gamma_bf16x3

    _, _, wgu, wd, sh_gu, sh_d, sh_g = _inputs(T, H, I, E_L, Is)
    torch.manual_seed(3)
    h = (torch.randn(T, H) * 2).to(bf16)
    norm = Qwen3_5MoeRMSNorm(H, 1e-6, bf16)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(H) * 0.1)
    router_w = (torch.randn(H, E) * 0.05).to(bf16)
    normed = norm(h)
    aff_full = NF.router(hidden_states=normed, router_weights=router_w, top_k=2, activation="softmax",
                         computation_dtype=bf16,
                         router_computation_order=RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER)
    aff = aff_full[:, ep * E_L:(ep + 1) * E_L].float()
    assert (aff > 0).any()
    ref = reference(normed, aff, wgu, wd, sh_gu, sh_d, sh_g)
    gamma3 = split_gamma_bf16x3(1.0 + norm.weight.float())
    local_ids = (torch.arange(E_L) + ep * E_L).float().reshape(1, E_L)
    out, aff_k = wrap_nki(bf16_moe_block_kernel)[1](h, gamma3, router_w, local_ids, wgu, wd, sh_gu, sh_d, sh_g,
                                                    top_k=2)
    assert torch.allclose(aff_k.float(), aff, atol=1e-2, rtol=0), "router affinities"
    assert _rel(out.float(), ref) < 2e-2
    assert (out.float() - ref).abs().mean() / ref.abs().mean() < 2e-3
