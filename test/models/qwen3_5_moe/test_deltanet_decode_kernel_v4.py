# SPDX-License-Identifier: Apache-2.0
"""deltanet_decode_kernel_v4 (v3 plus the input projections, the gated norm and out_proj) vs the unfused parts, in
the NKI CPU simulator.

Reference: the input projections in torch (bf16 operands, fp32 accumulation, bf16 outputs, as the model's nn.Linear),
then deltanet_decode_kernel_v3 on them (states gathered from and written to the slot caches), then out_proj in fp32
on the bf16 gated-norm output. v4's projections accumulate in a different order (fp32 PSUM), so a few bf16
projection outputs can land 1 ulp apart: the check is a tight relative tolerance on the out_proj partial and the
states, and bit equality where no projection differs.
The split value head (dv_full > Dv, the sum of squares all-reduced in-kernel) needs a collective, so it is covered
on device (test_deltanet_decode_kernel_v4_ar.py), not here.

Run:
    VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1 pytest test/models/qwen3_5_moe/test_deltanet_decode_kernel_v4.py -v
"""
import os

import pytest
import torch

from test_deltanet_decode_kernel import DK, DV, KS

pytestmark = pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1" or os.environ.get("VLLM_NEURON_CPU_MODE") != "1",
    reason="needs the NKI CPU simulator (VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1)",
)

H, SLOTS = 1024, 160


def _rel(a, r):
    return ((a.double() - r.double()).abs().max() / r.double().abs().max().clamp_min(1e-30)).item()


@pytest.mark.parametrize("N,n_pad,Dv", [(128, 2, DV), (5, 1, DV), (128, 2, DV // 2)],
                         ids=["b128_pad_dv128", "b5_pad_dv128", "b128_pad_dv64"])
def test_v4_matches_projections_v3_out_proj(N, n_pad, Dv):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.model.qwen3_5_moe.deltanet_decode import deltanet_decode_kernel_v3, deltanet_decode_kernel_v4

    g = torch.Generator().manual_seed(4)
    bf = torch.bfloat16
    CD = 2 * DK + Dv  # Dv 128: w_in 514 columns (2 PSUM chunks, TP64); Dv 64: 322 (TP128, one chunk)
    hn = torch.randn(N, H, generator=g).to(bf)
    w_in = (torch.randn(H, CD + Dv + 2, generator=g) * H ** -0.5).to(bf)
    w_out = torch.randn(Dv, H, generator=g) * Dv ** -0.5
    conv_w = (torch.randn(CD, KS, generator=g) * 0.5).to(bf)
    gate_params = torch.tensor([[-2.0, 0.3]])
    norm_w = (1 + 0.1 * torch.randn(1, Dv, generator=g)).to(bf)
    conv_cache = (torch.randn(SLOTS, CD, KS - 1, generator=g) * 0.5).to(bf)
    rec_cache = torch.randn(SLOTS, 1, DK, Dv, generator=g) * 0.05
    real = torch.randperm(SLOTS, generator=g)[: N - 2 * n_pad]
    pad = torch.full((n_pad,), SLOTS, dtype=torch.long)
    slots = torch.cat([pad, real, pad]).to(torch.int32).reshape(N, 1)

    # reference: torch projections (nn.Linear numerics), v3, fp32 out_proj
    proj = (hn.float() @ w_in.float()).to(bf)
    qkv, z = proj[:, :CD], proj[:, CD:CD + Dv]
    ab = torch.stack([proj[:, CD + Dv + 1], proj[:, CD + Dv]], dim=1)
    o3, conv3, rec3 = wrap_nki(deltanet_decode_kernel_v3)[1](qkv, z, ab, conv_cache.clone(), rec_cache.clone(), slots,
                                                            conv_w, gate_params, norm_w)
    ref = o3.float() @ w_out

    out4, conv4, rec4 = wrap_nki(deltanet_decode_kernel_v4)[1](hn, w_in, conv_cache.clone(), rec_cache.clone(), slots,
                                                              conv_w, gate_params, norm_w, w_out, dv_full=Dv)
    rel = _rel(out4.float(), ref)
    cos = torch.nn.functional.cosine_similarity(out4.double().flatten(), ref.double().flatten(), dim=0).item()
    print(f"N={N}: out rel {rel:.3e} cos {cos:.8f}; conv rel {_rel(conv4.float(), conv3.float()):.3e}, "
          f"rec rel {_rel(rec4, rec3):.3e}")
    assert cos > 0.99999 and rel < 2e-2
    assert _rel(conv4.float(), conv3.float()) < 1e-2 and _rel(rec4, rec3) < 1e-2
    untouched = torch.ones(SLOTS, dtype=torch.bool)
    untouched[real] = False
    assert torch.equal(conv4[untouched], conv_cache[untouched]) and torch.equal(rec4[untouched], rec_cache[untouched])


@pytest.mark.parametrize("Dv", [DV, DV // 2], ids=["dv128", "dv64"])
def test_v4_state_vk_matches_v4(Dv):
    """state_vk (each cache slot's bytes hold S^T [Dv, Dk], in the declared [Dk, Dv] shape;
    VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK) vs the HF layout on
    the same inputs: the same output and conv cache, and the transposed state. The kernel reduces over k in a
    different memory order (contiguous instead of strided); on trn3 that is bit-identical (bench_dn_reduce.py), the
    simulator's sums may differ in the last fp32 bit, so this checks a tight tolerance."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.model.qwen3_5_moe.deltanet_decode import deltanet_decode_kernel_v4

    g = torch.Generator().manual_seed(5)
    bf = torch.bfloat16
    N, n_pad = 128, 2
    CD = 2 * DK + Dv
    hn = torch.randn(N, H, generator=g).to(bf)
    w_in = (torch.randn(H, CD + Dv + 2, generator=g) * H ** -0.5).to(bf)
    w_out = torch.randn(Dv, H, generator=g) * Dv ** -0.5
    conv_w = (torch.randn(CD, KS, generator=g) * 0.5).to(bf)
    gate_params = torch.tensor([[-2.0, 0.3]])
    norm_w = (1 + 0.1 * torch.randn(1, Dv, generator=g)).to(bf)
    conv_cache = (torch.randn(SLOTS, CD, KS - 1, generator=g) * 0.5).to(bf)
    rec_cache = torch.randn(SLOTS, 1, DK, Dv, generator=g) * 0.05
    real = torch.randperm(SLOTS, generator=g)[: N - 2 * n_pad]
    pad = torch.full((n_pad,), SLOTS, dtype=torch.long)
    slots = torch.cat([pad, real, pad]).to(torch.int32).reshape(N, 1)

    out, conv, rec = wrap_nki(deltanet_decode_kernel_v4)[1](hn, w_in, conv_cache.clone(), rec_cache.clone(), slots,
                                                           conv_w, gate_params, norm_w, w_out, dv_full=Dv)
    rec_vk_in = rec_cache.transpose(-1, -2).contiguous().reshape(rec_cache.shape)  # S^T bytes, declared shape
    out_vk, conv_vk, rec_vk = wrap_nki(deltanet_decode_kernel_v4)[1](hn, w_in, conv_cache.clone(), rec_vk_in, slots,
                                                                    conv_w, gate_params, norm_w, w_out, dv_full=Dv,
                                                                    state_vk=True)
    rec_vk_hf = rec_vk.reshape(SLOTS, 1, Dv, DK).transpose(-1, -2)
    print(f"Dv={Dv}: out equal {torch.equal(out_vk, out)} rel {_rel(out_vk.float(), out.float()):.3e}; "
          f"rec equal {torch.equal(rec_vk_hf, rec)} rel {_rel(rec_vk_hf, rec):.3e}")
    assert torch.equal(conv_vk, conv)
    assert _rel(out_vk.float(), out.float()) < 1e-5 and _rel(rec_vk_hf, rec) < 1e-6
    untouched = torch.ones(SLOTS, dtype=torch.bool)
    untouched[real] = False
    assert torch.equal(rec_vk[untouched], rec_vk_in[untouched])
