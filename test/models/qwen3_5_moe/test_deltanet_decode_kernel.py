# SPDX-License-Identifier: Apache-2.0
"""deltanet_decode_kernel (LNC2) vs the torch math of Qwen3_5MoeGatedDeltaNet._forward_decode between the input
projections and out_proj (same lines, same dtypes, CPU). Synthetic inputs at the per-rank shapes of Qwen3.5 at TP64
(1 key + 1 value head of 128, conv kernel 4), b1 and b128, with random prior states. The norm_external case uses
the TP128 (LNC1) Dv split shape: 64 columns of the value head, and the gated norm outside the kernel.
Remaining differences: hardware activation functions (exp, softplus, sigmoid, SiLU, rsqrt) and fp32 matmul
summation order. Needs trn3 (or trn2): NEURON_LOGICAL_NC_CONFIG=2.

The test runs the kernel with the standalone NKI runner (nrtpy). The trn3 image has nrtpy, and the trn2
image does not. On trn2, the gate is the in-model check: test_4layers_teacher_forced_decode_vs_gpu with
VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_KERNEL=1 (DeltaNet mixer outputs vs the GPU true decode).
"""
import numpy as np
import pytest
import torch

DK, DV, KS = 128, 128, 4
CD = 2 * DK + DV


def _l2norm(x, dim=-1, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _rmsnorm_gated(x, gate, weight, eps=1e-6):
    input_dtype = x.dtype
    hs = x.to(torch.float32)
    variance = hs.pow(2).mean(-1, keepdim=True)
    hs = hs * torch.rsqrt(variance + eps)
    hs = weight * hs.to(input_dtype)
    hs = hs.float() * torch.nn.functional.silu(gate.float())
    return hs.to(input_dtype)


def reference(qkv, z, ab, conv_state, rec_state, conv_w, A_log, dt_bias, norm_w, pre_norm=False):
    """The middle of _forward_decode, copied (num_v_heads_per_rank = num_k_heads_per_rank = 1).

    With pre_norm, return the output before the gated norm.
    """
    N = qkv.shape[0]
    DV = z.shape[1]
    a, b = ab[:, 0:1], ab[:, 1:2]
    mixed_qkv_t = qkv.unsqueeze(-1)
    conv_input = torch.cat([conv_state, mixed_qkv_t], dim=-1)
    new_conv_state = conv_input[:, :, 1:].clone()
    conv_out = (conv_input * conv_w.unsqueeze(0)).sum(dim=-1)
    conv_out = torch.nn.functional.silu(conv_out)
    query = conv_out[:, :DK].reshape(N, 1, DK)
    key = conv_out[:, DK:2 * DK].reshape(N, 1, DK)
    value = conv_out[:, 2 * DK:].reshape(N, 1, DV)
    A = -A_log.float().exp()
    g = A * torch.nn.functional.softplus(a.float() + dt_bias)
    beta = torch.sigmoid(b)
    query = _l2norm(query.float(), dim=-1).to(qkv.dtype)
    key = _l2norm(key.float(), dim=-1).to(qkv.dtype)
    scale = DK ** -0.5
    q_f, k_f, v_f, g_f, b_f = query.float() * scale, key.float(), value.float(), g.float(), beta.float()
    S = rec_state.unsqueeze(1).clone()  # [N, 1, Dk, Dv]
    S = S * g_f.unsqueeze(-1).unsqueeze(-1).exp()
    kv_mem = (S * k_f.unsqueeze(-1)).sum(dim=-2)
    delta = (v_f - kv_mem) * b_f.unsqueeze(-1)
    S = S + k_f.unsqueeze(-1) * delta.unsqueeze(-2)
    out = (S * q_f.unsqueeze(-1)).sum(dim=-2).to(qkv.dtype)
    if pre_norm:
        return out[:, 0], new_conv_state, S[:, 0]
    out = _rmsnorm_gated(out[:, 0], z, norm_w)
    return out, new_conv_state, S[:, 0]


def _inputs(N, seed=0, DV=DV):
    g = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    CD = 2 * DK + DV
    qkv = (torch.randn(N, CD, generator=g)).to(bf)
    z = torch.randn(N, DV, generator=g).to(bf)
    ab = (torch.randn(N, 2, generator=g) * 2).to(bf)
    conv_state = torch.randn(N, CD, KS - 1, generator=g).to(bf)
    rec_state = torch.randn(N, DK, DV, generator=g) * 0.05
    conv_w = (torch.randn(CD, KS, generator=g) * 0.5).to(bf)
    A_log = torch.tensor([0.7], dtype=bf)
    dt_bias = torch.tensor([0.3], dtype=bf)
    norm_w = (1 + 0.1 * torch.randn(DV, generator=g)).to(bf)
    return qkv, z, ab, conv_state, rec_state, conv_w, A_log, dt_bias, norm_w


def _run_kernel(qkv, z, ab, conv_state, rec_state, conv_w, A_log, dt_bias, norm_w, norm_external=False):
    import neuron_dtypes as dt
    import nki.language as nl

    from vllm_neuron.model.qwen3_5_moe.deltanet_decode import deltanet_decode_kernel

    def b(t):
        return dt.static_cast(t.float().numpy(), nl.bfloat16)
    gate_params = torch.stack([-A_log.float().exp()[0], dt_bias.float()[0]]).reshape(1, 2).numpy()
    outs = deltanet_decode_kernel[2](b(qkv), b(z), b(ab), b(conv_state), rec_state.float().numpy(), b(conv_w),
                                     gate_params, b(norm_w.reshape(1, -1)), norm_external=norm_external)
    return [torch.from_numpy(np.asarray(o, dtype=np.float32)) for o in outs]


@pytest.mark.parametrize("N", [128, 2, 1])
def test_deltanet_decode_kernel_matches_reference(N):
    ins = _inputs(N)
    o_ref, cs_ref, rs_ref = reference(*ins)
    o, cs, rs = _run_kernel(*ins)

    def rel(a, r):
        return ((a.double() - r.double()).abs().max() / r.double().abs().max()).item()
    r_o, r_rs = rel(o, o_ref.float()), rel(rs, rs_ref.float())
    cos_o = torch.nn.functional.cosine_similarity(o.double().flatten(), o_ref.double().flatten(), dim=0).item()
    print(f"N={N}: out rel_max {r_o:.3e} cos {cos_o:.7f}; rec_state rel_max {r_rs:.3e}; "
          f"conv_state equal {torch.equal(cs, cs_ref.float())}")
    assert torch.equal(cs, cs_ref.float())
    assert r_rs < 1e-4 and r_o < 2e-2 and cos_o > 0.9999


@pytest.mark.parametrize("N", [128, 2, 1])
def test_deltanet_decode_kernel_norm_external(N):
    """Dv split (TP128): the kernel returns bf16 o before the norm and sum(fp32(o)^2) of its 64 columns."""
    ins = _inputs(N, DV=DV // 2)
    o_ref, cs_ref, rs_ref = reference(*ins, pre_norm=True)
    o, cs, rs, sumsq = _run_kernel(*ins, norm_external=True)

    def rel(a, r):
        return ((a.double() - r.double()).abs().max() / r.double().abs().max()).item()
    r_o, r_rs = rel(o, o_ref.float()), rel(rs, rs_ref.float())
    # The kernel sum of squares must be the one of its own bf16 o (the order that _gated_norm uses).
    r_ss = rel(sumsq, o.pow(2).sum(-1, keepdim=True))
    print(f"N={N}: o rel_max {r_o:.3e}; rec_state rel_max {r_rs:.3e}; sumsq rel_max {r_ss:.3e}")
    assert sumsq.shape == (N, 1)
    assert torch.equal(cs, cs_ref.float())
    assert r_rs < 1e-4 and r_o < 2e-2 and r_ss < 1e-5
