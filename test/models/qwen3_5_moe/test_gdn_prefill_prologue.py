# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE (CPU, NKI simulator): gdn_prefill_prologue_kernel on the in_proj
output p (q | k | v | z | b | a columns) against Qwen3_5MoeGatedDeltaNet._forward_prefill's torch path between in_proj
and the GDN prefill kernel: zero conv state, causal conv (_causal_conv1d_shift and the nn.Conv1d path), padding mask,
gates, the key head repeated to the value heads, then gdn_prefill_inputs. One value head (Dv 64: TP128's split head) and
two value heads of 128 per key head (HV = 2: a prefill row group's linear_attn_rg). The kernel's l2norm runs in fp32 with one bf16 rounding (the torch path rounds each op
to bf16), so q, k, kb are within one bf16 rounding of the torch path and equal to an fp32-l2norm reference up to
fp32 summation order; vb and g match. Also the GDN kernel's output through the prologue vs through the torch path, and
the flag's gate.

Run:
    pytest test/models/qwen3_5_moe/test_gdn_prefill_prologue.py -v
"""
import numpy as np
import pytest
import torch
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import (Qwen3_5MoeGatedDeltaNet, _causal_conv1d_shift,
                                                       _torch_causal_conv1d)

FLAG = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE"
Dk, Dv, K = 128, 64, 4
CD = 2 * Dk + Dv
bf = torch.bfloat16


def _inputs(B, T, pad, seed, HV=1, Dvh=Dv):
    g = torch.Generator().manual_seed(seed)
    cd = 2 * Dk + HV * Dvh
    p = torch.randn(B, T, cd + HV * Dvh + 2 * HV, generator=g).to(bf)
    conv_w = (torch.randn(cd, K, generator=g) * 0.5).to(bf)
    mask = torch.ones(B, T)
    if pad:
        mask[-1, T - pad:] = 0
    A_log = torch.log(torch.rand(HV, generator=g) * 15 + 1).to(bf)
    dt_bias = torch.randn(HV, generator=g).to(bf)
    return p, conv_w, mask, A_log, dt_bias


def _torch_path(p, conv_w, mask, A_log, dt_bias, conv_shift):
    """_forward_prefill from the in_proj output to gdn_prefill_inputs (zero conv state, one key head, HV value heads)."""
    from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import gdn_prefill_inputs

    B, T, _ = p.shape
    HV = A_log.numel()
    cd = conv_w.shape[0]
    Dvh = (cd - 2 * Dk) // HV
    zc = cd + HV * Dvh  # b columns, then a
    mixed_qkv, b, a = p[..., :cd], p[..., zc:zc + HV], p[..., zc + HV:]
    state = torch.zeros(B, cd, K - 1, dtype=bf)
    if conv_shift:
        conv = _causal_conv1d_shift(torch.cat([state.transpose(1, 2), mixed_qkv], dim=1), conv_w, T)
    else:
        conv = _torch_causal_conv1d(torch.cat([state, mixed_qkv.transpose(1, 2)], dim=-1), conv_w, T + K - 1)
        conv = conv[:, :, -T:].transpose(1, 2)
    cm = mask[:, :, None]
    conv = conv * cm.to(conv.dtype)
    q, k = conv[..., :Dk].reshape(B, T, 1, Dk), conv[..., Dk:2 * Dk].reshape(B, T, 1, Dk)
    v = conv[..., 2 * Dk:].reshape(B, T, HV, Dvh)
    gate = -A_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias)
    beta = torch.sigmoid(b)
    gate, beta = gate * cm.to(gate.dtype), beta * cm.to(beta.dtype)
    if HV > 1:  # the model's key-head expansion (repeat_interleave over the head axis)
        q, k = q.repeat_interleave(HV, dim=2), k.repeat_interleave(HV, dim=2)
    return gdn_prefill_inputs(q, k, v, gate, beta, chunk_size=128), conv, beta


def _np(x):
    import ml_dtypes
    return x.float().numpy().astype(ml_dtypes.bfloat16) if x.dtype == bf else x.numpy()


def _prologue(p, conv_w, mask, A_log, dt_bias):
    nki = pytest.importorskip("nki")
    from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import gdn_prefill_prologue_kernel

    HV = A_log.numel()
    gp = torch.stack([-A_log.float().exp(), dt_bias.float()], dim=-1)  # [HV, 2], as the model's gate_params
    Dvh = (conv_w.shape[0] - 2 * Dk) // HV
    outs = nki.simulate(gdn_prefill_prologue_kernel)(_np(p), _np(conv_w), mask.numpy(), gp.numpy(), Dk=Dk, Dv=Dvh,
                                                     HV=HV)
    return [torch.from_numpy(np.asarray(o, dtype=np.float32)) for o in outs]


@pytest.mark.parametrize("B,T,pad,HV,Dvh", [(1, 256, 0, 1, 64), (2, 256, 50, 1, 64), (1, 384, 0, 1, 64),
                                            (2, 512, 300, 1, 64), (2, 256, 50, 2, 128), (1, 384, 0, 2, 128),
                                            # PREFILL_DN_PROLOGUE_ANY_T: T not a multiple of 128 (b128S: 64)
                                            (3, 64, 10, 1, 64), (3, 64, 10, 2, 128), (2, 200, 30, 2, 128),
                                            (1, 96, 0, 1, 64), (4, 32, 12, 2, 128)])  # T 32: the timed b128S bucket
@pytest.mark.parametrize("conv_shift", [True, False])
def test_prologue_matches_the_torch_path(B, T, pad, HV, Dvh, conv_shift):
    args = _inputs(B, T, pad, seed=B * T + pad + HV, HV=HV, Dvh=Dvh)
    (tensors, _), _, _ = _torch_path(*args, conv_shift=conv_shift)
    got = _prologue(*args)
    for name, x, ref in zip(("q", "k", "kb", "vb", "g"), got, tensors[:5]):
        x = x.reshape(ref.shape)
        if name == "g":
            torch.testing.assert_close(x, ref, rtol=1e-5, atol=1e-6)
        else:  # one bf16 rounding (l2norm fp32 vs per-op bf16; the conv paths' rounding)
            torch.testing.assert_close(x, ref, rtol=1.6e-2, atol=1e-2)
            assert ((x - ref).norm() / ref.norm()).item() < 1e-2, name


@pytest.mark.parametrize("B,T,pad", [(2, 256, 50), (1, 384, 0), (3, 64, 10), (2, 200, 0)])
def test_prologue_is_the_fp32_l2norm_of_the_shifted_conv(B, T, pad):
    """The kernel's stated semantics exactly (up to fp32 summation order in the sum of squares)."""
    args = _inputs(B, T, pad, seed=B * T + pad + 1)
    (tensors, _), conv, beta = _torch_path(*args, conv_shift=True)
    got = _prologue(*args)

    def l2(x):
        f = x.float()
        return (f * torch.rsqrt((f * f).sum(-1, keepdim=True) + 1e-6)).to(bf)

    qn, kn = l2(conv[..., :Dk]), l2(conv[..., Dk:2 * Dk])
    want = (qn.float() * Dk ** -0.5, kn.float(), kn.float() * beta.float(), conv[..., 2 * Dk:].float() * beta.float())
    Tp = -(-T // 128) * 128
    for name, x in zip(("q", "k", "kb", "vb", "g"), got):  # rows past T (whole-chunk padding): exact zeros
        x = x.reshape(B, Tp, -1)
        assert x.shape[1] == Tp and (x[:, T:] == 0).all(), name
    got = [x.reshape(B, Tp, -1)[:, :T] for x in got]
    for name, x, w in zip(("q", "k", "kb", "vb"), got[:4], want):
        d = (x.reshape(w.shape) - w).abs()
        assert (d > 0).float().mean().item() < 1e-3, name   # rare 1-ulp flips from the sum order
        torch.testing.assert_close(x.reshape(w.shape), w, rtol=8e-3, atol=1e-3)


@pytest.mark.parametrize("B,T,pad,HV,Dvh", [(2, 256, 50, 1, 64), (1, 384, 0, 1, 64), (2, 256, 50, 2, 128),
                                            (3, 64, 10, 2, 128), (2, 200, 30, 1, 64)])
def test_gdn_output_through_the_prologue(B, T, pad, HV, Dvh):
    nki = pytest.importorskip("nki")
    from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import gdn_prefill_consts, gdn_prefill_kernel

    args = _inputs(B, T, pad, seed=B * T + pad + 2, HV=HV, Dvh=Dvh)
    (tensors, c), _, _ = _torch_path(*args, conv_shift=True)
    got = _prologue(*args)
    ref_out, ref_state = nki.simulate(gdn_prefill_kernel)(*(t.numpy() for t in tensors), **c)
    pro = [x.reshape(t.shape).numpy() for x, t in zip(got, tensors[:5])]
    out, state = nki.simulate(gdn_prefill_kernel)(*pro, *(t.numpy() for t in gdn_prefill_consts(128, Dk, "cpu")), **c)
    for x, r in ((out, ref_out), (state, ref_state)):
        x, r = np.asarray(x, dtype=np.float32), np.asarray(r, dtype=np.float32)
        assert np.linalg.norm(x - r) / np.linalg.norm(r) < 1e-2



@pytest.mark.parametrize("state_vk", [False, True])
def test_from_proj_two_value_heads_matches_the_torch_conv_path(monkeypatch, state_vk):
    """chunk_gated_delta_rule_nki_from_proj with HV = 2 (out [B, T, 2, Dv], state [B, 2, ...]) against
    chunk_gated_delta_rule_nki on the torch path's conv, gates and key-head expansion (the row-group DeltaNet's path
    without the prologue), both kernels in the NKI simulator through a stand-in for wrap_nki."""
    nki = pytest.importorskip("nki")
    pytest.importorskip("libtorch_neuronx_lite")
    import libtorch_neuronx_lite.nki.nki_hop as hop
    from vllm_neuron.model.qwen3_5_moe import gdn_prefill_kernel as gk

    def fake_wrap(kernel):
        def run(*args, **kw):
            outs = nki.simulate(kernel)(*(_np(a) if isinstance(a, torch.Tensor) else a for a in args), **kw)
            return [torch.from_numpy(np.asarray(o, dtype=np.float32)) for o in outs]
        return None, run

    monkeypatch.setattr(hop, "wrap_nki", fake_wrap)
    B, T, pad, HV, Dvh = 2, 256, 50, 2, 128
    p, conv_w, mask, A_log, dt_bias = _inputs(B, T, pad, seed=11, HV=HV, Dvh=Dvh)
    gp = torch.stack([-A_log.float().exp(), dt_bias.float()], dim=-1)
    out, state = gk.chunk_gated_delta_rule_nki_from_proj(p, conv_w, mask, gp, Dk, Dvh, state_vk=state_vk, HV=HV)
    assert out.shape == (B, T, HV, Dvh) and state.shape == ((B, HV, Dvh, Dk) if state_vk else (B, HV, Dk, Dvh))
    _, conv, _ = _torch_path(p, conv_w, mask, A_log, dt_bias, conv_shift=True)
    cd = conv_w.shape[0]
    zc = cd + HV * Dvh
    q = conv[..., :Dk].reshape(B, T, 1, Dk).repeat_interleave(HV, dim=2)
    k = conv[..., Dk:2 * Dk].reshape(B, T, 1, Dk).repeat_interleave(HV, dim=2)
    v = conv[..., 2 * Dk:].reshape(B, T, HV, Dvh)
    cm = mask[:, :, None]
    g = (-A_log.float().exp() * torch.nn.functional.softplus(p[..., zc + HV:].float() + dt_bias)) * cm
    beta = torch.sigmoid(p[..., zc:zc + HV]) * cm.to(bf)
    ref_out, ref_state = gk.chunk_gated_delta_rule_nki(q, k, v, g, beta, chunk_size=128, state_vk=state_vk)
    for x, r in ((out.float(), ref_out.float()), (state, ref_state)):
        assert (x - r).norm() / r.norm() < 1e-2

def _dn(k_heads=1, v_heads=1):
    dn = Qwen3_5MoeGatedDeltaNet.__new__(Qwen3_5MoeGatedDeltaNet)
    nn.Module.__init__(dn)
    dn.num_k_heads_per_rank, dn.num_v_heads_per_rank = k_heads, v_heads
    dn.hidden_size, dn.num_k_heads, dn.num_v_heads = 4096, 16, 64  # Qwen3.5-397B-A17B (the flag's default scope)
    return dn


@pytest.mark.parametrize("flag,gdn,T,heads,mask_T,expect", [
    ("1", "1", 2048, (1, 1), 2048, True), ("1", "1", 2176, (1, 1), None, True),
    ("1", "1", 128, (1, 1), 128, False),      # the GDN kernel runs for T > 128 only
    ("1", "1", 200, (1, 1), 200, False),      # not a multiple of 128
    ("1", "1", 2048, (2, 1), 2048, False),    # two key heads per rank
    ("1", "1", 2048, (1, 2), 2048, True),     # two value heads per rank (a row group's linear_attn_rg)
    ("1", "1", 2048, (1, 4), 2048, False),    # four value heads per rank
    ("1", "1", 2048, (1, 1), 1, False),       # mask of another length
    ("1", None, 2048, (1, 1), 2048, False),   # no GDN prefill kernel
    (None, "1", 2048, (1, 1), 2048, False),   # unset, not the bf16 checkpoint (default scope: test_qwen35_env_defaults)
])
@pytest.mark.parametrize("any_t,min_t", [(None, None), ("0", "32")])  # ANY_T off: the same gate whatever GDN_PREFILL_MIN_T is
def test_prologue_gate(monkeypatch, flag, gdn, T, heads, mask_T, expect, any_t, min_t):
    import vllm_neuron.model.qwen3_5_moe.model_bf16 as mb

    monkeypatch.setattr(mb, "_BF16_CHECKPOINT", False)
    for name, val in ((FLAG, flag), ("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL", gdn),
                      (FLAG + "_ANY_T", any_t), ("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_MIN_T", min_t)):
        if val is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, val)
    mask = None if mask_T is None else torch.ones(2, mask_T)
    assert _dn(*heads)._prefill_dn_prologue(T, mask) is expect


@pytest.mark.parametrize("T,min_t,heads,mask_T,expect", [
    (64, "32", (1, 2), 64, True),      # b128S: 64-token sequences, GDN kernel from T 32
    (32, "32", (1, 1), 32, True),
    (200, "32", (1, 1), 200, True),
    (128, "32", (1, 1), 128, True),    # the GDN kernel runs at T 128 under MIN_T 32, so the prologue does too
    (64, None, (1, 1), 64, False),     # default MIN_T 129: no GDN kernel at T 64
    (16, "32", (1, 1), 16, False),     # below MIN_T
    (2048, "32", (1, 1), 2048, True),  # multiples of 128 as before
    (64, "32", (2, 1), 64, False),     # two key heads per rank
    (64, "32", (1, 1), 1, False),      # mask of another length
])
def test_prologue_gate_any_t(monkeypatch, T, min_t, heads, mask_T, expect):
    """PREFILL_DN_PROLOGUE_ANY_T: the prologue also runs for T not a multiple of 128 where the GDN prefill kernel runs."""
    for name, val in ((FLAG, "1"), ("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL", "1"), (FLAG + "_ANY_T", "1"),
                      ("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_MIN_T", min_t)):
        if val is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, val)
    mask = None if mask_T is None else torch.ones(2, mask_T)
    assert _dn(*heads)._prefill_dn_prologue(T, mask) is expect


@pytest.mark.parametrize("state_vk", [False, True])
def test_from_proj_t64_matches_the_torch_conv_path(monkeypatch, state_vk):
    """chunk_gated_delta_rule_nki_from_proj at T = 64 (b128S, HV = 2): out [B, 64, 2, Dv] and the final state as
    chunk_gated_delta_rule_nki on the torch path's conv and gates (which pads to one 128 chunk), both kernels in the NKI
    simulator through a stand-in for wrap_nki."""
    nki = pytest.importorskip("nki")
    pytest.importorskip("libtorch_neuronx_lite")
    import libtorch_neuronx_lite.nki.nki_hop as hop
    from vllm_neuron.model.qwen3_5_moe import gdn_prefill_kernel as gk

    def fake_wrap(kernel):
        def run(*args, **kw):
            outs = nki.simulate(kernel)(*(_np(a) if isinstance(a, torch.Tensor) else a for a in args), **kw)
            return [torch.from_numpy(np.asarray(o, dtype=np.float32)) for o in outs]
        return None, run

    monkeypatch.setattr(hop, "wrap_nki", fake_wrap)
    B, T, pad, HV, Dvh = 3, 64, 10, 2, 128
    p, conv_w, mask, A_log, dt_bias = _inputs(B, T, pad, seed=13, HV=HV, Dvh=Dvh)
    gp = torch.stack([-A_log.float().exp(), dt_bias.float()], dim=-1)
    out, state = gk.chunk_gated_delta_rule_nki_from_proj(p, conv_w, mask, gp, Dk, Dvh, state_vk=state_vk, HV=HV)
    assert out.shape == (B, T, HV, Dvh) and state.shape == ((B, HV, Dvh, Dk) if state_vk else (B, HV, Dk, Dvh))
    _, conv, _ = _torch_path(p, conv_w, mask, A_log, dt_bias, conv_shift=True)
    cd = conv_w.shape[0]
    zc = cd + HV * Dvh
    q = conv[..., :Dk].reshape(B, T, 1, Dk).repeat_interleave(HV, dim=2)
    k = conv[..., Dk:2 * Dk].reshape(B, T, 1, Dk).repeat_interleave(HV, dim=2)
    v = conv[..., 2 * Dk:].reshape(B, T, HV, Dvh)
    cm = mask[:, :, None]
    g = (-A_log.float().exp() * torch.nn.functional.softplus(p[..., zc + HV:].float() + dt_bias)) * cm
    beta = torch.sigmoid(p[..., zc:zc + HV]) * cm.to(bf)
    ref_out, ref_state = gk.chunk_gated_delta_rule_nki(q, k, v, g, beta, chunk_size=128, state_vk=state_vk)
    assert ref_out.shape == out.shape
    for x, r in ((out.float(), ref_out.float()), (state, ref_state)):
        assert (x - r).norm() / r.norm() < 1e-2

