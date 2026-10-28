# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE (CPU, NKI simulator): gdn_prefill_prologue_kernel on the in_proj
output p (q | k | v | z | b | a columns) against Qwen3_5MoeGatedDeltaNet._forward_prefill's torch path between in_proj
and the GDN prefill kernel: zero conv state, causal conv (_causal_conv1d_shift and the nn.Conv1d path), padding mask,
gates, then gdn_prefill_inputs. The kernel's l2norm runs in fp32 with one bf16 rounding (the torch path rounds each op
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


def _inputs(B, T, pad, seed):
    g = torch.Generator().manual_seed(seed)
    p = torch.randn(B, T, CD + Dv + 2, generator=g).to(bf)
    conv_w = (torch.randn(CD, K, generator=g) * 0.5).to(bf)
    mask = torch.ones(B, T)
    if pad:
        mask[-1, T - pad:] = 0
    A_log = torch.log(torch.rand(1, generator=g) * 15 + 1).to(bf)
    dt_bias = torch.randn(1, generator=g).to(bf)
    return p, conv_w, mask, A_log, dt_bias


def _torch_path(p, conv_w, mask, A_log, dt_bias, conv_shift):
    """_forward_prefill from the in_proj output to gdn_prefill_inputs (zero conv state, one head of each kind)."""
    from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import gdn_prefill_inputs

    B, T, _ = p.shape
    mixed_qkv, b, a = p[..., :CD], p[..., CD + Dv:CD + Dv + 1], p[..., CD + Dv + 1:]
    state = torch.zeros(B, CD, K - 1, dtype=bf)
    if conv_shift:
        conv = _causal_conv1d_shift(torch.cat([state.transpose(1, 2), mixed_qkv], dim=1), conv_w, T)
    else:
        conv = _torch_causal_conv1d(torch.cat([state, mixed_qkv.transpose(1, 2)], dim=-1), conv_w, T + K - 1)
        conv = conv[:, :, -T:].transpose(1, 2)
    cm = mask[:, :, None]
    conv = conv * cm.to(conv.dtype)
    q, k = conv[..., :Dk].reshape(B, T, 1, Dk), conv[..., Dk:2 * Dk].reshape(B, T, 1, Dk)
    v = conv[..., 2 * Dk:].reshape(B, T, 1, Dv)
    gate = -A_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias)
    beta = torch.sigmoid(b)
    gate, beta = gate * cm.to(gate.dtype), beta * cm.to(beta.dtype)
    return gdn_prefill_inputs(q, k, v, gate, beta, chunk_size=128), conv, beta


def _np(x):
    import ml_dtypes
    return x.float().numpy().astype(ml_dtypes.bfloat16) if x.dtype == bf else x.numpy()


def _prologue(p, conv_w, mask, A_log, dt_bias):
    nki = pytest.importorskip("nki")
    from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import gdn_prefill_prologue_kernel

    gp = torch.stack([-A_log.float().exp(), dt_bias.float()], dim=-1)
    outs = nki.simulate(gdn_prefill_prologue_kernel)(_np(p), _np(conv_w), mask.numpy(), gp.numpy(), Dk=Dk, Dv=Dv)
    return [torch.from_numpy(np.asarray(o, dtype=np.float32)) for o in outs]


@pytest.mark.parametrize("B,T,pad", [(1, 256, 0), (2, 256, 50), (1, 384, 0), (2, 512, 300)])
@pytest.mark.parametrize("conv_shift", [True, False])
def test_prologue_matches_the_torch_path(B, T, pad, conv_shift):
    args = _inputs(B, T, pad, seed=B * T + pad)
    (tensors, _), _, _ = _torch_path(*args, conv_shift=conv_shift)
    got = _prologue(*args)
    for name, x, ref in zip(("q", "k", "kb", "vb", "g"), got, tensors[:5]):
        x = x.reshape(ref.shape)
        if name == "g":
            torch.testing.assert_close(x, ref, rtol=1e-5, atol=1e-6)
        else:  # one bf16 rounding (l2norm fp32 vs per-op bf16; the conv paths' rounding)
            torch.testing.assert_close(x, ref, rtol=1.6e-2, atol=1e-2)
            assert ((x - ref).norm() / ref.norm()).item() < 1e-2, name


@pytest.mark.parametrize("B,T,pad", [(2, 256, 50), (1, 384, 0)])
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
    for name, x, w in zip(("q", "k", "kb", "vb"), got[:4], want):
        d = (x.reshape(w.shape) - w).abs()
        assert (d > 0).float().mean().item() < 1e-3, name   # rare 1-ulp flips from the sum order
        torch.testing.assert_close(x.reshape(w.shape), w, rtol=8e-3, atol=1e-3)


@pytest.mark.parametrize("B,T,pad", [(2, 256, 50), (1, 384, 0)])
def test_gdn_output_through_the_prologue(B, T, pad):
    nki = pytest.importorskip("nki")
    from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import gdn_prefill_consts, gdn_prefill_kernel

    args = _inputs(B, T, pad, seed=B * T + pad + 2)
    (tensors, c), _, _ = _torch_path(*args, conv_shift=True)
    got = _prologue(*args)
    ref_out, ref_state = nki.simulate(gdn_prefill_kernel)(*(t.numpy() for t in tensors), **c)
    pro = [x.reshape(t.shape).numpy() for x, t in zip(got, tensors[:5])]
    out, state = nki.simulate(gdn_prefill_kernel)(*pro, *(t.numpy() for t in gdn_prefill_consts(128, Dk, "cpu")), **c)
    for x, r in ((out, ref_out), (state, ref_state)):
        x, r = np.asarray(x, dtype=np.float32), np.asarray(r, dtype=np.float32)
        assert np.linalg.norm(x - r) / np.linalg.norm(r) < 1e-2


def _dn(k_heads=1, v_heads=1):
    dn = Qwen3_5MoeGatedDeltaNet.__new__(Qwen3_5MoeGatedDeltaNet)
    nn.Module.__init__(dn)
    dn.num_k_heads_per_rank, dn.num_v_heads_per_rank = k_heads, v_heads
    return dn


@pytest.mark.parametrize("flag,gdn,T,heads,mask_T,expect", [
    ("1", "1", 2048, (1, 1), 2048, True), ("1", "1", 2176, (1, 1), None, True),
    ("1", "1", 128, (1, 1), 128, False),      # the GDN kernel runs for T > 128 only
    ("1", "1", 200, (1, 1), 200, False),      # not a multiple of 128
    ("1", "1", 2048, (2, 1), 2048, False),    # two key heads per rank
    ("1", "1", 2048, (1, 2), 2048, False),    # two value heads per rank
    ("1", "1", 2048, (1, 1), 1, False),       # mask of another length
    ("1", None, 2048, (1, 1), 2048, False),   # no GDN prefill kernel
    (None, "1", 2048, (1, 1), 2048, False),
])
def test_prologue_gate(monkeypatch, flag, gdn, T, heads, mask_T, expect):
    for name, val in ((FLAG, flag), ("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL", gdn)):
        if val is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, val)
    mask = None if mask_T is None else torch.ones(2, mask_T)
    assert _dn(*heads)._prefill_dn_prologue(T, mask) is expect
