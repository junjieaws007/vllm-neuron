# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_C64 (CPU, NKI simulator): the GDN prefill kernel and the DeltaNet prefill prologue
kernel at HF's chunk size 64 (torch_chunk_gated_delta_rule's default) instead of 128.
- gdn_prefill_kernel at C = 64 against the model's torch reference _torch_chunk_gated_delta_rule at chunk 64 (HF's
  algorithm), output and final state, several B x T incl. T not a multiple of 64, plus a run of repeated tokens (the stable
  inverse's hard case).
- gdn_prefill_prologue_kernel at C = 64 against the torch path's prologue padded to 64 (gdn_prefill_inputs chunk 64): same
  tolerance as at 128 (one bf16 rounding), pad rows exact zero.
- chunk_gated_delta_rule_nki_from_proj at chunk 64 (prologue + kernel) against chunk_gated_delta_rule_nki at chunk 64.
- the model's chunk choice (_gdn_prefill_chunk) and the flag default.

Run:
    pytest test/models/qwen3_5_moe/test_gdn_prefill_c64.py -v
"""
import numpy as np
import pytest
import torch

from test.models.qwen3_5_moe.test_gdn_prefill_prologue import Dk, _inputs, _np, _torch_path, bf
from vllm_neuron.model.qwen3_5_moe import model_bf16

nki = pytest.importorskip("nki")
from vllm_neuron.model.qwen3_5_moe import gdn_prefill_kernel as gk  # noqa: E402

FLAG = "VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_C64"


def _qkvgb(B, T, H, D, Dv, seed, repeat=0):
    g = torch.Generator().manual_seed(seed)
    q, k = (torch.randn(B, T, H, D, generator=g).to(bf).float() for _ in range(2))
    v = torch.randn(B, T, H, Dv, generator=g).to(bf).float()
    gl = -torch.nn.functional.softplus(torch.randn(B, T, H, generator=g) - 2.0)
    beta = torch.sigmoid(torch.randn(B, T, H, generator=g)).to(bf).float()
    if repeat:  # a run of identical tokens: identical keys, beta near 1, decay near 0
        k[:, 8:8 + repeat] = k[:, 8:9]
        beta[:, 8:8 + repeat] = 0.999
        gl[:, 8:8 + repeat] = -1e-4
    return q, k, v, gl, beta


@pytest.mark.parametrize("B,T,H,repeat", [(2, 64, 1, 0), (1, 256, 1, 0), (1, 200, 2, 0), (3, 64, 2, 0), (1, 128, 1, 48),
                                          (4, 32, 2, 0)])  # T 32: the timed b128S bucket
def test_kernel_c64_matches_the_chunk64_reference(B, T, H, repeat):
    D, Dv = 128, 128
    q, k, v, gl, beta = _qkvgb(B, T, H, D, Dv, seed=B * T + H + repeat, repeat=repeat)
    tensors, c = gk.gdn_prefill_inputs(q, k, v, gl, beta, chunk_size=64)
    assert c["C"] == 64 and c["N"] == -(-T // 64)
    out, st = nki.simulate(gk.gdn_prefill_kernel)(*(t.numpy() for t in tensors), **c)
    out = torch.from_numpy(np.asarray(out, dtype=np.float32)).reshape(B, H, -1, Dv)[:, :, :T].transpose(1, 2)
    st = torch.from_numpy(np.asarray(st, dtype=np.float32)).reshape(B, H, D, Dv)
    ro, rs = model_bf16._torch_chunk_gated_delta_rule(q, k, v, gl, beta, chunk_size=64, initial_state=None,
                                                      output_final_state=True)
    for x, r in ((out, ro), (st, rs)):
        assert ((x - r.float()).norm() / r.float().norm()).item() < 1e-5  # fp32 association


@pytest.mark.parametrize("B,T,pad,HV,Dvh", [(3, 64, 10, 2, 128), (2, 200, 30, 1, 64), (1, 256, 0, 2, 128),
                                            (4, 32, 12, 2, 128)])
def test_prologue_c64_matches_the_torch_path(B, T, pad, HV, Dvh):
    args = _inputs(B, T, pad, seed=B * T + pad + HV + 64, HV=HV, Dvh=Dvh)
    (tensors128, _), conv, beta = _torch_path(*args, conv_shift=True)
    p, conv_w, mask, A_log, dt_bias = args
    gp = torch.stack([-A_log.float().exp(), dt_bias.float()], dim=-1)
    got = [torch.from_numpy(np.asarray(o, dtype=np.float32)) for o in nki.simulate(gk.gdn_prefill_prologue_kernel)(
        _np(p), _np(conv_w), mask.numpy(), gp.numpy(), Dk=Dk, Dv=Dvh, HV=HV, C=64)]
    Tp = -(-T // 64) * 64
    for name, x in zip(("q", "k", "kb", "vb", "g"), got):
        x = x.reshape(B * HV, Tp, -1)
        assert (x[:, T:] == 0).all(), name  # rows past T: exact zeros
    # the chunk-128 torch inputs restricted to the real rows (the prologue's values don't depend on the chunk)
    for name, x, ref in zip(("q", "k", "kb", "vb", "g"), got, tensors128[:5]):
        x = x.reshape(B * HV, Tp, -1)[:, :T]
        r = ref.reshape(B * HV, ref.shape[1], -1)[:, :T]
        if name == "g":
            torch.testing.assert_close(x, r, rtol=1e-5, atol=1e-6)
        else:
            torch.testing.assert_close(x, r, rtol=1.6e-2, atol=1e-2)


@pytest.mark.parametrize("state_vk", [False, True])
@pytest.mark.parametrize("B,T,pad,HV,Dvh", [(3, 64, 10, 2, 128), (1, 256, 40, 1, 64), (4, 32, 12, 2, 128)])
def test_from_proj_c64_matches_chunk64_nki(monkeypatch, state_vk, B, T, pad, HV, Dvh):
    pytest.importorskip("libtorch_neuronx_lite")
    import libtorch_neuronx_lite.nki.nki_hop as hop

    def fake_wrap(kernel):
        def run(*a, **kw):
            outs = nki.simulate(kernel)(*(_np(x) if isinstance(x, torch.Tensor) else x for x in a), **kw)
            return [torch.from_numpy(np.asarray(o, dtype=np.float32)) for o in outs]
        return None, run

    monkeypatch.setattr(hop, "wrap_nki", fake_wrap)
    p, conv_w, mask, A_log, dt_bias = _inputs(B, T, pad, seed=21 + T, HV=HV, Dvh=Dvh)
    gp = torch.stack([-A_log.float().exp(), dt_bias.float()], dim=-1)
    out, state = gk.chunk_gated_delta_rule_nki_from_proj(p, conv_w, mask, gp, Dk, Dvh, chunk_size=64, state_vk=state_vk,
                                                         HV=HV)
    assert out.shape == (B, T, HV, Dvh)
    _, conv, _ = _torch_path(p, conv_w, mask, A_log, dt_bias, conv_shift=True)
    cd = conv_w.shape[0]
    zc = cd + HV * Dvh
    q = conv[..., :Dk].reshape(B, T, 1, Dk).repeat_interleave(HV, dim=2)
    k = conv[..., Dk:2 * Dk].reshape(B, T, 1, Dk).repeat_interleave(HV, dim=2)
    v = conv[..., 2 * Dk:].reshape(B, T, HV, Dvh)
    cm = mask[:, :, None]
    g = (-A_log.float().exp() * torch.nn.functional.softplus(p[..., zc + HV:].float() + dt_bias)) * cm
    beta = torch.sigmoid(p[..., zc:zc + HV]) * cm.to(bf)
    ref_out, ref_state = gk.chunk_gated_delta_rule_nki(q, k, v, g, beta, chunk_size=64, state_vk=state_vk)
    for x, r in ((out.float(), ref_out.float()), (state, ref_state)):
        assert (x - r).norm() / r.norm() < 1e-2


@pytest.mark.parametrize("val,T,want", [(None, 64, 128), ("0", 64, 128), ("1", 32, 64), ("1", 64, 64), ("1", 8192, 64),
                                        ("1", 8193, 128), ("1", 16384, 128)])  # C 64 only while ceil(T / 64) <= 128 partitions
def test_model_chunk_choice(monkeypatch, val, T, want):
    if val is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, val)
    assert model_bf16._gdn_prefill_chunk(T) == want
