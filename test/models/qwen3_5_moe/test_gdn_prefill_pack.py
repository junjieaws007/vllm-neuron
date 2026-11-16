# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK (CPU, NKI simulator): gdn_prefill_kernel(pack=P) with P short sequences per
chunk (block-diagonal masks, per-segment g_last and states, no scan from a zero state) against the unpacked kernel, each
sequence padded to a whole chunk.
- packed vs unpacked: output and final state, through the model's host path (gdn_prefill_inputs / gdn_prefill_unpack),
  state_vk on and off, P 2 / 4 / 8, a chain count that is not a multiple of P (zero chains), T below the segment length,
  chunk 64, a run of repeated tokens (the stable inverse's hard case), psum_direct and Scalar copies. Expected bitwise
  equal (each segment's nonzero terms meet in the same order; the masked terms are exact zeros); the test reports the max
  difference if not.
- packed against the model's torch reference (_torch_chunk_gated_delta_rule, HF's algorithm).
- chunk_gated_delta_rule_nki(pack=True) (wrap_nki replaced by the simulator) against pack=False, and its fallback to the
  unpacked kernel with an initial state; gdn_pack_seg's segment choice; the flag's default.

Run:
    pytest test/models/qwen3_5_moe/test_gdn_prefill_pack.py -v
"""
import numpy as np
import pytest
import torch

from vllm_neuron.model.qwen3_5_moe import model_bf16

nki = pytest.importorskip("nki")
from vllm_neuron.model.qwen3_5_moe import gdn_prefill_kernel as gk  # noqa: E402

FLAG = "VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK"
bf = torch.bfloat16


def _qkvgb(B, T, H, D, Dv, seed, repeat=0):
    g = torch.Generator().manual_seed(seed)
    q, k = (torch.randn(B, T, H, D, generator=g).to(bf).float() for _ in range(2))
    v = torch.randn(B, T, H, Dv, generator=g).to(bf).float()
    gl = -torch.nn.functional.softplus(torch.randn(B, T, H, generator=g) - 2.0)
    beta = torch.sigmoid(torch.randn(B, T, H, generator=g)).to(bf).float()
    if repeat:  # a run of identical tokens: identical keys, beta near 1, decay near 0
        k[:, 2:2 + repeat] = k[:, 2:3]
        beta[:, 2:2 + repeat] = 0.999
        gl[:, 2:2 + repeat] = -1e-4
    return q, k, v, gl, beta


def _sim(tensors, c, **kw):
    c = dict(c)
    sel = c.pop("seg_sel", None)
    extra = {} if sel is None else {"seg_sel": sel.numpy()}
    outs = nki.simulate(gk.gdn_prefill_kernel)(*(t.numpy() for t in tensors), **c, **extra, **kw)
    return [torch.from_numpy(np.asarray(o, dtype=np.float32)) for o in outs]


def _run(q, k, v, gl, beta, chunk, pack, state_vk=False, **kw):
    B, T, H, _ = q.shape
    tensors, c = gk.gdn_prefill_inputs(q, k, v, gl, beta, chunk_size=chunk, pack=pack)
    out, st = _sim(tensors, c, state_vk=state_vk, **kw)
    return gk.gdn_prefill_unpack(out, st, B, H, T, c, state_vk=state_vk), c


def _maxdiff(a, b):
    return (a - b).abs().max().item()


@pytest.mark.parametrize("state_vk", [False, True])
@pytest.mark.parametrize("B,T,H,chunk,P,repeat", [
    (8, 32, 2, 128, 4, 0),   # b128S's per-rank shape (fewer sequences): 32-token sequences, 2 value heads
    (5, 32, 1, 128, 4, 0),   # 5 chains: padded to 8 with zero chains
    (3, 64, 2, 128, 2, 0),   # the 64 bucket
    (4, 20, 2, 128, 4, 0),   # T below the segment (20 -> 32)
    (6, 16, 1, 128, 8, 0),   # 16-token segments
    (4, 32, 2, 64, 2, 0),    # chunk 64 (GDN_PREFILL_C64)
    (4, 32, 1, 128, 4, 24),  # repeated tokens
])
def test_packed_matches_unpacked(state_vk, B, T, H, chunk, P, repeat):
    D = Dv = 128
    x = _qkvgb(B, T, H, D, Dv, seed=B * T + H + chunk + repeat, repeat=repeat)
    (po, ps), c = _run(*x, chunk=chunk, pack=True, state_vk=state_vk)
    assert c["pack"] == P and c["N"] == 1 and c["H"] == -(-(B * H) // P)
    (uo, us), cu = _run(*x, chunk=chunk, pack=False, state_vk=state_vk)
    assert "pack" not in cu
    assert po.shape == uo.shape == (B, T, H, Dv) and ps.shape == us.shape
    assert torch.equal(po, uo), f"out max diff {_maxdiff(po, uo)}"
    assert torch.equal(ps, us), f"state max diff {_maxdiff(ps, us)}"


@pytest.mark.parametrize("copy_engine,psum_direct", [("vector", True), ("scalar", False), ("scalar", True)])
def test_packed_matches_unpacked_engines(copy_engine, psum_direct):
    B, T, H, D, Dv = 4, 32, 2, 128, 128
    x = _qkvgb(B, T, H, D, Dv, seed=7)
    kw = dict(state_vk=True, copy_engine=copy_engine, psum_direct=psum_direct)
    (po, ps), _ = _run(*x, chunk=128, pack=True, **kw)
    (uo, us), _ = _run(*x, chunk=128, pack=False, **kw)
    assert torch.equal(po, uo), f"out max diff {_maxdiff(po, uo)}"
    assert torch.equal(ps, us), f"state max diff {_maxdiff(ps, us)}"


@pytest.mark.parametrize("B,T,H,repeat", [(4, 32, 2, 0), (3, 64, 1, 0), (4, 32, 1, 24)])
def test_packed_matches_the_torch_reference(B, T, H, repeat):
    D = Dv = 128
    q, k, v, gl, beta = _qkvgb(B, T, H, D, Dv, seed=31 + B * T + repeat, repeat=repeat)
    (out, st), _ = _run(q, k, v, gl, beta, chunk=128, pack=True)
    ro, rs = model_bf16._torch_chunk_gated_delta_rule(q, k, v, gl, beta, chunk_size=64, initial_state=None,
                                                      output_final_state=True)
    for x, r in ((out, ro), (st, rs)):
        assert ((x - r.float()).norm() / r.float().norm()).item() < 1e-5  # fp32 association


def _fake_wrap(monkeypatch, calls):
    pytest.importorskip("libtorch_neuronx_lite")
    import libtorch_neuronx_lite.nki.nki_hop as hop

    def fake_wrap(kernel):
        def run(*a, **kw):
            calls.append(kw.get("pack", 1))
            kw = {n: (x.numpy() if isinstance(x, torch.Tensor) else x) for n, x in kw.items()}
            outs = nki.simulate(kernel)(*(x.numpy() if isinstance(x, torch.Tensor) else x for x in a), **kw)
            return [torch.from_numpy(np.asarray(o, dtype=np.float32)) for o in outs]
        return None, run

    monkeypatch.setattr(hop, "wrap_nki", fake_wrap)


@pytest.mark.parametrize("state_vk", [False, True])
def test_wrapper_pack(monkeypatch, state_vk):
    calls = []
    _fake_wrap(monkeypatch, calls)
    B, T, H, D, Dv = 6, 32, 2, 128, 128
    q, k, v, gl, beta = (t.to(bf) for t in _qkvgb(B, T, H, D, Dv, seed=11))
    po, ps = gk.chunk_gated_delta_rule_nki(q, k, v, gl, beta, state_vk=state_vk, pack=True)
    uo, us = gk.chunk_gated_delta_rule_nki(q, k, v, gl, beta, state_vk=state_vk, pack=False)
    assert calls == [4, 1]
    assert po.dtype == bf and po.shape == (B, T, H, Dv) and ps.shape == ((B, H, Dv, D) if state_vk else (B, H, D, Dv))
    assert torch.equal(po, uo) and torch.equal(ps, us)


def test_wrapper_pack_falls_back_with_an_initial_state(monkeypatch):
    calls = []
    _fake_wrap(monkeypatch, calls)
    B, T, H, D, Dv = 2, 32, 2, 128, 128
    q, k, v, gl, beta = (t.to(bf) for t in _qkvgb(B, T, H, D, Dv, seed=13))
    s0 = torch.randn(B, H, D, Dv, generator=torch.Generator().manual_seed(3)) * 0.1
    po, ps = gk.chunk_gated_delta_rule_nki(q, k, v, gl, beta, initial_state=s0, pack=True)
    uo, us = gk.chunk_gated_delta_rule_nki(q, k, v, gl, beta, initial_state=s0, pack=False)
    assert calls == [1, 1] and torch.equal(po, uo) and torch.equal(ps, us)


@pytest.mark.parametrize("T,C,want", [(1, 128, 16), (16, 128, 16), (17, 128, 32), (32, 128, 32), (33, 128, 64),
                                      (64, 128, 64), (65, 128, None), (128, 128, None), (2048, 128, None), (32, 64, 32),
                                      (33, 64, None)])
def test_pack_seg(T, C, want):
    assert gk.gdn_pack_seg(T, C) == want


def test_flag_default_off(monkeypatch):
    from vllm_neuron import envs

    monkeypatch.delenv(FLAG, raising=False)
    assert envs.VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK is False
    monkeypatch.setenv(FLAG, "1")
    assert envs.VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK is True
