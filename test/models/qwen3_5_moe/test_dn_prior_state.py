# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE (CPU; 128K plan step 2): chunked prefill of the TP-world DeltaNet. A prompt
prefilled in 2, 4 or 16 chunks (each chunk one prefill call of the real __init__ / weight loaders / _forward_prefill on a
fake TP group, its padding masked; has_prior 0 for the first chunk, 1 after) gives the same mixer output on every real
token and the same final conv / recurrent states in the bound caches as the prompt in one call:
  - the torch path (fp32 module, conv by shift or by conv1d, HF or S^T state cache layout), 1e-5;
  - the kernel path (bf16 module, the GDN prefill kernel with and without its prologue kernel, both in the NKI simulator
    through a stand-in for wrap_nki), bf16 outputs within 1e-2 and states within 1e-4.
A batch that mixes continued and new sequences leaks nothing between rows: a new sequence on a slot holding NaN gives the
same output and states as on a fresh slot. 16 chunks stay finite. Under the flag the decoder layer keeps the TP-world
DeltaNet (no row groups).

Run:
    pytest test/models/qwen3_5_moe/test_dn_prior_state.py -v
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_prefill_row_groups_dn import _Group, _layer, _load  # noqa: E402

from vllm_neuron.model.qwen3_5_moe import model_bf16  # noqa: E402
from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet  # noqa: E402

NK, NV, KS = 2, 8, 4
W, RANK = 8, 3  # fake TP world: 1 v head (and its k head) per rank
FLAGS = ("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL", "VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK",
         "VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT", "VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE",
         "VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_MIN_T")


def _config(H, DK, DV, dtype):
    return SimpleNamespace(hidden_size=H, linear_num_key_heads=NK, linear_num_value_heads=NV, linear_key_head_dim=DK,
                           linear_value_head_dim=DV, linear_conv_kernel_dim=KS, torch_dtype=dtype, rms_norm_eps=1e-6)


def _ckpt(H, DK, DV, seed=7):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) * 0.2  # noqa: E731
    conv_dim = 2 * NK * DK + NV * DV
    return {"in_proj_qkv.weight": r(conv_dim, H), "in_proj_z.weight": r(NV * DV, H), "in_proj_b.weight": r(NV, H),
            "in_proj_a.weight": r(NV, H), "out_proj.weight": r(H, NV * DV), "conv1d.weight": r(conv_dim, 1, KS),
            "dt_bias": r(NV) + 1.0, "A_log": r(NV), "norm.weight": 1.0 + r(DV)}


def _module(monkeypatch, cfg, ck, conv_dtype, slots=8):
    monkeypatch.setattr(model_bf16, "get_tp_group", lambda: _Group(W, RANK))
    la = Qwen3_5MoeGatedDeltaNet(cfg, layer_idx=0)
    _load(la, ck, RANK)
    assert la.num_v_heads_per_rank == 1 and la.num_k_heads_per_rank == 1 and not la.row_group_instance
    la.conv_state_cache = torch.zeros(slots, la.conv_dim_per_rank, KS - 1, dtype=conv_dtype)
    la.recurrent_state_cache = torch.zeros(slots, la.num_v_heads_per_rank, la.head_k_dim, la.head_v_dim)
    return la


def _prefill(la, x, lens, slots, has_prior):
    """One prefill call: x [B, T, H] (rows right-padded to T), lens [B] real tokens, the rows' slots and has_prior."""
    B, T, H = x.shape
    mask = (torch.arange(T)[None, :] < torch.as_tensor(lens)[:, None]).to(torch.float32)
    out = la(x.reshape(-1, H), is_decode=False, attention_mask=mask, state_slots=torch.as_tensor(slots),
             num_prefill_seqs=B, has_prior=torch.as_tensor(has_prior, dtype=torch.float32))
    return out.reshape(B, T, -1)


def _chunk_lens(L, n, align):
    S = -(-L // n)
    S = -(-S // align) * align
    lens = []
    while sum(lens) < L:
        lens.append(min(S, L - sum(lens)))
    return S, lens


def _one_shot_and_chunked(la_one, la_chk, x, L, n, align, slot):
    """x [L, H]: the prompt. Returns (one-shot out [L, H], chunked out [L, H]); the states are in each module's cache
    at slot. The chunked module's slot starts with NaN (a reused slot): the first chunk must not read it."""
    H = x.shape[-1]
    Tp = -(-L // align) * align
    xo = torch.zeros(1, Tp, H, dtype=x.dtype)
    xo[0, :L] = x
    one = _prefill(la_one, xo, [L], [slot], [0.0])[0, :L]
    la_chk.conv_state_cache[slot] = float("nan")
    la_chk.recurrent_state_cache[slot] = float("nan")
    S, lens = _chunk_lens(L, n, align)
    outs, t0 = [], 0
    for c, ln in enumerate(lens):
        xc = torch.zeros(1, S, H, dtype=x.dtype)
        xc[0, :ln] = x[t0:t0 + ln]
        outs.append(_prefill(la_chk, xc, [ln], [slot], [float(c > 0)])[0, :ln])
        t0 += ln
    assert len(lens) == n
    return one, torch.cat(outs)


def _assert_states(la_a, la_b, slot, rtol, atol):
    for name in ("conv_state_cache", "recurrent_state_cache"):
        a, b = getattr(la_a, name)[slot].float(), getattr(la_b, name)[slot].float()
        assert torch.isfinite(b).all(), f"{name} not finite"
        torch.testing.assert_close(b, a, rtol=rtol, atol=atol, msg=lambda m: f"{name}: {m}")


@pytest.mark.parametrize("n", [2, 4, 16])
@pytest.mark.parametrize("conv_shift", [False, True])
@pytest.mark.parametrize("state_vk", [False, True])
def test_torch_path_chunks_match_one_shot(monkeypatch, n, conv_shift, state_vk):
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    if conv_shift:
        monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT", "1")
    if state_vk:
        monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK", "1")
    H, DK, DV = 32, 16, 16
    cfg, ck = _config(H, DK, DV, torch.float32), _ckpt(H, DK, DV)
    la_one, la_chk = (_module(monkeypatch, cfg, ck, torch.float32) for _ in range(2))
    assert la_one.state_vk == state_vk
    L = 1000
    x = torch.randn(L, H, generator=torch.Generator().manual_seed(3))
    one, chk = _one_shot_and_chunked(la_one, la_chk, x, L, n, 64, slot=5)
    assert torch.isfinite(chk).all()
    torch.testing.assert_close(chk, one, rtol=1e-5, atol=1e-5)
    _assert_states(la_one, la_chk, 5, 1e-5, 1e-5)


def test_mixed_batch_leaks_nothing(monkeypatch):
    """One batched prefill call of 3 rows: row 0 continues sequence A (slot 5 holds A's state after its first chunk),
    row 1 starts sequence B on slot 1 holding NaN, row 2 continues sequence C (slot 6). Each row's output and final
    states equal its sequence's single-row chunked run on its own module."""
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    H, DK, DV = 32, 16, 16
    cfg, ck = _config(H, DK, DV, torch.float32), _ckpt(H, DK, DV)
    g = torch.Generator().manual_seed(4)
    xa, xb, xc = (torch.randn(300, H, generator=g) for _ in range(3))
    la = _module(monkeypatch, cfg, ck, torch.float32)
    _prefill(la, xa[None, :128], [128], [5], [0.0])
    _prefill(la, xc[None, :128], [128], [6], [0.0])
    la.conv_state_cache[1] = float("nan")
    la.recurrent_state_cache[1] = float("nan")
    T = 192
    xs = torch.zeros(3, T, H)
    xs[0, :172], xs[1, :150], xs[2, :100] = xa[128:300], xb[:150], xc[128:228]
    out = _prefill(la, xs, [172, 150, 100], [5, 1, 6], [1.0, 0.0, 1.0])
    for row, (xq, first, ln, slot) in enumerate(((xa, 128, 172, 5), (xb, 0, 150, 1), (xc, 128, 100, 6))):
        ref = _module(monkeypatch, cfg, ck, torch.float32)
        if first:
            _prefill(ref, xq[None, :first], [first], [slot], [0.0])
        r = torch.zeros(1, T, H)
        r[0, :ln] = xq[first:first + ln]
        ref_out = _prefill(ref, r, [ln], [slot], [float(first > 0)])
        assert torch.isfinite(out[row, :ln]).all(), f"row {row} not finite"
        torch.testing.assert_close(out[row, :ln], ref_out[0, :ln], rtol=1e-5, atol=1e-5)
        _assert_states(ref, la, slot, 1e-5, 1e-5)


@pytest.fixture
def nki_sim(monkeypatch):
    """wrap_nki stand-in: the kernels run in the NKI simulator on the CPU tensors (test_gdn_prefill_prologue)."""
    nki = pytest.importorskip("nki")
    pytest.importorskip("libtorch_neuronx_lite")
    import ml_dtypes
    import libtorch_neuronx_lite.nki.nki_hop as hop

    def _np(t):
        t = t.detach()
        return t.float().numpy().astype(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16 else t.contiguous().numpy()

    def fake_wrap(kernel):
        def run(*args, **kw):
            outs = nki.simulate(kernel)(*(_np(a) if isinstance(a, torch.Tensor) else a for a in args), **kw)
            return [torch.from_numpy(np.asarray(o, dtype=np.float32)) for o in outs]
        return None, run

    monkeypatch.setattr(hop, "wrap_nki", fake_wrap)


@pytest.mark.parametrize("n", [2, 4, 16])
@pytest.mark.parametrize("prologue", [False, True])
@pytest.mark.parametrize("state_vk", [False, True])
def test_kernel_path_chunks_match_one_shot(monkeypatch, nki_sim, n, prologue, state_vk):
    """The GDN prefill kernel (seeded from the cache: s0_h) and, with the prologue, its conv taps from the conv cache
    (conv0), in the simulator: 128-aligned chunks of 256 tokens (the kernel path needs T > 128) vs one call."""
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL", "1")
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT", "1")
    if prologue:
        monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE", "1")
    if state_vk:
        monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK", "1")
    H, DK, DV = 128, 32, 32
    cfg, ck = _config(H, DK, DV, torch.bfloat16), _ckpt(H, DK, DV)
    la_one, la_chk = (_module(monkeypatch, cfg, ck, torch.bfloat16) for _ in range(2))
    calls = []
    from vllm_neuron.model.qwen3_5_moe import gdn_prefill_kernel as gk

    for name in ("chunk_gated_delta_rule_nki", "chunk_gated_delta_rule_nki_from_proj"):
        f = getattr(gk, name)
        monkeypatch.setattr(gk, name, lambda *a, _f=f, _n=name, **kw: (calls.append(_n), _f(*a, **kw))[1])
    L = 16 * 250
    x = (torch.randn(L, H, generator=torch.Generator().manual_seed(5)) * 0.5).to(torch.bfloat16)
    one, chk = _one_shot_and_chunked(la_one, la_chk, x, L, n, 256 if n == 16 else 128, slot=2)
    want = "chunk_gated_delta_rule_nki_from_proj" if prologue else "chunk_gated_delta_rule_nki"
    assert calls and set(calls) == {want}, f"kernel path not taken: {set(calls)}"
    assert torch.isfinite(chk.float()).all()
    err = ((chk.float() - one.float()).norm() / one.float().norm()).item()
    print(f"n={n} prologue={prologue} state_vk={state_vk}: chunked vs one-shot out rel L2 {err:.2e}, max abs "
          f"{(chk.float() - one.float()).abs().max():.2e}")
    torch.testing.assert_close(chk.float(), one.float(), rtol=1e-2, atol=1e-2)
    _assert_states(la_one, la_chk, 2, 1e-4, 1e-4)


def test_layer_keeps_the_tp_world_deltanet_under_the_flag(monkeypatch):
    monkeypatch.setattr(model_bf16, "_PREFILL_SP", True)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_MIN_ROWS", raising=False)
    meta = {"layers.3.linear_attn": {"prefill_num_seqs": 8}}
    normed = torch.zeros(128, 8)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE", raising=False)
    assert _layer(32)._dn_row_groups(normed, False, meta, torch.tensor([5])) is True
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE", "1")
    assert _layer(32)._dn_row_groups(normed, False, meta, torch.tensor([5])) is False
