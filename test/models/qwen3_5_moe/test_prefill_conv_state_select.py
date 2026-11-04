# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT (CPU): the DeltaNet prefill's conv state (the last kernel_size - 1
real positions of each sequence, written to the bound conv state cache at its slot) as a masked max over the token rows
of the in_proj output (the selected row, -inf elsewhere) instead of a gather. Through the real __init__ / weight loaders /
forward on a fake TP group (test_dn_prior_state's harness), a right-padded batch with sequences shorter than, equal to and
longer than kernel_size - 1:
  - the conv state cache, the recurrent state cache and the mixer output are bit for bit equal to the element gather
    (both flags off) and to ..._PREFILL_CONV_STATE_ROWS (fp32 module with an fp32 or a bf16 conv state cache; HF conv path
    and the shifted conv);
  - with -0.0 in the selected rows the cache keeps the sign bit (compared as integers: -0.0 == 0.0 as floats);
  - with NaN in every padding row the conv state cache is still finite and bit for bit equal.
  - it runs only for sequences padded to fewer than ..._PREFILL_CONV_STATE_SELECT_MAX_TPAD tokens (default 1024).

Run:
    pytest test/models/qwen3_5_moe/test_prefill_conv_state_select.py -v
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_dn_prior_state import FLAGS, KS, _ckpt, _config, _module  # noqa: E402

SELECT = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT"
ROWS = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_ROWS"
H, DK, DV = 64, 16, 16
T = 20
LENS = [1, 2, KS - 1, KS, 7, 15, 19, 20]  # shorter than, equal to and longer than the conv state (KS - 1 = 3)
SLOTS = [5, 0, 7, 2, 1, 6, 3, 4]


def _bits(t):
    return t.contiguous().view(torch.int32 if t.dtype == torch.float32 else torch.int16)


def _run(monkeypatch, mode, conv_dtype, conv_shift, x, poke=None):
    for f in FLAGS + (SELECT, ROWS):
        monkeypatch.delenv(f, raising=False)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL", "0")  # the torch path (CPU)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT", "1" if conv_shift else "0")
    if mode == "rows":
        monkeypatch.setenv(ROWS, "1")
    if mode == "select":
        monkeypatch.setenv(SELECT, "1")
        monkeypatch.setenv(ROWS, "1")  # the select path takes precedence
    la = _module(monkeypatch, _config(H, DK, DV, torch.float32), _ckpt(H, DK, DV), conv_dtype)
    la.conv_state_cache.fill_(float("nan"))  # every written slot must be overwritten
    if poke is not None:  # edit the in_proj output the conv state is taken from (the model's own _in_proj, then poke)
        in_proj = la._in_proj

        def _in_proj_poked(h):
            mixed_qkv, z, b, a = in_proj(h)
            return poke(mixed_qkv), z, b, a
        la._in_proj = _in_proj_poked
    B = x.shape[0]
    mask = (torch.arange(T)[None, :] < torch.as_tensor(LENS)[:, None]).to(torch.float32)
    out = la(x.reshape(-1, H), is_decode=False, attention_mask=mask, state_slots=torch.as_tensor(SLOTS),
             num_prefill_seqs=B).reshape(B, T, -1)  # no has_prior: today's unseeded prefill path
    return out, la.conv_state_cache[SLOTS].clone(), la.recurrent_state_cache[SLOTS].clone()


def _x():
    return torch.randn(len(LENS), T, H, generator=torch.Generator().manual_seed(3))


@pytest.mark.parametrize("conv_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("conv_shift", [False, True])
def test_conv_state_select_bitwise_equal(monkeypatch, conv_dtype, conv_shift):
    x = _x()
    ref = _run(monkeypatch, "gather", conv_dtype, conv_shift, x)
    rows = _run(monkeypatch, "rows", conv_dtype, conv_shift, x)
    sel = _run(monkeypatch, "select", conv_dtype, conv_shift, x)
    assert torch.isfinite(ref[1]).all()
    for other in (rows, sel):
        for u, v, name in zip(ref, other, ("out", "conv state", "recurrent state")):
            assert u.shape == v.shape and torch.equal(_bits(u), _bits(v)), name


def _neg_zero_tails(m):
    """-0.0 in the last 2 real rows of every sequence (the token-major [B, T, conv_dim] in_proj output)."""
    m = m.clone()
    for b, n in enumerate(LENS):
        m.view(len(LENS), T, -1)[b, max(0, n - 2):n] = -0.0
    return m


@pytest.mark.parametrize("conv_dtype", [torch.float32, torch.bfloat16])
def test_conv_state_select_keeps_negative_zero(monkeypatch, conv_dtype):
    x = _x()
    ref = _run(monkeypatch, "gather", conv_dtype, False, x, _neg_zero_tails)
    sel = _run(monkeypatch, "select", conv_dtype, False, x, _neg_zero_tails)
    c = ref[1]
    assert ((c == 0) & torch.signbit(c)).any(), "the reference holds no -0.0: the test does not cover the sign"
    for u, v, name in zip(ref, sel, ("out", "conv state", "recurrent state")):
        assert torch.equal(_bits(u), _bits(v)), name


def _nan_padding(m):
    m = m.clone()
    for b, n in enumerate(LENS):
        m.view(len(LENS), T, -1)[b, n:] = float("nan")
    return m


@pytest.mark.parametrize("conv_dtype", [torch.float32, torch.bfloat16])
def test_conv_state_select_ignores_nan_padding(monkeypatch, conv_dtype):
    x = _x()
    ref = _run(monkeypatch, "gather", conv_dtype, False, x, _nan_padding)
    sel = _run(monkeypatch, "select", conv_dtype, False, x, _nan_padding)
    assert torch.isfinite(ref[1]).all() and torch.isfinite(sel[1]).all()
    assert torch.equal(_bits(ref[1]), _bits(sel[1]))


def test_conv_state_select_only_below_max_tpad(monkeypatch):
    """The select is used only for sequences padded to fewer than ..._PREFILL_CONV_STATE_SELECT_MAX_TPAD tokens (default
    1024: at 60L b128 x ~1.5k, T 2048, its B x T x conv_dim intermediates left too little HBM for the decode graph); above
    it the gather path runs (same values either way: the bitwise tests above)."""
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet as DN
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT_MAX_TPAD", raising=False)
    monkeypatch.delenv(SELECT, raising=False)
    assert not DN._conv_state_select(32)
    monkeypatch.setenv(SELECT, "1")
    assert DN._conv_state_select(32) and DN._conv_state_select(1023)
    assert not DN._conv_state_select(1024) and not DN._conv_state_select(2048)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT_MAX_TPAD", "20")
    assert DN._conv_state_select(19) and not DN._conv_state_select(T)


def test_conv_state_select_above_max_tpad_is_the_gather(monkeypatch):
    """With T >= MAX_TPAD the flag changes nothing: the same bits as the row gather (the path that then runs)."""
    x = _x()
    rows = _run(monkeypatch, "rows", torch.bfloat16, False, x)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT_MAX_TPAD", str(T))
    calls = []
    real_amax = torch.Tensor.amax
    monkeypatch.setattr(torch.Tensor, "amax", lambda self, *a, **k: calls.append(1) or real_amax(self, *a, **k))
    sel = _run(monkeypatch, "select", torch.bfloat16, False, x)
    assert not calls, "the masked max ran above MAX_TPAD"
    for u, v, name in zip(rows, sel, ("out", "conv state", "recurrent state")):
        assert torch.equal(_bits(u), _bits(v)), name
