# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_ROWS (CPU): the DeltaNet prefill's conv state (the last kernel_size - 1
real positions of each sequence, written to the bound conv state cache at its slot) gathered as whole token rows of the
token-major in_proj output instead of an element gather on its channel-major view. Through the real __init__ / weight
loaders / forward on a fake TP group (test_dn_prior_state's harness), a right-padded batch with sequences shorter than,
equal to and longer than kernel_size - 1: the conv state cache, the recurrent state cache and the mixer output are bitwise
equal with and without the flag (fp32 module with an fp32 or a bf16 conv state cache; HF conv path and the shifted conv).

Run:
    pytest test/models/qwen3_5_moe/test_prefill_conv_state_rows.py -v
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_dn_prior_state import FLAGS, KS, _ckpt, _config, _module  # noqa: E402

FLAG = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_ROWS"
H, DK, DV = 64, 16, 16


def _run(monkeypatch, rows, conv_dtype, conv_shift, x, lens, slots):
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL", "0")  # the torch path (CPU)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT", "1" if conv_shift else "0")
    monkeypatch.setenv(FLAG, "1" if rows else "0")
    la = _module(monkeypatch, _config(H, DK, DV, torch.float32), _ckpt(H, DK, DV), conv_dtype)
    la.conv_state_cache.fill_(float("nan"))  # every written slot must be overwritten
    B, T, _ = x.shape
    mask = (torch.arange(T)[None, :] < torch.as_tensor(lens)[:, None]).to(torch.float32)
    out = la(x.reshape(-1, H), is_decode=False, attention_mask=mask, state_slots=torch.as_tensor(slots),
             num_prefill_seqs=B).reshape(B, T, -1)  # no has_prior: today's unseeded prefill path
    return out, la.conv_state_cache[slots].clone(), la.recurrent_state_cache[slots].clone()


@pytest.mark.parametrize("conv_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("conv_shift", [False, True])
def test_conv_state_rows_bitwise_equal(monkeypatch, conv_dtype, conv_shift):
    g = torch.Generator().manual_seed(3)
    T = 20
    lens = [1, 2, KS - 1, KS, 7, 15, 19, 20]  # shorter than, equal to and longer than the conv state (KS - 1 = 3)
    slots = [5, 0, 7, 2, 1, 6, 3, 4]
    x = torch.randn(len(lens), T, H, generator=g)
    a = _run(monkeypatch, False, conv_dtype, conv_shift, x, lens, slots)
    b = _run(monkeypatch, True, conv_dtype, conv_shift, x, lens, slots)
    assert torch.isfinite(a[1]).all()
    for u, v, name in zip(a, b, ("out", "conv state", "recurrent state")):
        assert u.shape == v.shape and torch.equal(u, v), name
