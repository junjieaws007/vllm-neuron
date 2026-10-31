# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_KERNEL: Qwen3.5's prefill attention (head_dim 256) on the nkilib
attention_cte kernel, called as Qwen3_5MoeAttention._prefill_flash calls it (q pre-scaled by 1/16, exact in bf16;
q, k [B, D, S], v [B, S, D] -> [B, D, S], causal), against an fp32 reference of the same attention and against
NF.flash_attention's torch fallback in bf16 (what the model ran so far): the kernel's error vs fp32 is at the bf16
level and no larger than the fallback's. Shapes: a 16384-row step under ATTN_SPLIT (2 sequences x 2048 per rank), b1
(1 x 2176), a short 256. The device cases need a Neuron device (NEURON_PLATFORM_TARGET_OVERRIDE=trn3,
NEURON_LOGICAL_NC_CONFIG=1, runtime 2.35); the gate cases run on CPU.

Run:
    pytest test/models/qwen3_5_moe/test_prefill_attn_d256_kernel.py -v -s
"""
import os

import numpy as np
import pytest
import torch

FLAG = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_KERNEL"
MIN_TPAD = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_MIN_TPAD"
D = 256


def _inputs(B, S, seed):
    g = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    q = torch.randn(B, D, S, generator=g).to(bf)
    k = torch.randn(B, D, S, generator=g).to(bf)
    v = torch.randn(B, S, D, generator=g).to(bf)
    return q, k, v


def _reference(q, k, v, dtype):
    """softmax(q^T k / 16, causal) v in dtype (softmax in fp32), [B, D, S] out."""
    qf, kf, vf = (x.to(dtype) for x in (q, k, v))
    s = torch.matmul(qf.transpose(1, 2), kf).float() * D ** -0.5
    S = s.shape[-1]
    s = s.masked_fill(torch.ones(S, S, dtype=torch.bool).triu(1), torch.finfo(torch.float32).min)
    p = torch.softmax(s, dim=-1).to(dtype)
    return torch.matmul(p, vf).float().transpose(1, 2)


def _rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item(), ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()


@pytest.mark.parametrize("B,S", [(2, 2048), (1, 2176), (1, 256)])
def test_kernel_matches_fp32_reference(B, S):
    pytest.importorskip("nki")
    import ml_dtypes
    import nki.language as nl
    from vllm_neuron.functional.attention.attention_cte import jitted_attention_cte

    q, k, v = _inputs(B, S, seed=B * S)
    np_bf = lambda x: x.float().numpy().astype(ml_dtypes.bfloat16)
    qs = (q * D ** -0.5).to(torch.bfloat16)  # 1/16: exact
    assert torch.equal(qs.float() * 16, q.float())
    if not os.path.exists("/dev/neuron0"):
        pytest.skip("attention_cte needs a Neuron device")
    out = jitted_attention_cte[1](q=np_bf(qs), k=np_bf(k), v=np_bf(v), scale=1.0, causal_mask=True, sliding_window=0,
                                  tp_q=False, tp_k=False, tp_out=True, cache_softmax=False, softmax_dtype=nl.float32)
    out = torch.from_numpy(np.asarray(out, dtype=np.float32)).reshape(B, D, S)
    ref = _reference(q, k, v, torch.float32)
    fallback = _reference(q, k, v, torch.bfloat16)  # the torch path's bf16 matmuls, fp32 softmax
    ek, rk = _rel(out, ref)
    ef, rf = _rel(fallback, ref)
    print(f"B={B} S={S}: kernel vs fp32 max {ek:.2e} rms {rk:.2e}; bf16 fallback vs fp32 max {ef:.2e} rms {rf:.2e}")
    assert torch.isfinite(out).all()
    assert rk < 1e-2 and ek < 5e-2
    assert rk < 2 * rf + 1e-3


def _attn():
    import torch.nn as nn
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeAttention

    at = Qwen3_5MoeAttention.__new__(Qwen3_5MoeAttention)
    nn.Module.__init__(at)
    at.scaling = D ** -0.5
    return at


@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_cpu_tensors_keep_the_flash_attention_path(monkeypatch, flag):
    """On CPU (no kernel) _prefill_flash is NF.flash_attention whatever the flag."""
    import vllm_neuron.functional as NF

    if flag is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, flag)
    q, k, v = _inputs(1, 128, seed=3)
    want = NF.flash_attention(q, k, v, scale=D ** -0.5, tp_q=False, tp_out=True)
    torch.testing.assert_close(_attn()._prefill_flash(q, k, v), want, rtol=0, atol=0)


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("flag,min_tpad,S,expect", [
    (None, None, 2048, None), (None, None, 64, False), ("1", None, 64, False), ("1", None, 2048, True),
    ("1", None, 2176, True), ("1", "64", 64, True), ("1", "4096", 2176, False), ("0", "64", 2048, False)])
def test_kernel_only_from_min_tpad(monkeypatch, bf16, flag, min_tpad, S, expect):
    """_d256_kernel_len: the kernel only with the switch on (unset: on for the bf16 checkpoint, off for MXFP4; expect None =
    follows the checkpoint) and sequences of at least ..._MIN_TPAD (padded) tokens. At T_pad 64 (b128 short prompts) the
    kernel made a trn3 60L prefill 612 -> 1096 ms; it was never accuracy-gated that short."""
    import vllm_neuron.model.qwen3_5_moe.model_bf16 as mb
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import _d256_kernel_len

    monkeypatch.setattr(mb, "_BF16_CHECKPOINT", bf16)
    expect = bf16 if expect is None else expect
    for name, val in ((FLAG, flag), (MIN_TPAD, min_tpad)):
        if val is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, val)
    assert _d256_kernel_len(S) is expect

