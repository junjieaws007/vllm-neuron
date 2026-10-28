# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT (CPU): _causal_conv1d_shift on the token-major [conv state | new
tokens] rows equals the DeltaNet prefill's nn.Conv1d path (_torch_causal_conv1d on the channel-major concat, last T
outputs, transposed back): to fp32 rounding on fp32 inputs, and within one bf16 rounding on bf16 inputs (the shifted
form sums the 4 taps in fp32 and rounds once). Covers T shorter than the kernel, a zero state and a nonzero state.

Run:
    pytest test/models/qwen3_5_moe/test_prefill_conv_shift.py -v
"""
import pytest
import torch

from vllm_neuron.model.qwen3_5_moe.model_bf16 import _causal_conv1d_shift, _torch_causal_conv1d

C, K = 96, 4


def _conv_path(state, x, w):
    """_forward_prefill without the flag: [B, C, K - 1 + T] concat, conv, last T outputs, back to [B, T, C]."""
    T = x.shape[1]
    xt = torch.cat([state, x.transpose(1, 2)], dim=-1)
    return _torch_causal_conv1d(xt, w, T + K - 1)[:, :, -T:].transpose(1, 2)


def _shift_path(state, x, w):
    return _causal_conv1d_shift(torch.cat([state.transpose(1, 2), x], dim=1), w, x.shape[1])


@pytest.mark.parametrize("B,T", [(1, 1), (1, 3), (2, 200), (4, 2048)])
@pytest.mark.parametrize("zero_state", [True, False])
def test_shift_conv_equals_the_conv_path_fp32(B, T, zero_state):
    g = torch.Generator().manual_seed(B * T)
    x = torch.randn(B, T, C, generator=g)
    w = torch.randn(C, K, generator=g) * 0.5
    state = torch.zeros(B, C, K - 1) if zero_state else torch.randn(B, C, K - 1, generator=g)
    torch.testing.assert_close(_shift_path(state, x, w), _conv_path(state, x, w), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("B,T", [(1, 200), (4, 2048)])
def test_shift_conv_bf16_is_within_one_rounding(B, T):
    g = torch.Generator().manual_seed(T)
    x = torch.randn(B, T, C, generator=g).to(torch.bfloat16)
    w = (torch.randn(C, K, generator=g) * 0.5).to(torch.bfloat16)
    state = torch.randn(B, C, K - 1, generator=g).to(torch.bfloat16)
    got = _shift_path(state, x, w)
    ref32 = _conv_path(state.float(), x.float(), w.float())
    assert got.dtype == torch.bfloat16 and got.shape == (B, T, C)
    torch.testing.assert_close(got, _conv_path(state, x, w), rtol=1.6e-2, atol=1e-2)
    # one bf16 rounding of the fp32 result (silu after the rounding), as the conv path's bf16 output
    torch.testing.assert_close(got.float(), ref32, rtol=1.6e-2, atol=1e-2)
