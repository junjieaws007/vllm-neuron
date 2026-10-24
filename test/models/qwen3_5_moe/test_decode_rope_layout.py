# SPDX-License-Identifier: Apache-2.0
"""Decode attention rope contract (CPU).

Qwen3_5MoeAttention.forward_decode converts the HF cos/sin tables with decode_rope_tables and
gives them to NF.attention_decode. Both paths of NF.attention_decode must then rotate Q and K
as the prefill rope (apply_rotary_pos_emb, the HF math) does:
- the attention_block_tkg kernel, modeled by nkilib core/embeddings/rope_torch._rope_single_head;
- the torch fallback, _torch_apply_rope.

Both paths take rotary_half = rotary_dim // 2 entries and pair dim i with dim i + rotary_half
(contiguous layout). Qwen3.5: head_dim 256, partial_rotary_factor 0.25 (rotary_dim 64),
interleaved MRoPE.

Run:
    VLLM_NEURON_CPU_MODE=1 pytest test/models/qwen3_5_moe/test_decode_rope_layout.py -v
"""
import pytest
import torch

from vllm_neuron.functional.attention.attention_decode import _torch_apply_rope
from vllm_neuron.model.qwen3_5_moe.model_bf16 import (
    Qwen3_5MoeRotaryEmbedding,
    apply_rotary_pos_emb,
    decode_rope_tables,
)

rope_torch = pytest.importorskip("nkilib.core.embeddings.rope_torch")


class _Cfg:
    head_dim = 256
    rope_theta = 10_000_000
    partial_rotary_factor = 0.25
    mrope_section = [11, 11, 10]


def _tables(positions):
    rot = Qwen3_5MoeRotaryEmbedding(_Cfg())
    return rot(positions, torch.device("cpu"), torch.float32)  # [T, rotary_dim] each


def _kernel_rope(x, cos_k, sin_k):
    """x [T, D]; cos_k/sin_k [rotary_half, T] (the kernel's per-batch-line layout) -> [T, D]."""
    return rope_torch._rope_single_head(x.T, cos_k, sin_k, True).T


# (B, S_decode, positions): one token, a batch of 3 rows, and a 16-token decode of one row.
CASES = [
    (1, 1, [15]),
    (3, 1, [0, 1, 78]),
    (1, 16, list(range(200, 216))),
]


@pytest.mark.parametrize("B,S,pos", CASES, ids=["b1", "b3", "s16"])
def test_decode_tables_kernel_rope_matches_prefill_rope(B, S, pos):
    """The kernel rope with the decode tables equals apply_rotary_pos_emb."""
    torch.manual_seed(42)
    cos, sin = _tables(torch.tensor(pos))
    x = torch.randn(B * S, _Cfg.head_dim)
    ref, _ = apply_rotary_pos_emb(x.unsqueeze(0), x.unsqueeze(0), cos, sin)
    ref = ref[0].view(B, S, -1)

    cos_k, sin_k = decode_rope_tables(cos, sin, B, S, torch.float32)  # [rotary_half, B, S]
    assert cos_k.shape == (cos.shape[-1] // 2, B, S)
    xb = x.view(B, S, -1)
    for b in range(B):
        out = _kernel_rope(xb[b], cos_k[:, b], sin_k[:, b])
        assert torch.allclose(out, ref[b], atol=1e-5, rtol=1e-5), (out - ref[b]).abs().max()

    # The full HF tables (the earlier forward_decode input) rotate 2 * rotary_dim dims with
    # another pairing. Use the last row: at position 0 the rotation is the identity.
    full = _kernel_rope(xb[-1], cos.view(B, S, -1)[-1].T, sin.view(B, S, -1)[-1].T)
    assert (full - ref[-1]).abs().max() > 1e-2


@pytest.mark.parametrize("B,S,pos", CASES, ids=["b1", "b3", "s16"])
def test_decode_tables_torch_fallback_matches_prefill_rope(B, S, pos):
    """The NF.attention_decode torch fallback with the decode tables equals apply_rotary_pos_emb."""
    torch.manual_seed(42)
    q_heads, kv_heads = 2, 1
    cos, sin = _tables(torch.tensor(pos))
    q = torch.randn(B, q_heads, S, _Cfg.head_dim)
    k = torch.randn(B, kv_heads, S, _Cfg.head_dim)

    # apply_rotary_pos_emb takes [..., T, D] with cos [T, rotary_dim]: one row at a time.
    q_ref, k_ref = torch.empty_like(q), torch.empty_like(k)
    cos_b, sin_b = cos.view(B, S, -1), sin.view(B, S, -1)
    for b in range(B):
        q_ref[b], k_ref[b] = apply_rotary_pos_emb(q[b], k[b], cos_b[b], sin_b[b])

    cos_k, sin_k = decode_rope_tables(cos, sin, B, S, torch.float32)
    q_out, k_out = _torch_apply_rope(q, k, cos_k, sin_k, rope_contiguous_layout=True)
    assert torch.allclose(q_out, q_ref, atol=1e-5, rtol=1e-5), (q_out - q_ref).abs().max()
    assert torch.allclose(k_out, k_ref, atol=1e-5, rtol=1e-5), (k_out - k_ref).abs().max()


def test_torch_fallback_full_rotary_matches_kernel_rope():
    """Full rotary (rotary_half == d_head // 2, as the other models pass) keeps the kernel contract."""
    torch.manual_seed(42)
    d_head, S = 128, 4
    half = d_head // 2
    cos_k = torch.randn(half, 1, S)
    sin_k = torch.randn(half, 1, S)
    q = torch.randn(1, 1, S, d_head)
    q_out, _ = _torch_apply_rope(q, q.clone(), cos_k, sin_k, rope_contiguous_layout=True)
    ref = _kernel_rope(q[0, 0], cos_k[:, 0], sin_k[:, 0])
    assert torch.allclose(q_out[0, 0], ref, atol=1e-5, rtol=1e-5), (q_out[0, 0] - ref).abs().max()
