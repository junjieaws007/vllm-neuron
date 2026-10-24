# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Qwen3.5 MoE attention KV cache write.

Qwen3_5MoeAttention._write_kv_cache is the KV write of both the prefill path and
the decode path. The runner pads slot_mapping with PAD_SLOT_ID (-1). The write
must send a pad slot to the null block (block 0). A raw ``-1 // block_size``
gives block -1, so the write goes to the last block of the cache, which can
hold the KV of a live sequence. Pure CPU tests. No Neuron device is necessary.

Run:
    pytest test/vllm_neuron/model/test_qwen3_5_moe_kv_write.py -v
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeAttention

PAD_SLOT_ID = -1
NULL_BLOCK = 0


def _make_attention(num_blocks: int, nkh: int, block_size: int, head_dim: int):
    """Make an attention module with only the state that the KV write uses."""
    attn = Qwen3_5MoeAttention.__new__(Qwen3_5MoeAttention)
    nn.Module.__init__(attn)
    attn.head_dim = head_dim
    attn.k_cache = torch.randn(num_blocks, nkh, block_size, head_dim).to(torch.bfloat16)
    attn.v_cache = torch.randn(num_blocks, nkh, block_size, head_dim).to(torch.bfloat16)
    return attn


def _raw_write(k_cache, v_cache, k_flat, v_flat, slot_mapping, block_size, nkh):
    """Old write: raw // and % on the slot, with the index layout of the model."""
    blocks = (slot_mapping // block_size).repeat(nkh)
    positions = (slot_mapping % block_size).repeat(nkh)
    heads = torch.arange(nkh, dtype=torch.long).repeat_interleave(slot_mapping.shape[0])
    k_cache.index_put_((blocks, heads, positions), k_flat.to(k_cache.dtype))
    v_cache.index_put_((blocks, heads, positions), v_flat.to(v_cache.dtype))


@pytest.mark.parametrize(
    "slots",
    [
        # Prefill of one sequence in block 1, padded to 8 tokens.
        [128, 129, 130, 131, 132, PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID],
        # Decode batch of 4 with 2 inactive rows.
        [130, PAD_SLOT_ID, 3 * 128 + 5, PAD_SLOT_ID],
        # Decode batch with no pad rows.
        [129, 2 * 128 + 127, 3 * 128],
    ],
    ids=["prefill_pad", "decode_pad", "decode_no_pad"],
)
@pytest.mark.parametrize("nkh", [1, 2])
def test_write_kv_cache_matches_raw_write_on_valid_slots(slots, nkh):
    """Valid slots get the same values as the old write. Pad slots go to the null block."""
    torch.manual_seed(42)
    num_blocks, block_size, head_dim = 4, 128, 8
    slot_mapping = torch.tensor(slots, dtype=torch.long)
    num_tokens = slot_mapping.shape[0]
    k_flat = torch.randn(nkh * num_tokens, head_dim)
    v_flat = torch.randn(nkh * num_tokens, head_dim)

    attn = _make_attention(num_blocks, nkh, block_size, head_dim)
    k_before, v_before = attn.k_cache.clone(), attn.v_cache.clone()
    attn._write_kv_cache(k_flat, v_flat, slot_mapping, block_size, nkh)

    # Expected: the old write with only the valid slots.
    valid = slot_mapping >= 0
    valid_rows = valid.repeat(nkh)
    k_ref, v_ref = k_before.clone(), v_before.clone()
    _raw_write(k_ref, v_ref, k_flat[valid_rows], v_flat[valid_rows], slot_mapping[valid], block_size, nkh)

    # The null block holds no live KV, so compare every other block exactly.
    assert torch.equal(attn.k_cache[1:], k_ref[1:])
    assert torch.equal(attn.v_cache[1:], v_ref[1:])
    # A pad slot changes block 0 position 0 only.
    assert torch.equal(attn.k_cache[NULL_BLOCK, :, 1:], k_before[NULL_BLOCK, :, 1:])
    assert torch.equal(attn.v_cache[NULL_BLOCK, :, 1:], v_before[NULL_BLOCK, :, 1:])
    if bool(valid.all()):
        assert torch.equal(attn.k_cache, k_ref)
        assert torch.equal(attn.v_cache, v_ref)


def test_pad_slot_keeps_last_block_unchanged():
    """A pad slot must not write the last block. The old write changes position block_size - 1."""
    torch.manual_seed(42)
    num_blocks, nkh, block_size, head_dim = 4, 1, 128, 8
    slot_mapping = torch.tensor([130, PAD_SLOT_ID], dtype=torch.long)
    k_flat = torch.randn(nkh * 2, head_dim)
    v_flat = torch.randn(nkh * 2, head_dim)

    attn = _make_attention(num_blocks, nkh, block_size, head_dim)
    last_k, last_v = attn.k_cache[-1].clone(), attn.v_cache[-1].clone()
    k_raw, v_raw = attn.k_cache.clone(), attn.v_cache.clone()

    attn._write_kv_cache(k_flat, v_flat, slot_mapping, block_size, nkh)
    assert torch.equal(attn.k_cache[-1], last_k)
    assert torch.equal(attn.v_cache[-1], last_v)

    # The old write is the defect: it changes the last block at position 127.
    _raw_write(k_raw, v_raw, k_flat, v_flat, slot_mapping, block_size, nkh)
    assert not torch.equal(k_raw[-1, :, block_size - 1], last_k[:, block_size - 1])
