# SPDX-License-Identifier: Apache-2.0
"""Row-group-local KV, prefill side (CPU): with the runner's tok_row_groups (each token's request's pinned decode row
group, built once per prefill step, passed only under VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV), the prefill K/V
write of rank r keeps the slots of the tokens whose request is pinned to group r // 32 and sends every other token to -1
(the null block). With per-group block pools a group-local block id names a different block on each group, so a write
of another group's token would overwrite this group's K/V. Padding tokens (-1) stay -1.

Run:
    pytest test/models/qwen3_5_moe/test_prefill_row_group_local_kv.py -v
"""
import pytest
import torch

from vllm_neuron.model.qwen3_5_moe.model_bf16 import _prefill_slots_for_row_group


@pytest.mark.parametrize("rank", [0, 31, 32, 64, 127])
def test_each_rank_keeps_its_groups_requests_only(rank):
    T_pad, groups = 3, torch.tensor([0, 2, 2, 1, 3, 0], dtype=torch.int32)
    B = groups.numel()
    slots = torch.arange(B * T_pad, dtype=torch.int64) + 100
    slots[T_pad * 2 - 1] = -1  # a padding token of sequence 1
    got = _prefill_slots_for_row_group(slots, groups.repeat_interleave(T_pad), torch.tensor([rank]), 32)
    for s in range(B):
        for t in range(T_pad):
            i = s * T_pad + t
            want = slots[i] if groups[s] == rank // 32 else -1
            assert got[i] == want, (rank, s, t)
    assert got.dtype == slots.dtype


def test_every_token_written_by_exactly_its_group():
    T_pad, groups = 4, torch.tensor([3, 1, 0, 2, 1, 1, 0, 3], dtype=torch.int32)
    slots = torch.arange(groups.numel() * T_pad, dtype=torch.int64)
    tok = groups.repeat_interleave(T_pad)
    kept = torch.stack([_prefill_slots_for_row_group(slots, tok, torch.tensor([32 * g]), 32) >= 0 for g in range(4)])
    assert torch.equal(kept.sum(0), torch.ones_like(slots))  # one group per token
    assert torch.equal(kept.float().argmax(0), groups.to(torch.int64).repeat_interleave(T_pad))


def test_padding_sequences_and_shape():
    """A padding sequence (group -1) is never written; tok_row_groups must cover slot_mapping token for token."""
    slots = torch.arange(6, dtype=torch.int64)
    tok = torch.tensor([1, 1, 1, -1, -1, -1], dtype=torch.int32)
    for g in range(4):
        got = _prefill_slots_for_row_group(slots, tok, torch.tensor([32 * g]), 32)
        assert got[3:].tolist() == [-1, -1, -1]
    with pytest.raises(AssertionError):
        _prefill_slots_for_row_group(slots, tok[:3], torch.tensor([0]), 32)
