# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT (CPU): the row-group helpers of the split attention prefill and its
gate. _row_group_rows takes group g's block of the sequences (rows, or the sequence axis of [H, B_seq, T_pad, D]);
_place_row_group puts a group's result in its block of zeros, so the sum over the G groups (the reduce over the
replicas) is every sequence's result once. The split runs only with the flag, more than one row group, a rank tensor
and a sequence count divisible by G. The in-model check is the token gate + CPU score (the reduce sums the same head
partials in another rank order).

Run:
    pytest test/models/qwen3_5_moe/test_prefill_attn_split.py -v
"""
import pytest
import torch
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeAttention, _place_row_group, _row_group_rows

FLAG = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT"


@pytest.mark.parametrize("G,S", [(2, 1), (4, 1), (4, 2)])
def test_groups_cover_every_row_once(G, S):
    T_pad, H = 6, 5
    x = torch.randn(G * S * T_pad, H)
    total = torch.zeros_like(x)
    for g in range(G):
        gt = torch.tensor([g])
        rows = _row_group_rows(x, gt, G)
        assert torch.equal(rows, x[g * S * T_pad:(g + 1) * S * T_pad])
        total += _place_row_group(rows * 2, gt, G)
    assert torch.equal(total, x * 2)


def test_sequence_axis_selection():
    H_pr, G, S, T_pad, D = 2, 4, 2, 3, 4
    x = torch.randn(H_pr, G * S, T_pad, D)
    for g in range(G):
        assert torch.equal(_row_group_rows(x, torch.tensor([g]), G, dim=1), x[:, g * S:(g + 1) * S])


def _attn(groups):
    at = Qwen3_5MoeAttention.__new__(Qwen3_5MoeAttention)
    nn.Module.__init__(at)
    at.num_attn_row_groups = groups
    return at


@pytest.mark.parametrize("flag,groups,seqs,has_rank,expect", [
    ("1", 4, 4, True, True), ("1", 4, 8, True, True), ("1", 4, 128, True, True),
    ("1", 4, 2, True, False),    # fewer sequences than row groups
    ("1", 4, 6, True, False),    # not divisible
    ("1", 1, 4, True, False),    # no replicas (TP <= 32 or LNC2)
    ("1", 4, 4, False, False),   # no rank tensor
    (None, 4, 4, True, False),
])
def test_split_gate(monkeypatch, flag, groups, seqs, has_rank, expect):
    if flag is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, flag)
    rank = torch.tensor([5], dtype=torch.int32) if has_rank else None
    assert _attn(groups)._prefill_attn_split(seqs, rank) is expect
