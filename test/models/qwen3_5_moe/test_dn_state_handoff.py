# SPDX-License-Identifier: Apache-2.0
"""dn_state_handoff (CPU): the row-group prefill's TP32 final DeltaNet states / conv states, packed per prefill rank,
moved by the exchange's two all_to_alls (simulated: one thread per rank, a barrier per collective, each rank's
replica-group cell) and unpacked on every decode rank, land where the TP128 decode path reads them: rank r's
recurrent_state_cache holds v head r // 2's Dv half r % 2 (read back through Qwen3_5MoeGatedDeltaNet._rec_from_cache,
both layouts) and its conv_state_cache the q / k channels of k head r // 8 plus those v columns, at the step's slots.

Run:
    pytest test/models/qwen3_5_moe/test_dn_state_handoff.py -v
"""
import threading
import types

import pytest
import torch

from vllm_neuron.model.qwen3_5_moe import dn_state_handoff as hd

WORLD, GS, NKH, NVH = 128, 32, 16, 64  # Qwen3.5-397B: 16 k heads, 64 v heads; TP128 decode, 4 x TP32 prefill groups


def _rec_from_cache(state, state_vk):
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet

    return Qwen3_5MoeGatedDeltaNet._rec_from_cache(types.SimpleNamespace(state_vk=state_vk), state)


class _SimA2A:
    """all_to_all across WORLD threads: block i of x to member i of the caller's cell, block k of the result from
    member k (as ncc.all_to_all with collective_dim 0)."""

    def __init__(self):
        self.local = threading.local()
        self.board = {}
        self.barrier = threading.Barrier(WORLD)

    def __call__(self, x, cells):
        r = self.local.rank
        step = self.local.step = getattr(self.local, "step", -1) + 1
        cell = next(c for c in cells if r in c)
        assert sorted(sum(map(list, cells), [])) == list(range(WORLD)), "cells must partition the ranks"
        assert x.shape[0] == len(cell)
        self.board[step, r] = x.clone()
        self.barrier.wait()
        out = torch.stack([self.board[step, src][cell.index(r)] for src in cell])
        self.barrier.wait()
        return out


@pytest.mark.parametrize("src_vk", [False, True])  # the producer's layout: HF S, or S^T bytes (its DN_STATE_VK)
@pytest.mark.parametrize("max_bytes", [None, 1000])  # one exchange; pieces of <= 1000 bytes (padded tail)
@pytest.mark.parametrize("state_vk", [False, True])
def test_dn_state_handoff_lands_where_decode_reads(state_vk, max_bytes, src_vk, monkeypatch):
    g_ = torch.Generator().manual_seed(3)
    L, B, dk, dv, kc = 3, 8, 8, 8, 3  # small head dims; the routing doesn't depend on them
    bg, dvh = B // 4, dv // 2
    S = torch.randn(L, B, NVH, dk, dv, generator=g_)
    conv_full = torch.randn(L, B, 2 * NKH * dk + NVH * dv, kc, generator=g_).to(torch.bfloat16)
    n_slots = 13
    slots = torch.randperm(n_slots, generator=g_)[:B]  # the step's slots, step order
    sim = _SimA2A()
    monkeypatch.setattr(hd, "_a2a_nki", sim)
    if max_bytes is not None:
        monkeypatch.setattr(hd, "MAX_A2A_BYTES", max_bytes)
    targets, errors = {}, []

    def rank_main(r):
        try:
            sim.local.rank = r
            g, j = r // GS, r % GS  # prefill rank (g, j) at TP32 holds v heads 2 j, 2 j + 1 of group g's sequences
            seq = slice(g * bg, (g + 1) * bg)
            kh = j // 2
            q = conv_full[:, seq, kh * dk:(kh + 1) * dk]
            k = conv_full[:, seq, NKH * dk + kh * dk:NKH * dk + (kh + 1) * dk]
            v = conv_full[:, seq, 2 * NKH * dk + 2 * j * dv:2 * NKH * dk + (2 * j + 2) * dv]
            targets[r] = [types.SimpleNamespace(
                state_vk=state_vk, recurrent_state_cache=torch.zeros(n_slots, 1, dk, dvh),
                conv_state_cache=torch.zeros(n_slots, 2 * dk + dvh, kc, dtype=torch.bfloat16)) for _ in range(L)]
            fs = S[:, seq, 2 * j:2 * j + 2]
            if src_vk:  # the producer hands over S^T bytes in the declared [Dk, Dv] shape
                fs = fs.transpose(-1, -2).contiguous().reshape(fs.shape)
            hd.dn_state_handoff(fs, torch.cat([q, k, v], dim=2), slots, targets[r], group_size=GS,
                                final_states_vk=src_vk)
        except BaseException as e:  # noqa: BLE001
            errors.append((r, e))
            sim.barrier.abort()

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(WORLD)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[:2]
    others = torch.ones(n_slots, dtype=torch.bool)
    others[slots] = False
    for r in range(WORLD):
        h, d, kh = r // 2, r % 2, r // 8
        for layer, tg in enumerate(targets[r]):
            got_rec = _rec_from_cache(tg.recurrent_state_cache[slots], state_vk)  # [B, 1, Dk, Dv/2], HF layout
            assert torch.equal(got_rec[:, 0], S[layer, :, h, :, d * dvh:(d + 1) * dvh]), (r, layer)
            want_conv = torch.cat([conv_full[layer, :, kh * dk:(kh + 1) * dk],
                                   conv_full[layer, :, NKH * dk + kh * dk:NKH * dk + (kh + 1) * dk],
                                   conv_full[layer, :, 2 * NKH * dk + r * dvh:2 * NKH * dk + (r + 1) * dvh]], dim=1)
            assert torch.equal(tg.conv_state_cache[slots], want_conv), (r, layer)
            assert not tg.recurrent_state_cache[others].any(), "a slot outside the step was written"
            assert not tg.conv_state_cache[others].any(), "a slot outside the step was written"


@pytest.mark.parametrize("n", [32, 128])
def test_ag_a2a_is_the_all_to_all(n):
    """make_ag_a2a (VLLM_NEURON_BACKEND_QWEN35_DN_HANDOFF_AG, trn2): all_gather + the rank tensor's slice gives every
    member k block k of every member's x, the all_to_all that dn_state_exchange's NKI kernel does (row groups: k is the TP
    rank % 32)."""
    from vllm_neuron.model.qwen3_5_moe.dn_state_handoff import ROW_GROUPS, WORLD_GROUP, make_ag_a2a

    cells = ROW_GROUPS if n == 32 else WORLD_GROUP
    xs = [torch.randn(n, 7, generator=torch.Generator().manual_seed(m)) for m in range(n)]

    class _Group:
        world_size = n

        def all_gather(self, x, dim=0):  # every member's x in member order (the same on each member)
            return torch.cat(xs, dim=0)

    for k in (0, 1, n // 2 + 3, n - 1):
        tp_rank = torch.tensor([k + (64 if n == 32 else 0)], dtype=torch.int32)  # a row-group rank in group 2
        got = make_ag_a2a(_Group(), _Group(), tp_rank)(xs[k], cells)
        assert torch.equal(got, torch.stack([xs[m][k] for m in range(n)]))
