# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF (CPU): the row-group prefill stages its TP32 final
states (Qwen3_5MoeDecoderLayer._dn_row_group_stage, at the runner's stage rows) and one deferred handoff
(Qwen3_5MoeModel.deferred_dn_handoff, PREFILL_ROW_GROUPS_DN_DEFER_CHUNKS exchanges of consecutive layers) writes the TP128
decode caches. Over two
prefill steps on 128 simulated ranks (one thread per rank, test_dn_state_handoff's simulated all_to_all):
  - the decode caches equal, bit for bit, those of today's handoff (per step and layer, inside the prefill), both layouts,
    with one exchange per layer, one for all layers, and uneven chunks;
  - unused stage rows and a request that released its slot before the flush write only the scratch slot;
  - DeferredDNHandoffStage assigns group-major stage rows, asks for a flush before an overflow, and clears on a flush;
  - dn_row_group_prefill_step is the model's row-group decision.

Run:
    pytest test/models/qwen3_5_moe/test_dn_defer_handoff.py -v
"""
import os
import sys
import threading
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_dn_state_handoff import GS, NKH, NVH, WORLD, _SimA2A  # noqa: E402

from vllm_neuron.model.qwen3_5_moe import dn_state_handoff as hd  # noqa: E402
from vllm_neuron.model.qwen3_5_moe import model_bf16  # noqa: E402
from vllm_neuron.model.qwen3_5_moe.deltanet_state_cache import DeferredDNHandoffStage  # noqa: E402

G = WORLD // GS
L, DK, DV, KC = 3, 8, 8, 3
DVH = DV // 2
N_SLOTS = 14  # 13 real + scratch
PAD = N_SLOTS - 1


def _caches(state_vk):
    return [types.SimpleNamespace(state_vk=state_vk, recurrent_state_cache=torch.zeros(N_SLOTS, 1, DK, DVH),
                                  conv_state_cache=torch.zeros(N_SLOTS, 2 * DK + DVH, KC, dtype=torch.bfloat16))
            for _ in range(L)]


def _rank_inputs(r, Sfull, conv_full, seq):
    g, j = r // GS, r % GS
    kh = j // 2
    q = conv_full[:, seq, kh * DK:(kh + 1) * DK]
    k = conv_full[:, seq, NKH * DK + kh * DK:NKH * DK + (kh + 1) * DK]
    v = conv_full[:, seq, 2 * NKH * DK + 2 * j * DV:2 * NKH * DK + (2 * j + 2) * DV]
    return Sfull[:, seq, 2 * j:2 * j + 2].contiguous(), torch.cat([q, k, v], dim=2).contiguous()


def _run_ranks(fn):
    errors = []

    def main(r):
        try:
            fn(r)
        except BaseException as e:  # noqa: BLE001
            errors.append((r, e))
            sim.barrier.abort()

    threads = [threading.Thread(target=main, args=(r,)) for r in range(WORLD)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[:2]


sim = None


# per_group 4: both steps staged, one flush; per_group 2 (DEFER_ROWS): a flush before step 1 (a group's rows are full)
@pytest.mark.parametrize("state_vk, chunks, per_group", [(False, 0, 4), (True, 0, 4), (True, 1, 4), (False, 2, 4),
                                                         (True, 0, 2), (False, 2, 2)])
def test_deferred_handoff_matches_per_layer_handoff(state_vk, chunks, per_group, monkeypatch):
    global sim
    g_ = torch.Generator().manual_seed(5)
    B = 8                      # sequences per prefill step (2 per row group)
    # step slots (step order); step 1 reuses slots 3 / 7 / 1, whose step-0 requests finished before the flush
    steps = [torch.tensor([3, 7, 1, 9, 0, 5, 12, 2]), torch.tensor([4, 11, 6, 8, 10, 3, 7, 1])]
    reused = {3, 7, 1}
    Sf = [torch.randn(L, B, NVH, DK, DV, generator=g_) for _ in steps]
    Cf = [torch.randn(L, B, 2 * NKH * DK + NVH * DV, KC, generator=g_).to(torch.bfloat16) for _ in steps]
    req = [[f"s{t}r{b}" for b in range(B)] for t in range(len(steps))]

    # reference: today's handoff, per step and layer, inside the prefill
    sim = _SimA2A()
    monkeypatch.setattr(hd, "_a2a_nki", sim)
    ref = {r: _caches(state_vk) for r in range(WORLD)}

    def ref_rank(r):
        sim.local.rank = r
        g = r // GS
        for t, slots in enumerate(steps):
            seq = slice(g * (B // G), (g + 1) * (B // G))
            fs, cs = _rank_inputs(r, Sf[t], Cf[t], seq)
            for layer in range(L):
                hd.dn_state_handoff(fs[layer:layer + 1], cs[layer:layer + 1], slots, [ref[r][layer]], group_size=GS)

    _run_ranks(ref_rank)

    # deferred: stage both steps and flush once (step 0's requests on reused slots finished before the flush), or with
    # 2 rows per group flush before step 1 (step 0's requests all live then), as the runner does (needs_flush_for)
    stage = DeferredDNHandoffStage(G, per_group=per_group, pad_slot=PAD)
    live = {}
    idx_by_step = []
    flush_after = {}  # step -> the flush's slots, run after staging that step
    for t, slots in enumerate(steps):
        assert stage.fits(B)
        if stage.needs_flush_for(B, req[t]):
            flush_after[t - 1] = torch.tensor(stage.flush_slots(lambda r: live.get(r)), dtype=torch.int32)
        idx_by_step.append(torch.tensor(stage.assign(req[t], slots.tolist()), dtype=torch.int32))
        for b in range(B):
            live[req[t][b]] = int(slots[b])
    assert len(flush_after) == {4: 0, 2: 1}[per_group]
    for b in range(B):  # step 0's requests on the reused slots finished (their slot now belongs to step 1's request)
        if int(steps[0][b]) in reused:
            live[req[0][b]] = None
    flush_after[len(steps) - 1] = torch.tensor(stage.flush_slots(lambda r: live.get(r)), dtype=torch.int32)
    assert not stage.has_pending()

    sim = _SimA2A()
    monkeypatch.setattr(hd, "_a2a_nki", sim)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_DN_HANDOFF_AG", raising=False)
    # 0: one exchange per layer; 1: all L layers in one; 2: layers [0] and [1, 2]
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_CHUNKS", str(chunks))
    got = {r: _caches(state_vk) for r in range(WORLD)}

    def defer_rank(r):
        sim.local.rank = r
        rank = torch.tensor([r], dtype=torch.int32)
        layers = []
        for layer in range(L):
            rg = types.SimpleNamespace(world_size=GS, tp_group=types.SimpleNamespace(world_size=GS),
                                       dn_stage_rec=torch.zeros(per_group + 1, 2, DK, DV),
                                       dn_stage_conv=torch.zeros(per_group + 1, 2 * DK + 2 * DV, KC,
                                                                 dtype=torch.bfloat16))
            layers.append(types.SimpleNamespace(linear_attn_rg=rg, linear_attn=got[r][layer], layer_idx=layer,
                                                tp_group=types.SimpleNamespace(world_size=WORLD)))
        g = r // GS
        for t in range(len(steps)):
            seq = slice(g * (B // G), (g + 1) * (B // G))
            fs, cs = _rank_inputs(r, Sf[t], Cf[t], seq)
            meta = {f"layers.{layer}.linear_attn": {"dn_stage_idx": idx_by_step[t]} for layer in range(L)}
            for layer in range(L):
                model_bf16.Qwen3_5MoeDecoderLayer._dn_row_group_stage(layers[layer], meta, fs[layer], cs[layer], rank)
            if t in flush_after:
                model_bf16.Qwen3_5MoeModel.deferred_dn_handoff(types.SimpleNamespace(layers=layers), flush_after[t], rank)
        n_a2a[r] = sim.local.step + 1

    n_a2a = {}
    _run_ranks(defer_rank)
    # two all_to_alls per exchange (one piece each), per flush
    assert set(n_a2a.values()) == {2 * {0: L, 1: 1, 2: 2}[chunks] * len(flush_after)}

    finished = {int(s) for s in steps[0] if int(s) in reused}
    for r in range(WORLD):
        for layer in range(L):
            a, b = ref[r][layer], got[r][layer]
            for s in range(PAD):
                # a slot reused by step 1 holds step 1's state in both; every other slot the same bytes
                assert torch.equal(a.recurrent_state_cache[s], b.recurrent_state_cache[s]), (r, layer, s)
                assert torch.equal(a.conv_state_cache[s], b.conv_state_cache[s]), (r, layer, s)
    assert finished == reused


def test_stage_bookkeeping():
    st = DeferredDNHandoffStage(groups=4, per_group=4, pad_slot=99)
    assert not st.has_pending() and not st.needs_flush_for(8)
    assert st.fits(16) and st.fits(4) and not st.fits(20) and not st.fits(6) and not st.fits(0)
    idx = st.assign([f"r{i}" for i in range(8)], list(range(8)))
    assert idx == [0, 1, 0, 1, 0, 1, 0, 1]  # group-major: 2 per group
    idx = st.assign([f"q{i}" for i in range(8)], list(range(10, 18)))
    assert idx == [2, 3, 2, 3, 2, 3, 2, 3]
    assert st.needs_flush_for(4) and not st.needs_flush_for(0)
    live = {f"r{i}": i for i in range(8)} | {f"q{i}": 10 + i for i in range(8)}
    live["r3"] = None  # finished
    live["q0"] = 42    # slot changed
    out = st.flush_slots(live.get)
    assert out == [0, 1, 99, 11,  2, 99, 12, 13,  4, 5, 14, 15,  6, 7, 16, 17]
    assert not st.has_pending()
    st.assign(["a", "b", "c", "d"], [1, 2, 3, 4])
    assert st.flush_slots(lambda r: {"a": 1, "b": 2, "c": 3, "d": 4}[r]) == [1, 99, 99, 99, 2, 99, 99, 99,
                                                                             3, 99, 99, 99, 4, 99, 99, 99]


@pytest.mark.parametrize("rows, seqs, want", [(4096, 128, True), (8192, 128, True), (4096, 126, False),
                                              (1024, 128, False), (16384, 8, True)])
def test_row_group_step_decision(monkeypatch, rows, seqs, want):
    monkeypatch.setattr(model_bf16, "_BF16_CHECKPOINT", True)
    for k, v in {"VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_MIN_ROWS": "4096",
                 "VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP_MIN_ROWS": "2048",
                 "VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR": "1"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE", raising=False)
    assert model_bf16.dn_row_group_prefill_step(rows, seqs, WORLD, GS) is want
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE", "1")
    assert not model_bf16.dn_row_group_prefill_step(rows, seqs, WORLD, GS)


def test_stage_reprep_is_idempotent():
    """Async scheduling can prepare one step twice (PerfPrime vllm-neuron-async-reprep-runs-prepare-twice): the second
    assign returns the same rows and stages nothing new; a step that overlaps staged requests only partly is refused."""
    st = DeferredDNHandoffStage(groups=4, per_group=4, pad_slot=99)
    reqs, slots = [f"r{i}" for i in range(8)], list(range(8))
    first = st.assign(reqs, slots)
    assert not st.needs_flush_for(8, reqs)
    assert st.assign(reqs, slots) == first
    assert sum(len(p) for p in st.pending) == 8
    with pytest.raises(AssertionError):
        st.assign(reqs[:4] + [f"n{i}" for i in range(4)], slots)


@pytest.mark.parametrize("rows, want", [(None, 32), ("0", 32), ("8", 8), ("100", 32)])
def test_stage_rows_flag(monkeypatch, rows, want):
    """PREFILL_ROW_GROUPS_DN_DEFER_ROWS caps the stage rows per row group (default: every slot, ceil(128 / 4))."""
    from vllm_neuron.model.qwen3_5_moe.deltanet_state_cache import alloc_dn_stage

    if rows is None:
        monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_ROWS", raising=False)
    else:
        monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_ROWS", rows)
    rg = types.SimpleNamespace(world_size=GS, num_v_heads_per_rank=2, head_k_dim=DK, head_v_dim=DV,
                               conv_dim_per_rank=2 * DK + 2 * DV, conv_kernel_size=KC + 1)
    la = types.SimpleNamespace(conv_state_cache=torch.zeros(1, dtype=torch.bfloat16))
    layer = types.SimpleNamespace(linear_attn_rg=rg, linear_attn=la, tp_group=types.SimpleNamespace(world_size=WORLD))
    model = types.SimpleNamespace(model=types.SimpleNamespace(layers=[layer, types.SimpleNamespace()]))
    assert alloc_dn_stage(model, 129, "cpu") == (G, want)
    assert rg.dn_stage_rec.shape == (want + 1, 2, DK, DV) and rg.dn_stage_conv.shape == (want + 1, 2 * DK + 2 * DV, KC)
