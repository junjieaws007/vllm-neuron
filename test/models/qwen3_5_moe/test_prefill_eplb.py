# SPDX-License-Identifier: Apache-2.0
"""Static EPLB for the bf16 prefill MoE (eplb_static.py, VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MAP), CPU:
- eplb_place (vLLM's policy) and eplb_place_keep (the bf16 placement: each rank keeps its contiguous experts as its first
  slots, the extra slots take replicas of the hottest experts, preferably on ranks without that expert): slot counts,
  every expert placed, replicas where the load is, the predicted max load per rank drops;
- rank_tables + local_affinities: summed over every rank's slots the local affinities give back the global ones exactly,
  and each routed (token, expert) pair lands on exactly one replica (also for the keep placement);
- pad_even, the precomputed replica mask;
- load_map: a partial map (null layers keep the contiguous placement); the shipped bf16 map is valid (5 replica layers);
- the model side: the EPLB weight loaders build [slots, ...] tensors equal to the contiguous loaders' experts followed by
  the replicas' experts, bind_eplb_views makes the [num_local_experts, ...] parameters views of the same storage, and
  the row gate.

Run:
    pytest test/models/qwen3_5_moe/test_prefill_eplb.py -v
"""
import json
import os

import pytest
import torch
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.eplb_static import (eplb_place, eplb_place_keep, load_map, local_affinities, pad_even,
                                                         rank_tables, replica_mask)

R, E, RED = 16, 64, 16  # small: 4 experts per rank + 1 slot


def _counts(seed=0):
    g = torch.Generator().manual_seed(seed)
    c = (torch.rand(E, generator=g) * 100).tolist()
    c[7] = 5000.0   # a generalist expert
    c[33] = 1500.0
    return c


def _routing(T, seed=1):
    g = torch.Generator().manual_seed(seed)
    w, idx = torch.topk(torch.softmax(torch.randn(T, E, generator=g), -1), 4, dim=-1)
    return torch.zeros(T, E).scatter(1, idx, w / w.sum(-1, keepdim=True)).to(torch.bfloat16).float()


def _max_load(slots, counts, S):
    reps = {e: slots.count(e) for e in set(slots) if e >= 0}
    return max(sum(counts[e] / reps[e] for e in slots[r * S:(r + 1) * S] if e >= 0) for r in range(R))


def test_place_slots_and_replicas():
    counts = _counts()
    slots = eplb_place(counts, R, RED)
    S = (E + RED) // R
    assert len(slots) == R * S and set(slots) == set(range(E))
    reps = {e: slots.count(e) for e in range(E)}
    assert reps[7] > reps[33] > 1 and sum(reps.values()) == E + RED
    assert _max_load(slots, counts, S) < _max_load(list(range(E)), counts, E // R) / 3


def test_place_keep_contiguous():
    counts = _counts()
    slots = eplb_place_keep(counts, R, RED)
    own, S = E // R, (E + RED) // R
    assert len(slots) == R * S and set(slots) == set(range(E))
    for r in range(R):
        assert slots[r * S:r * S + own] == list(range(r * own, (r + 1) * own)), "contiguous experts first"
    reps = {e: slots.count(e) for e in range(E)}
    assert reps[7] > reps[33] > 1 and sum(reps.values()) == E + RED
    assert _max_load(slots, counts, S) < _max_load(list(range(E)), counts, own) / 3


@pytest.mark.parametrize("keep,T,padded", [(False, 256, False), (False, 1000, True), (True, 256, False), (True, 1000, False)])
def test_local_affinities_cover_each_pair_once(keep, T, padded):
    slots = (eplb_place_keep if keep else eplb_place)(_counts(), R, RED)
    if padded:
        slots = pad_even(slots, R)
    S = len(slots) // R
    aff = _routing(T)
    total = torch.zeros_like(aff)
    hits = torch.zeros_like(aff)
    for r in range(R):
        ids, onehot, rep_idx, n_rep = rank_tables(slots, r, S, E)
        loc = local_affinities(aff, onehot, rep_idx, n_rep)
        assert loc.shape == (T, S)
        for j, e in enumerate(slots[r * S:(r + 1) * S]):
            if e < 0:
                assert not loc[:, j].any() and onehot[:, j].sum() == 0 and n_rep[j] == 1, "empty slot"
                continue
            assert ids[j] == e
            total[:, e] += loc[:, j]
            hits[:, e] += (loc[:, j] != 0).float()
    assert torch.equal(total, aff)
    assert torch.equal(hits, (aff != 0).float())


def test_pad_even():
    slots = eplb_place(_counts(), R, RED)  # 5 per rank
    p = pad_even(slots, R)
    assert len(p) == R * 6 and all(p[r * 6 + 5] == -1 for r in range(R))
    assert [e for e in p if e >= 0] == slots
    assert pad_even(p, R) == p


@pytest.mark.parametrize("T", [1, 8192, 16384, 40])
def test_precomputed_replica_mask_equals_the_remainder_form(T):
    """local_affinities with replica_mask's rows (the model's buffer) equals the per-call remainder mask; T beyond the
    buffer falls back to computing it."""
    g = torch.Generator().manual_seed(T)
    counts = [int(c) for c in torch.randint(1, 1000, (E,), generator=g)]
    slots = eplb_place_keep(counts, R, RED)
    S = len(slots) // R
    aff = torch.rand(T, E, generator=g)
    for r in range(R):
        ids, onehot, rep_idx, n_rep = rank_tables(slots, r, S, E)
        ref = local_affinities(aff, onehot, rep_idx, n_rep)
        assert torch.equal(local_affinities(aff, onehot, rep_idx, n_rep, mine=replica_mask(rep_idx, n_rep)), ref)
        assert torch.equal(local_affinities(aff, onehot, rep_idx, n_rep, mine=replica_mask(rep_idx, n_rep, t_max=8)), ref)


def test_partial_map_loads(tmp_path):
    slots = eplb_place_keep(_counts(), R, RED)
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"num_ranks": R, "num_experts": E, "slots_per_rank": 5, "layers": [None, slots, None]}))
    m = load_map(str(p))
    assert m["layers"][0] is None and m["layers"][1] == slots
    bad = [e if e != 63 else 0 for e in slots]  # expert 63 loses its slots
    p.write_text(json.dumps({"num_ranks": R, "num_experts": E, "slots_per_rank": 5, "layers": [bad]}))
    with pytest.raises(AssertionError):
        load_map(str(p))


@pytest.mark.parametrize("name,layers", [
    ("qwen3_5_397b_a17b_bf16_keep5_calib_long_r128.json", [0, 26, 38, 56, 59]),
    ("qwen3_5_397b_a17b_bf16_keep8_calib_long_r128.json", [0, 26, 38, 39, 47, 49, 56, 59]),
])
def test_shipped_bf16_map_is_valid(name, layers):
    path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "vllm_neuron", "model", "qwen3_5_moe", "eplb_maps", name)
    m = load_map(path)
    assert (m["num_ranks"], m["num_experts"], m["slots_per_rank"], len(m["layers"])) == (128, 512, 5, 60)
    covered = [l for l, s in enumerate(m["layers"]) if s is not None]
    assert covered == layers
    for l in covered:
        s = m["layers"][l]
        assert all(s[r * 5:r * 5 + 4] == list(range(4 * r, 4 * r + 4)) for r in range(128)), "contiguous experts first"
        assert all(len(set(s[r * 5:(r + 1) * 5])) == 5 for r in range(128)), "a replica on a rank without that expert"


H, I = 8, 6  # tiny expert shapes for the loader test


def _experts_standin(slots, rank):
    """Qwen3_5MoeExperts with only what the EPLB loaders and bind_eplb_views read (the real __init__ needs a process group)."""
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeExperts

    ex = Qwen3_5MoeExperts.__new__(Qwen3_5MoeExperts)
    nn.Module.__init__(ex)
    S = len(slots) // R
    ex.eplb_slots, ex.eplb_layer_slots, ex.ep_rank, ex.total_num_experts = S, slots, rank, E
    ex.num_local_experts, ex.intermediate_size_per_rank, ex.tp_degree, ex.hidden_size = E // R, I, 1, H
    ex.eplb_gate_up_weight = nn.Parameter(torch.empty(S, H, 2 * I), requires_grad=False)
    ex.eplb_down_weight = nn.Parameter(torch.empty(S, I, H), requires_grad=False)
    ex.gate_up_proj_weight = nn.Parameter(torch.empty(E // R, H, 2 * I, device="meta"), requires_grad=False)
    ex.down_proj_weight = nn.Parameter(torch.empty(E // R, I, H, device="meta"), requires_grad=False)
    for name, shape, dt in (("eplb_onehot", (E, S), torch.float32), ("eplb_rep_idx", (S,), torch.int32),
                            ("eplb_n_rep", (S,), torch.int32), ("eplb_mine", (16384, S), torch.bfloat16)):
        setattr(ex, name, nn.Parameter(torch.empty(shape, dtype=dt), requires_grad=False))
    return ex


@pytest.mark.parametrize("rank", [0, 1, 9])
def test_eplb_loaders_and_views(rank):
    from vllm_neuron.model.qwen3_5_moe.weight_loaders_bf16 import expert_down_weight_loader, expert_gate_up_weight_loader
    from vllm_neuron.utils.weight_loader import get_weight_loader

    slots = eplb_place_keep(_counts(), R, RED)
    ex = _experts_standin(slots, rank)
    with torch.device("meta"):  # as the model is built: the tables must still be real tensors
        ex._setup_eplb_weight_loaders()
    g = torch.Generator().manual_seed(rank)
    ckpt_gu, ckpt_d = torch.randn(E, 2 * I, H, generator=g), torch.randn(E, H, I, generator=g)  # fused checkpoint layouts
    gu = get_weight_loader(ex.eplb_gate_up_weight).load([ckpt_gu], rank)
    dn = get_weight_loader(ex.eplb_down_weight).load([ckpt_d], rank)
    ids = slots[rank * 5:(rank + 1) * 5]
    for j, e in enumerate(ids):  # each slot = the contiguous loader's tensor for its expert
        ref_gu = expert_gate_up_weight_loader(num_experts=1, shard_size=2 * I, num_shards=1, fused=True,
                                              ep_start=e, ep_end=e + 1).load([ckpt_gu], rank)[0]
        ref_d = expert_down_weight_loader(num_experts=1, shard_size=I, num_shards=1, fused=True,
                                          ep_start=e, ep_end=e + 1).load([ckpt_d], rank)[0]
        assert torch.equal(gu[j], ref_gu) and torch.equal(dn[j], ref_d)
    own = expert_gate_up_weight_loader(num_experts=4, shard_size=2 * I, num_shards=1, fused=True,
                                       ep_start=4 * rank, ep_end=4 * rank + 4).load([ckpt_gu], rank)
    assert torch.equal(gu[:4], own), "first slots = the decode experts"
    _, onehot, rep_idx, n_rep = rank_tables(slots, rank, 5, E)
    assert torch.equal(get_weight_loader(ex.eplb_onehot).load([ckpt_gu], rank), onehot)
    assert torch.equal(get_weight_loader(ex.eplb_mine).load([ckpt_gu], rank), replica_mask(rep_idx, n_rep))
    for name in ("eplb_onehot", "eplb_rep_idx", "eplb_n_rep", "eplb_mine"):
        assert get_weight_loader(getattr(ex, name)).load([ckpt_gu], rank).device.type == "cpu", name
    # load_state_dict(assign=True) as load_weights does, then the views
    ex.load_state_dict({"eplb_gate_up_weight": gu, "eplb_down_weight": dn}, strict=False, assign=True)
    ex.bind_eplb_views()
    assert ex.gate_up_proj_weight.shape == (4, H, 2 * I) and torch.equal(ex.gate_up_proj_weight, own)
    assert ex.gate_up_proj_weight.data_ptr() == ex.eplb_gate_up_weight.data_ptr(), "a view, no second copy"
    assert ex.down_proj_weight.data_ptr() == ex.eplb_down_weight.data_ptr()
    assert all(p.device.type != "meta" for p in ex.parameters())


@pytest.mark.parametrize("rows,min_rows,slots,expect", [
    (16384, None, 5, True), (8192, None, 5, True), (2176, None, 5, False), (2176, "2048", 5, True), (16384, None, 0, False)])
def test_eplb_row_gate(monkeypatch, rows, min_rows, slots, expect):
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeExperts

    if min_rows is None:
        monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_ROWS", raising=False)
    else:
        monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_ROWS", min_rows)
    ex = Qwen3_5MoeExperts.__new__(Qwen3_5MoeExperts)
    ex.eplb_slots = slots
    assert ex._prefill_use_eplb(rows) is expect


@pytest.mark.parametrize("lnc,E,expect", [(1, 5, True), (1, 4, True), (2, 5, False), (2, 4, True)])
def test_find_nonzero_kernel_flow_takes_odd_experts_at_lnc1(monkeypatch, lnc, E, expect):
    """The kernel-flow check needs E divisible by the logical NC config (the kernel splits the columns over its
    programs), not by 2: at LNC1 a 5-expert static EPLB layer takes the kernel flow."""
    import vllm_neuron.functional.moe.moe_blockwise as mb

    monkeypatch.setattr(mb, "can_run_kernel", lambda t: True)
    monkeypatch.setattr(mb, "get_logical_nc_config", lambda: lnc)
    assert mb._can_use_find_nonzero_indices_kernel(T=16384, E=E, chunk_size=16384, tensor=torch.zeros(1)) is expect

