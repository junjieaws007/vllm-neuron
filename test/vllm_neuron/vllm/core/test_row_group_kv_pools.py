# SPDX-License-Identifier: Apache-2.0
"""Per-group KV block pools (VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS), CPU, over vLLM's own KVCacheManager:
RowGroupBlockPool splits the N blocks into 4 ranges of M = N // 4 (local block 0 of each reserved), RowGroupKVPools
gives a request the least-loaded group with a free row and the blocks at its first allocation and keeps it through
growth and preemption, frees go back to each block's own group, and the runner's group-local ids (row_group_rows) pin
the decode row in the scheduler's group.

Run:
    pytest test/vllm_neuron/vllm/core/test_row_group_kv_pools.py -v
"""
import random

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.request import Request

from vllm_neuron.vllm.core.row_group_kv_pools import RowGroupBlockPool, RowGroupKVPools
from vllm_neuron.vllm.worker.row_group_rows import RowGroupRows, group_of_block_ids, to_group_local

BS = 16  # tokens per block
G = 4


def _manager(num_blocks, max_model_len=64 * BS, enable_caching=False):
    spec = FullAttentionSpec(block_size=BS, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    config = KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[],
                           kv_cache_groups=[KVCacheGroupSpec(layer_names=["layers.3.self_attn"], kv_cache_spec=spec)])
    return KVCacheManager(config, max_model_len=max_model_len, scheduler_block_size=BS, hash_block_size=BS,
                          enable_caching=enable_caching)


def _request(rid, prompt_len):
    return Request(rid, list(range(prompt_len)), SamplingParams(max_tokens=64), None)


def _prefill(pools_mgr, req):
    """The prefill step's allocation (all prompt tokens), then the request's tokens count as computed."""
    blocks = pools_mgr.allocate_slots(req, req.num_prompt_tokens)
    if blocks is not None:
        req.num_computed_tokens = req.num_prompt_tokens
    return blocks


def _ids(mgr, rid):
    return mgr.get_block_ids(rid)


def test_split_keeps_local_block_zero_of_every_group_out():
    mgr = _manager(4 * 10 + 3)  # 3 blocks past 4 * M are never used
    null = mgr.block_pool.null_block
    pools = RowGroupKVPools(mgr, G, rows_per_group=8)
    pool = mgr.block_pool
    assert isinstance(pool, RowGroupBlockPool) and pool is pools.pool and pool.null_block is null
    assert pool.blocks_per_group == 10 and pool.get_num_free_blocks() == 4 * 9
    for g in range(G):
        with pool.in_group(g):
            assert pool.get_num_free_blocks() == 9
            got = pool.get_new_blocks(9)
            assert sorted(b.block_id for b in got) == list(range(10 * g + 1, 10 * g + 10))
            with pytest.raises(ValueError):
                pool.get_new_blocks(1)
    with pytest.raises(AssertionError, match="outside in_group"):
        pool.get_new_blocks(1)


def test_needs_prefix_caching_off():
    with pytest.raises(AssertionError, match="prefix caching off"):
        RowGroupKVPools(_manager(40, enable_caching=True), G, rows_per_group=8)


def test_least_loaded_group_and_blocks_stay_in_it():
    mgr = _manager(4 * 32)
    pools = RowGroupKVPools(mgr, G, rows_per_group=8)
    reqs = [_request(f"r{i}", 3 * BS + 5) for i in range(8)]  # 4 blocks each
    for r in reqs:
        assert _prefill(mgr, r) is not None
    assert [pools.group_of[r.request_id] for r in reqs] == [0, 1, 2, 3, 0, 1, 2, 3]
    for r in reqs:
        g = pools.group_of[r.request_id]
        assert group_of_block_ids(_ids(mgr, r.request_id), 32) == g
    # decode growth: the new blocks come from the same group
    for step in range(2 * BS):
        for r in reqs:
            assert mgr.allocate_slots(r, 1) is not None
            r.num_computed_tokens += 1
    for r in reqs:
        assert len(_ids(mgr, r.request_id)[0]) == 6
        assert group_of_block_ids(_ids(mgr, r.request_id), 32) == pools.group_of[r.request_id]
    with mgr.block_pool.in_group(0):
        assert mgr.block_pool.get_num_free_blocks() == 31 - 2 * 6


def test_group_kept_through_preemption_released_at_finish():
    mgr = _manager(4 * 16)
    pools = RowGroupKVPools(mgr, G, rows_per_group=8)
    a, b, c = (_request(x, 2 * BS) for x in "abc")
    for r in (a, b, c):
        _prefill(mgr, r)
    assert pools.load() == [1, 1, 1, 0]
    # preemption frees the blocks (outside any group context) but keeps the group
    mgr.free(b)
    b.num_computed_tokens = 0
    with mgr.block_pool.in_group(1):
        assert mgr.block_pool.get_num_free_blocks() == 15
    d = _request("d", 2 * BS)
    _prefill(mgr, d)
    assert pools.group_of["d"] == 3
    e = _request("e", 2 * BS)
    _prefill(mgr, e)
    assert pools.group_of["e"] == 0  # group 1 still counts b
    _prefill(mgr, b)  # resumed: back in group 1
    assert pools.group_of["b"] == 1 and group_of_block_ids(_ids(mgr, "b"), 16) == 1
    # finish: the scheduler frees the blocks and releases the group
    mgr.free(c)
    pools.release("c")
    f = _request("f", 2 * BS)
    _prefill(mgr, f)
    assert pools.group_of["f"] == 2


def test_falls_to_the_next_group_when_the_blocks_do_not_fit():
    mgr = _manager(4 * 8)  # 7 usable blocks per group
    pools = RowGroupKVPools(mgr, G, rows_per_group=8)
    big = [_request(f"big{g}", 5 * BS) for g in range(G)]  # 5 blocks: one per group
    for r in big:
        _prefill(mgr, r)
    assert [pools.group_of[r.request_id] for r in big] == [0, 1, 2, 3]
    # every group has 2 blocks left: a 3-block request fits nowhere and gets no group
    assert _prefill(mgr, _request("x", 3 * BS)) is None and "x" not in pools.group_of
    mgr.free(big[2])  # group 2 frees up (its request still counts until it finishes)
    y = _request("y", 3 * BS)
    assert _prefill(mgr, y) is not None and pools.group_of["y"] == 2


def test_rows_per_group_caps_admission():
    mgr = _manager(4 * 64)
    pools = RowGroupKVPools(mgr, G, rows_per_group=2)
    for i in range(8):
        assert _prefill(mgr, _request(f"r{i}", BS)) is not None
    assert pools.load() == [2, 2, 2, 2]
    assert _prefill(mgr, _request("r8", BS)) is None  # blocks free, but no decode row
    pools.release("r5")
    assert _prefill(mgr, _request("r9", BS)) is not None and pools.group_of["r9"] == 1


@pytest.mark.parametrize("seed", range(3))
def test_random_admit_grow_preempt_finish_keeps_every_request_in_its_pool(seed):
    """Random traffic through the real KVCacheManager. Each step's scheduler block ids go through the runner's
    conversion (group_of_block_ids, RowGroupRows.assign(group=...), to_group_local): the worker pins every request in
    the scheduler's group, and the local ids it hands the rank's KV cache of M blocks are a request's own, never local
    block 0, and never shared between two live requests of a group."""
    rng = random.Random(seed)
    M, rows_per_group = 24, 4
    mgr = _manager(G * M, max_model_len=12 * BS)
    pools = RowGroupKVPools(mgr, G, rows_per_group)
    worker_rows = RowGroupRows(G * rows_per_group, G)
    worker_ids: dict[str, list[int]] = {}  # each request's group-local block ids, as the worker's block table holds
    running, preempted, n = [], [], 0
    for _ in range(600):
        op = rng.random()
        if op < 0.3:  # admission (resume a preempted request first, like vLLM's FCFS waiting queue)
            resumed = bool(preempted)
            req = preempted.pop(0) if resumed else _request(f"q{n}", rng.randint(1, 4 * BS))
            n += 0 if resumed else 1
            if _prefill(mgr, req) is None:
                if resumed:
                    preempted.insert(0, req)
                continue
            ids = _ids(mgr, req.request_id)
            g = group_of_block_ids(ids, M)
            assert g == pools.group_of[req.request_id]
            row = worker_rows.assign(req.request_id, group=g)
            assert worker_rows.group_of_row(row) == g
            worker_ids[req.request_id] = to_group_local(ids, g, M)[0]
            running.append(req)
        elif op < 0.8 and running:  # a decode step of one request
            req = rng.choice(running)
            if req.num_computed_tokens + 1 >= 12 * BS:
                continue
            before = len(_ids(mgr, req.request_id)[0])
            if mgr.allocate_slots(req, 1) is None:
                continue
            req.num_computed_tokens += 1
            new = _ids(mgr, req.request_id)[0][before:]
            g = worker_rows.group_of(req.request_id)
            worker_ids[req.request_id] += to_group_local((new,), g, M)[0]
        elif op < 0.9 and running:  # preemption: blocks freed, group and row kept
            req = running.pop(rng.randrange(len(running)))
            mgr.free(req)
            req.num_computed_tokens = 0
            worker_ids.pop(req.request_id)
            preempted.append(req)
        elif running:  # finish
            req = running.pop(rng.randrange(len(running)))
            mgr.free(req)
            pools.release(req.request_id)
            worker_rows.release(req.request_id)
            worker_ids.pop(req.request_id)
        # invariants
        for g in range(G):
            live = [worker_ids[r.request_id] for r in running if pools.group_of[r.request_id] == g]
            flat = [b for ids in live for b in ids]
            assert len(flat) == len(set(flat)) and all(0 < b < M for b in flat), (g, live)
            with mgr.block_pool.in_group(g):
                assert mgr.block_pool.get_num_free_blocks() == M - 1 - len(flat)
        assert pools.load() == worker_rows.load()
    assert n > 20


def test_full_length_cap_counts_each_groups_own_pool():
    """The scheduler's KV concurrency cap with pools: every group's usable blocks (local block 0 reserved), not N."""
    mgr = _manager(4 * 40 + 3)
    pools = RowGroupKVPools(mgr, G, rows_per_group=32)
    assert pools.max_full_length_requests(max_model_len=2 * BS, block_size=BS) == 4 * (39 // 2)  # 76, not 163 // 2 = 81
    with pytest.raises(AssertionError, match="can't hold"):
        pools.max_full_length_requests(max_model_len=40 * BS, block_size=BS)
