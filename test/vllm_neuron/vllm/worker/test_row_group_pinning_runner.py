# SPDX-License-Identifier: Apache-2.0
"""Row-group pinning in the v1 runner (VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV), CPU: the runner's
_row_group_rows / _decode_row_kwargs / _tok_row_groups over a stand-in InputBatch that keeps vLLM's compact rows (a removal leaves a hole
that condense() fills with the last row). Through random admit / finish sequences every request keeps its decode row
and its row group while its InputBatch row moves, and the decode step's perm / inv map each decode row to the request's
current compact row and back. With per-group KV block pools the runner pins a new request in the row group its
scheduler block ids come from and hands on group-local ids (_to_group_local_block_ids), and a rank keeps one group's
pool (_kv_blocks_per_group).

Run:
    pytest test/vllm_neuron/vllm/worker/test_row_group_pinning_runner.py -v
"""
import random
import types

import pytest
import torch

from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

B = 16


class _CompactBatch:
    """vLLM InputBatch's row bookkeeping: rows [0, num_reqs); remove + condense moves the last row into the hole."""

    def __init__(self):
        self.req_ids = []

    @property
    def num_reqs(self):
        return len(self.req_ids)

    def add(self, rid):
        self.req_ids.append(rid)

    def remove_and_condense(self, rid):
        i = self.req_ids.index(rid)
        last = self.req_ids.pop()
        if last != rid:
            self.req_ids[i] = last


def _runner():
    r = types.SimpleNamespace(input_batch=_CompactBatch(), max_num_reqs=B, device=torch.device("cpu"))
    r._row_group_rows = types.MethodType(NeuronModelRunner._row_group_rows, r)
    r._decode_row_kwargs = types.MethodType(NeuronModelRunner._decode_row_kwargs, r)
    r._tok_row_groups = types.MethodType(NeuronModelRunner._tok_row_groups, r)
    r._kv_blocks_per_group = types.MethodType(NeuronModelRunner._kv_blocks_per_group, r)
    r._to_group_local_block_ids = types.MethodType(NeuronModelRunner._to_group_local_block_ids, r)
    return r


def test_off_without_the_flag(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", raising=False)
    assert _runner()._row_group_rows() is None


@pytest.mark.parametrize("seed", range(3))
def test_rows_stay_pinned_while_input_batch_rows_move(seed, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", "1")
    rng = random.Random(seed)
    run = _runner()
    rows = run._row_group_rows()
    assert rows is run._row_group_rows() and rows.num_rows == B and rows.num_groups == 4
    pinned, n, moved = {}, 0, 0
    for _ in range(400):
        live = run.input_batch.req_ids
        if live and (len(live) == B or rng.random() < 0.4):  # a request finishes (as _update_states does)
            rid = rng.choice(live)
            before = dict((r, i) for i, r in enumerate(live))
            run.input_batch.remove_and_condense(rid)
            rows.release(rid)
            pinned.pop(rid)
            moved += sum(before[r] != i for i, r in enumerate(run.input_batch.req_ids))
        else:  # a new request is admitted
            rid = f"q{n}"
            n += 1
            run.input_batch.add(rid)
            pinned[rid] = rows.assign(rid)
        if not run.input_batch.req_ids:
            continue
        kw = run._decode_row_kwargs(B)
        perm, inv = kw["decode_row_perm"].tolist(), kw["decode_row_inv"].tolist()
        ids = run.input_batch.req_ids
        for i, rid in enumerate(ids):
            r = pinned[rid]
            assert rows.row_of[rid] == r and perm[r] == i and inv[i] == r, (rid, i, r)
            assert r // (B // 4) == rows.group_of(rid)  # the row group the model's attention gives row r
        holes = [r for r in range(B) if rows.req_at[r] is None]
        assert all(perm[r] == len(ids) for r in holes) or len(ids) == B
        T_pad = 3  # a prefill step of these requests: each token's request's group (the prefill KV write's mask)
        tok = run._tok_row_groups(len(ids) * T_pad, len(ids)).tolist()
        assert tok == [pinned[rid] // (B // 4) for rid in ids for _ in range(T_pad)]
        tok_pad = run._tok_row_groups((len(ids) + 1) * T_pad, len(ids) + 1).tolist()  # a padding sequence: -1
        assert tok_pad[-T_pad:] == [-1] * T_pad and tok_pad[:-T_pad] == tok
    assert moved > 0, "the test must move InputBatch rows"


def test_decode_bucket_must_be_the_pinned_rows(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", "1")
    run = _runner()
    run.input_batch.add("a")
    run._row_group_rows().assign("a")
    with pytest.raises(AssertionError, match="decode bucket"):
        run._decode_row_kwargs(8)


def _kv_config(num_blocks):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec

    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    return KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[],
                         kv_cache_groups=[KVCacheGroupSpec(layer_names=["layers.3.self_attn"], kv_cache_spec=spec)])


def test_kv_blocks_per_group(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", "1")
    run = _runner()
    run.vllm_config = types.SimpleNamespace(parallel_config=types.SimpleNamespace(decode_context_parallel_size=1))
    run.max_model_len = 16 * 9
    assert run._kv_blocks_per_group(_kv_config(43)) is None and run._kv_pools_blocks_per_group is None
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS", "1")
    assert run._kv_blocks_per_group(_kv_config(43)) == 10 and run._kv_pools_blocks_per_group == 10
    with pytest.raises(ValueError, match="needs 9 blocks, but a row group's pool has 8"):
        run._kv_blocks_per_group(_kv_config(36))
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV")
    run = _runner()
    run.max_model_len = 16
    with pytest.raises(AssertionError, match="needs VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV"):
        run._kv_blocks_per_group(_kv_config(43))


def test_group_local_block_ids_pin_the_schedulers_group(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", "1")
    run = _runner()
    run._kv_pools_blocks_per_group = 10
    rows = run._row_group_rows()
    rows.assign("old", group=1)
    sched_new = types.SimpleNamespace(req_id="new", block_ids=([31, 32],))
    scheduler_ids = sched_new.block_ids
    cached = types.SimpleNamespace(req_ids=["old", "idle"], new_block_ids=[([15],), None])
    rows.assign("idle", group=0)
    out = types.SimpleNamespace(scheduled_new_reqs=[sched_new], scheduled_cached_reqs=cached)
    run._to_group_local_block_ids(out)
    assert rows.group_of("new") == 3 and rows.row_of["new"] == 3 * (B // 4)  # the lowest free row of group 3
    assert sched_new.block_ids == ([1, 2],) and scheduler_ids == ([31, 32],)  # the scheduler's lists unchanged
    assert cached.new_block_ids == [([5],), None]
    bad = types.SimpleNamespace(scheduled_new_reqs=[], scheduled_cached_reqs=types.SimpleNamespace(
        req_ids=["old"], new_block_ids=[([25],)]))  # a block of another group's pool
    with pytest.raises(AssertionError, match="outside row group 1"):
        run._to_group_local_block_ids(bad)


def test_row_group_count_must_match_the_model(monkeypatch):
    """The runner and the scheduler pin and pool by NUM_ROW_GROUPS; a model whose decode attention runs in another
    number of row groups (e.g. TP64 at LNC-1: 2) is refused at startup."""
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", "1")

    class Attn(torch.nn.Module):
        def __init__(self, g):
            super().__init__()
            self.num_attn_row_groups = g

    run = _runner()
    run.model = torch.nn.Sequential(Attn(4), Attn(4))
    assert run._row_group_rows().num_groups == 4
    run = _runner()
    run.model = torch.nn.Sequential(Attn(2), Attn(2))
    with pytest.raises(AssertionError, match="decode attention runs in \\[2\\]"):
        run._row_group_rows()
