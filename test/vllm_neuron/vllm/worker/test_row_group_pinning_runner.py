# SPDX-License-Identifier: Apache-2.0
"""Row-group pinning in the v1 runner (VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV), CPU: the runner's
_row_group_rows / _decode_row_kwargs over a stand-in InputBatch that keeps vLLM's compact rows (a removal leaves a hole
that condense() fills with the last row). Through random admit / finish sequences every request keeps its decode row
and its row group while its InputBatch row moves, and the decode step's perm / inv map each decode row to the request's
current compact row and back.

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
    r._seq_row_groups = types.MethodType(NeuronModelRunner._seq_row_groups, r)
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
        groups = run._seq_row_groups(B).tolist()  # the prefill KV write's per-sequence groups, in InputBatch order
        assert groups == [pinned[rid] // (B // 4) for rid in ids] + [-1] * (B - len(ids))
        live_rows = [r for r in range(B) if rows.req_at[r]]
        assert [groups[perm[r]] for r in live_rows] == [r // (B // 4) for r in live_rows]  # decode order: by position
    assert moved > 0, "the test must move InputBatch rows"


def test_decode_bucket_must_be_the_pinned_rows(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", "1")
    run = _runner()
    run.input_batch.add("a")
    run._row_group_rows().assign("a")
    with pytest.raises(AssertionError, match="decode bucket"):
        run._decode_row_kwargs(8)
