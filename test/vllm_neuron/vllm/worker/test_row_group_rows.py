# SPDX-License-Identifier: Apache-2.0
"""RowGroupRows (pinned decode rows for row-group-local KV): admission to the least-loaded group, rows kept for the
request's lifetime through any admit / finish order, decode_index mapping decode rows to InputBatch positions with
padding rows, and the same rows on every rank for the same admissions. With per-group KV block pools: admission to
the scheduler's group, the group read off the block ids, and the group-local ids.

Run:
    pytest test/vllm_neuron/vllm/worker/test_row_group_rows.py -v
"""
import random

import pytest

from vllm_neuron.vllm.worker.row_group_rows import (RowGroupRows, decode_row_index, group_of_block_ids,
                                                    to_group_local)


def test_admission_balances_groups_in_order():
    rows = RowGroupRows(128, 4)
    got = [rows.assign(f"r{i}") for i in range(8)]
    assert got == [0, 32, 64, 96, 1, 33, 65, 97]  # least-loaded group, lowest free row, lowest group on ties
    assert rows.load() == [2, 2, 2, 2]
    assert rows.assign("r5") == 33  # an admitted request keeps its row


def test_full_and_release():
    rows = RowGroupRows(8, 4)
    for i in range(8):
        rows.assign(f"r{i}")
    with pytest.raises(AssertionError, match="all 8 decode rows taken"):
        rows.assign("x")
    assert rows.release("r4") == 1 and rows.release("r4") is None  # r0..r7 took rows 0 2 4 6 1 3 5 7
    assert rows.assign("x") == 1  # the only free row, in the only group with room


@pytest.mark.parametrize("seed", range(5))
def test_rows_stay_put_through_random_admit_finish(seed):
    rng = random.Random(seed)
    rows = RowGroupRows(128, 4)
    pinned, live, n = {}, [], 0
    for _ in range(2000):
        if live and (len(live) == 128 or rng.random() < 0.45):
            rid = live.pop(rng.randrange(len(live)))
            assert rows.release(rid) == pinned.pop(rid)
        else:
            rid = f"r{n}"
            n += 1
            before = rows.load()
            row = rows.assign(rid)
            assert before[rows.group_of_row(row)] == min(c for c in before if c < 32)  # a least-loaded group with room
            pinned[rid] = row
            live.append(rid)
        assert all(rows.row_of[r] == pinned[r] for r in live)  # no request ever moves
        assert sorted(rows.row_of.values()) == sorted(set(pinned.values())) and len(rows.row_of) == len(live)
        assert sum(rows.load()) == len(live)


def test_decode_index_maps_rows_to_input_batch_positions():
    rows = RowGroupRows(8, 4)
    for r in ("a", "b", "c", "d", "e"):
        rows.assign(r)  # a:0 b:2 c:4 d:6 e:1
    order = ["e", "c", None, "a", "d"]  # InputBatch order after condense / holes; b not scheduled this step
    idx = rows.decode_index(order)
    assert idx == [3, 0, -1, -1, 1, -1, 4, -1]
    with pytest.raises(AssertionError, match="without a decode row"):
        rows.decode_index(["zz"])


def test_same_admissions_same_rows_on_every_rank():
    events = [("a", "x0"), ("a", "x1"), ("a", "x2"), ("r", "x1"), ("a", "x3"), ("r", "x0"), ("a", "x4"), ("a", "x5")]
    maps = []
    for _ in range(3):  # three "ranks"
        rows = RowGroupRows(16, 4)
        for op, rid in events:
            rows.assign(rid) if op == "a" else rows.release(rid)
        maps.append(dict(rows.row_of))
    assert maps[0] == maps[1] == maps[2]


def test_decode_row_index_with_holes():
    rows = RowGroupRows(8, 4)
    for r in ("a", "b", "c", "d", "e"):
        rows.assign(r)  # a:0 b:2 c:4 d:6 e:1
    rows.release("b")  # a hole at row 2
    perm, inv = decode_row_index(rows, ["e", "c", "a", "d", None, None, None, None], num_reqs=4)
    assert perm == [2, 0, 4, 4, 1, 4, 3, 4]  # holes take compact padding row 4
    assert inv[:4] == [1, 4, 0, 6] and inv[4:] == [4, 5, 6, 7]  # real rows -> their decode rows; padding -> itself
    assert all(perm[inv[i]] == i for i in range(4))  # gather then scatter is the identity on the real rows


def test_decode_row_index_full_batch():
    rows = RowGroupRows(8, 4)
    order = [f"r{i}" for i in range(8)]
    for r in order:
        rows.assign(r)
    compact = order[::-1]  # any InputBatch order
    perm, inv = decode_row_index(rows, compact, num_reqs=8)
    assert sorted(perm) == list(range(8)) and all(perm[inv[i]] == i for i in range(8))
    assert [compact[perm[r]] for r in range(8)] == [rows.req_at[r] for r in range(8)]


def test_assign_in_the_schedulers_group():
    rows = RowGroupRows(8, 4)
    assert [rows.assign(r, group=3) for r in ("a", "b")] == [6, 7]
    assert rows.assign("c") == 0  # without a group: least-loaded
    assert rows.assign("a", group=3) == 6  # an admitted request keeps its row
    with pytest.raises(AssertionError):
        rows.assign("a", group=1)
    with pytest.raises(AssertionError, match="row group 3 taken"):
        rows.assign("d", group=3)


def test_group_of_block_ids_and_group_local_ids():
    M = 10
    assert group_of_block_ids(([21, 29, 25],), M) == 2
    assert to_group_local(([21, 29, 25],), 2, M) == ([1, 9, 5],)
    assert to_group_local(None, 2, M) is None
    assert to_group_local(([],), 2, M) == ([],)
    for bad in (([21, 30],), ([20],), ([0],)):  # another group's block, or a reserved local block 0
        with pytest.raises(AssertionError):
            group_of_block_ids(bad, M)
    with pytest.raises(AssertionError, match="outside row group 1"):
        to_group_local(([21],), 1, M)
