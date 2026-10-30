# SPDX-License-Identifier: Apache-2.0
"""Pinned decode rows for row-group-local KV (VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV).

With row-group-local KV a rank keeps only its row group's KV blocks (Qwen3_5MoeAttention._group_local_slots), so a
request must stay in one row group for its whole life: group = decode row // (num_rows / num_groups). vLLM's
InputBatch keeps requests compact in rows [0, num_reqs) and condense() moves the last row into every hole, which moves
requests across groups. RowGroupRows gives each request its own decode row instead, chosen at admission in the
least-loaded group and kept until the request finishes; rows without a request are padding rows of the decode step.
The runner lays the decode inputs out in decode-row order (decode_index) and maps the outputs back.

Every rank runs the same admissions in the same order, so every rank picks the same rows.
"""
from collections.abc import Sequence


class RowGroupRows:
    """Decode rows [0, num_rows) in num_groups contiguous groups; one request per row, pinned for its lifetime."""

    def __init__(self, num_rows: int, num_groups: int):
        assert num_groups > 0 and num_rows % num_groups == 0, (num_rows, num_groups)
        self.num_rows = num_rows
        self.num_groups = num_groups
        self.group_size = num_rows // num_groups
        self.row_of: dict[str, int] = {}
        self.req_at: list[str | None] = [None] * num_rows

    def group_of_row(self, row: int) -> int:
        return row // self.group_size

    def group_of(self, req_id: str) -> int:
        return self.group_of_row(self.row_of[req_id])

    def load(self) -> list[int]:
        """Requests per group."""
        n = [0] * self.num_groups
        for row in self.row_of.values():
            n[self.group_of_row(row)] += 1
        return n

    def assign(self, req_id: str) -> int:
        """The request's decode row: its pinned row if it has one, else the lowest free row of the least-loaded group
        (the lowest such group on ties)."""
        if req_id in self.row_of:
            return self.row_of[req_id]
        load = self.load()
        for g in sorted(range(self.num_groups), key=lambda g: (load[g], g)):
            if load[g] == self.group_size:
                continue
            row = next(r for r in range(g * self.group_size, (g + 1) * self.group_size) if self.req_at[r] is None)
            self.row_of[req_id] = row
            self.req_at[row] = req_id
            return row
        raise AssertionError(f"RowGroupRows: all {self.num_rows} decode rows taken")

    def release(self, req_id: str) -> int | None:
        """Free the request's row (None if it had none)."""
        row = self.row_of.pop(req_id, None)
        if row is not None:
            self.req_at[row] = None
        return row

    def decode_index(self, req_ids: Sequence[str | None]) -> list[int]:
        """For each decode row, the position in req_ids (the InputBatch order) of the request pinned there, or -1 for a
        padding row. Every request in req_ids must have a row."""
        pos = {r: i for i, r in enumerate(req_ids) if r is not None}
        assert set(pos) <= set(self.row_of), f"requests without a decode row: {sorted(set(pos) - set(self.row_of))}"
        return [pos.get(r, -1) if r is not None else -1 for r in self.req_at]


def decode_row_index(rows: RowGroupRows, req_ids: Sequence[str | None], num_reqs: int) -> tuple[list[int], list[int]]:
    """The decode step's (perm, inv) for the model's to_decode_rows / from_decode_rows, over the rows.num_rows padded
    rows of the step (the decode bucket must equal num_rows): perm[r] = the compact (InputBatch) row of the request
    pinned at decode row r, or a compact padding row (index num_reqs) for a row without a request in this step;
    inv[i] = the decode row of compact row i (a compact padding row maps to itself)."""
    B = rows.num_rows
    assert 0 < num_reqs <= B, (num_reqs, B)
    idx = rows.decode_index(list(req_ids[:num_reqs]))
    if num_reqs < B:
        perm = [i if i >= 0 else num_reqs for i in idx]
    else:
        assert all(i >= 0 for i in idx), "a full batch fills every decode row"
        perm = list(idx)
    inv = list(range(B))
    for r, i in enumerate(idx):
        if i >= 0:
            inv[i] = r
    return perm, inv

