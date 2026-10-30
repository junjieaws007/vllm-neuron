# SPDX-License-Identifier: Apache-2.0
"""Row-group pinning, model side (CPU): to_decode_rows gathers a decode step's per-row model inputs from the runner's
compact InputBatch order into pinned decode-row order (input_ids, positions incl. M-RoPE [3, T], every attn_metadata
dict's per-row entries; scalars untouched; each tensor once), with the perm of row_group_rows.decode_row_index (holes in
the decode rows take a compact padding row); the forward reads the hidden states back in compact order with inv.

Run:
    pytest test/models/qwen3_5_moe/test_decode_rows.py -v
"""
import pytest
import torch

from vllm_neuron.model.qwen3_5_moe.model_bf16 import ATTN_META_KEYS, DECODE_ROW_META_KEYS, to_decode_rows
from vllm_neuron.vllm.worker.row_group_rows import RowGroupRows, decode_row_index

B = 8


def _step():
    rows = RowGroupRows(B, 4)
    for r in ("a", "b", "c", "d", "e", "f"):
        rows.assign(r)  # a:0 b:2 c:4 d:6 e:1 f:3
    rows.release("b")  # a hole at decode row 2
    compact = ["f", "e", "c", "a", "d"]  # the InputBatch order of this step; rows 5..7 are compact padding
    perm, inv = decode_row_index(rows, compact + [None] * (B - len(compact)), num_reqs=len(compact))
    return rows, compact, torch.tensor(perm), torch.tensor(inv)


def _inputs():
    g = torch.Generator().manual_seed(0)
    attn = {"slot_mapping": torch.arange(B) * 10, "block_table_tensor": torch.randint(0, 99, (B, 5), generator=g),
            "full_block_table_tensor": torch.randint(0, 99, (B, 5), generator=g), "max_query_len": 1,
            "block_size": 16, "max_blocks_per_seq": 5, "decode_token_threshold": 1}
    attn["seq_row_groups"] = torch.tensor([3, 0, 2, 0, 1, -1, -1, -1], dtype=torch.int32)
    dn = {"state_slots": torch.arange(B, dtype=torch.int32) + 100, "prefill_num_seqs": 1}
    meta = {"layers.3.self_attn": attn, "layers.7.self_attn": attn, "layers.0.linear_attn": dn}
    return (torch.arange(B) + 1000, torch.arange(B) + 50, meta, torch.randn(B, 3, generator=g),
            torch.rand(B, 11, generator=g) > 0.5)


@pytest.mark.parametrize("mrope", [False, True])
def test_to_decode_rows_gathers_every_per_row_input(mrope):
    _, _, perm, _ = _step()
    ids, pos, meta, _, _ = _inputs()
    if mrope:
        pos = torch.stack([pos, pos + 1, pos + 2])  # [3, T]
    ids_d, pos_d, meta_d = to_decode_rows(perm, ids, pos, meta)
    assert torch.equal(ids_d, ids[perm]) and torch.equal(pos_d, pos[..., perm])
    assert set(meta_d) == set(meta)
    for name, m in meta.items():
        for k, v in m.items():
            if k in DECODE_ROW_META_KEYS:
                assert torch.equal(meta_d[name][k], v[perm]), (name, k)
            else:
                assert meta_d[name][k] is v, (name, k)  # scalars and shapes untouched
    assert torch.equal(meta["layers.3.self_attn"]["slot_mapping"], torch.arange(B) * 10)  # inputs not modified


def test_each_tensor_is_gathered_once(monkeypatch):
    """The layers of one KV cache group (and all DeltaNet layers) share a dict; each of its per-row tensors is
    gathered once per step (every gather is a runtime-index index_select on device), and the layers share the result."""
    _, _, perm, _ = _step()
    ids, pos, meta, _, _ = _inputs()
    calls = []
    real = torch.index_select
    monkeypatch.setattr(torch, "index_select", lambda t, dim, index: calls.append(t) or real(t, dim, index))
    meta_d = to_decode_rows(perm, ids, pos, meta)[2]
    per_row = [v for m in {id(m): m for m in meta.values()}.values() for k, v in m.items() if k in DECODE_ROW_META_KEYS]
    assert len(calls) == 2 + len(per_row)  # input_ids, positions and each distinct per-row tensor
    assert meta_d["layers.3.self_attn"]["slot_mapping"] is meta_d["layers.7.self_attn"]["slot_mapping"]


def test_round_trip_maps_each_request_to_its_own_output():
    """Decode row r runs the request pinned there; the forward's sampling_positions = inv picks compact row i's hidden
    state at decode row inv[i], so the LM head and the sampler see the compact order."""
    rows, compact, perm, inv = _step()
    ids, pos, meta, _, _ = _inputs()
    ids_d = to_decode_rows(perm, ids, pos, meta)[0]
    for r in range(B):  # decode row r runs the request pinned there (or padding)
        want = rows.req_at[r]
        got = compact[perm[r]] if perm[r] < len(compact) else None
        assert got == want, (r, got, want)
    hidden_d = torch.stack([ids_d.float() * 7, -ids_d.float()], dim=1)  # a per-row "model": each row's own input only
    hidden = torch.index_select(hidden_d, 0, inv)  # sampling_positions = inv
    assert torch.equal(hidden[:len(compact), 0], ids[:len(compact)].float() * 7)


def test_one_token_per_row_only():
    _, _, perm, _ = _step()
    ids, pos, meta, _, _ = _inputs()
    with pytest.raises(AssertionError, match="one token per decode row"):
        to_decode_rows(perm, torch.cat([ids, ids]), torch.cat([pos, pos]), meta)


def test_output_does_not_depend_on_the_key_order():
    """The dicts are rebuilt by ATTN_META_KEYS, not by iterating them (Dynamo guards on an iterated dict's key order,
    and the warmup and the runtime need not build them in the same order); an unknown key is refused."""
    _, _, perm, _ = _step()
    ids, pos, meta, _, _ = _inputs()
    rev = {name: dict(reversed(list(m.items()))) for name, m in meta.items()}
    a, b = to_decode_rows(perm, ids, pos, meta)[2], to_decode_rows(perm, ids, pos, rev)[2]
    for name in meta:
        assert list(a[name]) == list(b[name]) == [k for k in ATTN_META_KEYS if k in meta[name]]
        assert all(torch.equal(a[name][k], b[name][k]) if torch.is_tensor(a[name][k]) else a[name][k] == b[name][k]
                   for k in a[name])
    bad = {name: dict(m, unknown_key=1) for name, m in meta.items()}
    with pytest.raises(AssertionError, match="outside ATTN_META_KEYS"):
        to_decode_rows(perm, ids, pos, bad)
