# SPDX-License-Identifier: Apache-2.0
"""Decode attention row groups at TP128 (LNC-1 on trn2.48xlarge) (CPU).

Qwen3.5 has 32 attention heads, so at TP128 the attention runs on attn_tp_size = 32 ranks, and ranks 32..127
are 3 replica groups. With row groups, the replicas load the real weights (shard rank % 32), and group g runs
the decode attention for rows [g * B / 4, (g + 1) * B / 4) only. Its o_proj partial goes into those rows of a
zero output, so the all-reduce over all ranks sums each row once. Every rank still writes the K/V of all rows, except
with row-group-local KV (VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV): then a rank writes its own group's rows only
(the other rows' slots become out of range), in the per-op path and in the giga kernel's step inputs.

The tests drive the real Qwen3_5MoeAttention.forward_decode with the kernel helper replaced by a row-local
function, and the real _setup_weight_loaders.

Run:
    pytest test/models/qwen3_5_moe/test_attention_row_groups.py -v
"""
import pytest
import torch
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeAttention, Qwen3_5MoeRMSNorm
from vllm_neuron.utils.weight_loader import get_weight_loader

WORLD, ATTN_TP, H, D, NKH, NH_PR = 128, 32, 16, 8, 1, 1


class _Identity:
    def all_reduce(self, x):
        return x


def _attention(rank, groups):
    at = Qwen3_5MoeAttention.__new__(Qwen3_5MoeAttention)
    nn.Module.__init__(at)
    at.layer_idx = 3
    at.head_dim, at.hidden_size, at.dtype = D, H, torch.float32
    at.num_attention_heads, at.num_key_value_heads = 32, 2
    at.world_size, at.attn_tp_size, at.num_attn_row_groups = WORLD, ATTN_TP, groups
    at.num_attention_heads_per_rank, at.num_key_value_heads_per_rank = NH_PR, NKH
    at.num_kv_replicas = ATTN_TP // 2
    at.q_size, at.kv_size = NH_PR * D, NKH * D
    at.q_gate_size = 2 * at.q_size
    at.qkv_split_indices = [at.q_size, at.q_size + at.kv_size]
    at.attn_group = _Identity()
    torch.manual_seed(7)  # same weights on every rank of one head shard
    at.qkv_weight = nn.Parameter(torch.randn(H, at.q_size + 2 * at.kv_size))
    at.gate_weight = nn.Parameter(torch.randn(H, at.q_size))
    at.o_proj_weight = nn.Parameter(torch.randn(NH_PR * D, H))
    at.k_layernorm = Qwen3_5MoeRMSNorm(D, 1e-6, torch.float32)
    at.q_layernorm = Qwen3_5MoeRMSNorm(D, 1e-6, torch.float32)
    at.written = []
    at._write_kv_cache = lambda k, v, slots, bs, nkh: at.written.append((k.clone(), v.clone(), slots.clone()))

    def rows_fn(X, positions, cos, sin, block_table, B, S, S_ctx, block_size):
        # Row-local stand-in for the kernel: row b depends only on X[b], its positions and its block table.
        out = (X.reshape(B * S, H) * (1 + positions.reshape(B * S, 1).float())) @ torch.ones(H, H)
        out = out + block_table.float().sum(-1, keepdim=True).repeat_interleave(S, 0)
        K = torch.zeros(NKH, D, B * S)
        V = torch.zeros(B * S, NKH, D)
        return out, K, V

    at._decode_attention_rows = rows_fn
    return at


def _inputs(B, S=1, blocks=2):
    torch.manual_seed(42)
    T = B * S
    hidden = torch.randn(T, H)
    positions = torch.randint(0, 200, (T,))
    cos, sin = torch.randn(T, D), torch.randn(T, D)
    block_table = torch.randint(0, 50, (B, blocks))
    meta = {"layers.3.self_attn": {"slot_mapping": torch.arange(T), "block_size": 128,
                                   "max_blocks_per_seq": blocks, "block_table_tensor": block_table}}
    return hidden, positions, (cos, sin), meta


@pytest.mark.parametrize("B", [128, 8])
def test_row_groups_sum_over_ranks_equals_full_rows(B):
    hidden, positions, pe, meta = _inputs(B)
    full = _attention(0, 1)._decode_attention_rows(
        hidden.view(B, 1, H), positions, *pe, meta["layers.3.self_attn"]["block_table_tensor"], B, 1, 256, 128)[0]
    total = torch.zeros(B, H)
    for rank in range(0, WORLD, ATTN_TP):  # one rank per group carries the head shard of rank 0
        at = _attention(rank, WORLD // ATTN_TP)
        out = at.forward_decode(hidden, positions, pe, meta, rank=torch.tensor([rank], dtype=torch.int32))
        nonzero = out.abs().sum(-1) > 0
        g = rank // ATTN_TP
        assert torch.equal(nonzero, torch.arange(B) // (B // 4) == g)  # only the group's own rows
        total += out
        assert len(at.written) == 1 and at.written[0][0].shape == (NKH * B, D)  # K/V for all rows
    assert torch.allclose(total, full, rtol=1e-5, atol=1e-4)


def test_row_groups_write_the_same_kv_on_every_group():
    B = 128
    hidden, positions, pe, meta = _inputs(B)
    ks = []
    for rank in (0, 32, 64, 96):
        at = _attention(rank, 4)
        at.forward_decode(hidden, positions, pe, meta, rank=torch.tensor([rank]))
        ks.append(at.written[0])
    for k, v, slots in ks[1:]:
        assert torch.equal(k, ks[0][0]) and torch.equal(v, ks[0][1]) and torch.equal(slots, ks[0][2])


def test_uneven_batch_keeps_only_the_first_group():
    """B not divisible by the groups: every rank computes all rows, and the replicas' output is masked."""
    B = 6
    hidden, positions, pe, meta = _inputs(B)
    outs = {r: _attention(r, 4).forward_decode(hidden, positions, pe, meta, rank=torch.tensor([r])) for r in (0, 32)}
    assert outs[0].abs().sum() > 0 and torch.count_nonzero(outs[32]) == 0


class _Slice:
    def __init__(self, t):
        self.t = t

    def get_shape(self):
        return list(self.t.shape)

    def __getitem__(self, idx):
        return self.t[idx]


def test_replicas_load_the_shard_of_rank_mod_32():
    torch.manual_seed(42)
    at = _attention(0, 4)
    at._setup_weight_loaders()
    o_full = torch.randn(32 * D, H)  # checkpoint o_proj [heads * D, H] (transposed storage)
    loader = get_weight_loader(at.o_proj_weight)
    for r in (0, 5, 31):
        ref = loader.load([_Slice(o_full)], r)
        for k in (1, 2, 3):
            assert torch.equal(loader.load([_Slice(o_full)], r + 32 * k), ref)


@pytest.mark.parametrize("B", [128, 8])
def test_row_group_local_kv_writes_only_the_groups_rows(B, monkeypatch):
    """Same K/V as without the flag; the slots of the other groups' rows become PAD_SLOT_ID (-1, the null block)."""
    hidden, positions, pe, meta = _inputs(B)
    meta["layers.3.self_attn"]["slot_mapping"] = torch.randperm(4 * B)[:B]  # group-local ids, any order
    slots = meta["layers.3.self_attn"]["slot_mapping"]
    for rank in (0, 33, 70, 127):
        g = rank // ATTN_TP
        monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", raising=False)
        off = _attention(rank, 4)
        out_off = off.forward_decode(hidden, positions, pe, meta, rank=torch.tensor([rank], dtype=torch.int32))
        monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", "1")
        on = _attention(rank, 4)
        out_on = on.forward_decode(hidden, positions, pe, meta, rank=torch.tensor([rank], dtype=torch.int32))
        assert torch.equal(out_on, out_off)
        (k1, v1, s1), (k0, v0, s0) = on.written[0], off.written[0]
        assert torch.equal(k1, k0) and torch.equal(v1, v0) and torch.equal(s0, slots)
        mine = torch.arange(B) // (B // 4) == g
        assert torch.equal(s1, torch.where(mine, slots, torch.full_like(slots, -1))), rank


def test_row_group_local_kv_needs_the_row_groups(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", "1")
    hidden, positions, pe, meta = _inputs(6)  # 6 rows: no row groups
    with pytest.raises(AssertionError, match="row-group-local KV"):
        _attention(0, 4).forward_decode(hidden, positions, pe, meta, rank=torch.tensor([0]))


@pytest.mark.parametrize("flag", [False, True])
def test_giga_kernel_step_kv_slots(flag, monkeypatch):
    """Qwen3_5MoeDecoderLayer._attn_step_inputs (the giga kernel's / attention layer kernel's per-step inputs): the K/V
    slots [N, 1] int32 keep pad rows out of range (n_rows, the kernel's skip) and, with row-group-local KV, the other
    groups' rows too. The row-block kernel and the mesh lookup are replaced by CPU stand-ins."""
    import libtorch_neuronx_lite.nki.nki_hop as hop
    import libtorch_neuronx_lite.parallel.replica_mesh as rm
    from types import SimpleNamespace

    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeDecoderLayer

    if flag:
        monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", "1")
    else:
        monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", raising=False)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_ATTN_KVDP", raising=False)
    monkeypatch.setattr(hop, "wrap_nki", lambda fn: {1: lambda t3, g: t3[int(g.reshape(-1)[0])]})
    monkeypatch.setattr(rm, "resolve_full_mesh", lambda group: [list(range(WORLD))])
    B, nb, bs = 128, 64, 128
    hidden, positions, pe, meta = _inputs(B)
    slots = torch.randperm(nb * bs)[:B]
    slots[5] = -1  # a pad row
    meta["layers.3.self_attn"]["slot_mapping"] = slots
    for rank in (0, 45, 100):
        at = _attention(rank, 4)
        at.k_cache = torch.zeros(nb, NKH, bs, D)
        at.tp_group = None
        layer = SimpleNamespace(self_attn=at, layer_idx=3, _local_expert_ids=lambda r, dev: torch.zeros(1, 4))
        st = Qwen3_5MoeDecoderLayer._attn_step_inputs(layer, hidden, positions, pe, meta,
                                                      torch.tensor([rank], dtype=torch.int32))
        want = torch.where(slots >= 0, slots, torch.full_like(slots, nb * bs))
        if flag:
            want = torch.where(torch.arange(B) // 32 == rank // 32, want, torch.full_like(want, nb * bs))
        assert st["kv_slots"].dtype == torch.int32 and torch.equal(st["kv_slots"].reshape(-1).long(), want), rank


def test_row_group_local_kv_startup_guard(monkeypatch):
    """Without row pinning the flag would be refused at startup (rows moving across groups would read KV their ranks
    never wrote), unless the caller states that no request leaves its row; it also needs the row groups."""
    from vllm_neuron.model.qwen3_5_moe import model_bf16 as mb

    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", raising=False)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV_UNPINNED", raising=False)
    mb.check_row_group_local_kv(1)  # flag off: nothing to check
    mb.check_row_group_local_kv(4)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", "1")
    assert mb.row_group_pinning_active()  # the runner pins rows (vllm/worker/row_group_rows.py)
    monkeypatch.setattr(mb, "row_group_pinning_active", lambda: False)  # a build without row pinning
    with pytest.raises(ValueError, match="pinned to their row group"):
        mb.check_row_group_local_kv(4)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV_UNPINNED", "1")
    mb.check_row_group_local_kv(4)
    with pytest.raises(ValueError, match="row groups"):
        mb.check_row_group_local_kv(1)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV_UNPINNED")
    monkeypatch.setattr(mb, "row_group_pinning_active", lambda: True)  # once the scheduler pins rows
    mb.check_row_group_local_kv(4)


def test_kv_pools_startup_guard(monkeypatch):
    """Per-group KV block pools (group-local block ids) need row-group-local KV and the prefill K/V write masked by
    request group (_prefill_slots_for_row_group): without the mask every rank would write every prefill sequence into
    its own group's blocks."""
    from vllm_neuron.model.qwen3_5_moe import model_bf16 as mb

    monkeypatch.setattr(mb, "row_group_pinning_active", lambda: True)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", raising=False)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS", "1")
    with pytest.raises(ValueError, match="needs VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV"):
        mb.check_row_group_local_kv(4)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV", "1")
    if hasattr(mb, "_prefill_slots_for_row_group"):
        mb.check_row_group_local_kv(4)
        monkeypatch.delattr(mb, "_prefill_slots_for_row_group")
    with pytest.raises(ValueError, match="prefill K/V write masked"):
        mb.check_row_group_local_kv(4)
    monkeypatch.setattr(mb, "_prefill_slots_for_row_group", lambda *a: None, raising=False)
    mb.check_row_group_local_kv(4)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS")
    monkeypatch.delattr(mb, "_prefill_slots_for_row_group")
    mb.check_row_group_local_kv(4)  # pools off: no mask needed
