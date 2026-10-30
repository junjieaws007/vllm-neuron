# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN (CPU), row-group prefill step 2: the DeltaNet copy. A
Qwen3_5MoeGatedDeltaNet built on a row group (tp_group = the group, its ranks shard the heads as a TP world of the group
size; load_weights passes the TP world rank, its loaders take rank % group size) computes, for its group's sequences,
the same mixer output (the sum of its ranks' out_proj partials) and the same final recurrent / conv states as the
TP-world DeltaNet (the sum over all ranks, states per head). Both run the real __init__, weight loaders and prefill
forward (torch path) on fake groups whose all-reduce returns the rank's partial, summed here. Small dims, real head
ratio (4 v heads per k head). Also the decoder layer's gate (_dn_row_groups).

Run:
    pytest test/models/qwen3_5_moe/test_prefill_row_groups_dn.py -v
"""
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.qwen3_5_moe import model_bf16
from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet
from vllm_neuron.utils.weight_loader import get_weight_loader

NK, NV, DK, DV, H, KS = 2, 8, 16, 16, 32, 4
W, GS = 8, 4  # TP world, row-group size: 1 v head per world rank, 2 per row-group rank
B, T = 4, 64  # sequences of the step, tokens each (the delta rule's chunk 64)


class _Group:
    def __init__(self, world_size, rank):
        self.world_size, self.rank_in_group, self.rank, self.local_rank = world_size, rank, rank, rank
        self.ranks = list(range(world_size))

    def all_reduce(self, t):  # this rank's partial; the test sums the ranks
        return t


class _Slice:
    """Minimal stand-in for a safetensors PySafeSlice: get_shape() and indexing (as test_deltanet_v_split.py)."""

    def __init__(self, t):
        self.t = t

    def get_shape(self):
        return list(self.t.shape)

    def __getitem__(self, idx):
        return self.t[idx]


def _config():
    return SimpleNamespace(hidden_size=H, linear_num_key_heads=NK, linear_num_value_heads=NV, linear_key_head_dim=DK,
                           linear_value_head_dim=DV, linear_conv_kernel_dim=KS, torch_dtype=torch.float32,
                           rms_norm_eps=1e-6)


@pytest.fixture(scope="module")
def ckpt():
    g = torch.Generator().manual_seed(7)
    r = lambda *s: torch.randn(*s, generator=g) * 0.2
    conv_dim = 2 * NK * DK + NV * DV
    return {"in_proj_qkv.weight": r(conv_dim, H), "in_proj_z.weight": r(NV * DV, H), "in_proj_b.weight": r(NV, H),
            "in_proj_a.weight": r(NV, H), "out_proj.weight": r(H, NV * DV), "conv1d.weight": r(conv_dim, 1, KS),
            "dt_bias": r(NV) + 1.0, "A_log": r(NV), "norm.weight": 1.0 + r(DV)}


def _load(la, ck, rank):
    for name, keys in Qwen3_5MoeGatedDeltaNet.CHECKPOINT_KEYS.items():
        p = getattr(la, name)
        p.data.copy_(get_weight_loader(p).load([_Slice(ck[k]) for k in keys], rank))
    for name, key in (("conv1d.weight", "conv1d.weight"), ("dt_bias", "dt_bias"), ("A_log", "A_log"),
                      ("norm.weight", "norm.weight")):
        p = la.get_parameter(name)
        p.data.copy_(get_weight_loader(p).load([_Slice(ck[key])], rank))


def _run(la, x, n):
    out = la(x.reshape(-1, H), is_decode=False, attention_mask=None, state_slots=None, num_prefill_seqs=n)
    return out.float().reshape(n, T, H), la.recurrent_state.clone(), la.conv_state.clone()


def test_row_group_deltanet_matches_the_tp_world(monkeypatch, ckpt):
    for flag in ("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL", "VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK"):
        monkeypatch.delenv(flag, raising=False)
    cfg = _config()
    x = torch.randn(B, T, H, generator=torch.Generator().manual_seed(8))
    G = W // GS
    world_out, world_rec = 0, {}
    for r in range(W):
        monkeypatch.setattr(model_bf16, "get_tp_group", lambda r=r: _Group(W, r))
        la = Qwen3_5MoeGatedDeltaNet(cfg, layer_idx=0)
        assert la.num_v_heads_per_rank == 1 and not la.row_group_instance
        _load(la, ckpt, r)
        out, rec, conv = _run(la, x, B)
        world_out = world_out + out
        world_rec[r] = (rec, conv)  # [B, 1, DK, DV], [B, conv_dim_rank, KS - 1]
    for g in range(G):
        seqs = slice(g * B // G, (g + 1) * B // G)
        grp_out = 0
        for j in range(GS):
            la = Qwen3_5MoeGatedDeltaNet(cfg, layer_idx=0, tp_group=_Group(GS, j))
            assert la.row_group_instance and la.num_v_heads_per_rank == 2 and la.num_v_splits == 1
            _load(la, ckpt, g * GS + j)  # the TP world rank: the loaders take rank % GS
            out, rec, conv = _run(la, x[seqs], B // G)
            grp_out = grp_out + out
            for h in range(2):  # v head 2j + h of this rank = world rank 2j + h's head
                w_rec, w_conv = world_rec[2 * j + h]
                torch.testing.assert_close(rec[:, h], w_rec[seqs, 0], rtol=1e-5, atol=1e-5)
                v0 = 2 * DK  # conv channels: q | k of the k head | v of the rank's heads
                torch.testing.assert_close(conv[:, v0 + h * DV:v0 + (h + 1) * DV], w_conv[seqs, v0:v0 + DV])
                torch.testing.assert_close(conv[:, :v0], w_conv[seqs, :v0])  # same k head: q, k channels
        torch.testing.assert_close(grp_out, world_out[seqs], rtol=2e-2, atol=2e-2)  # bf16 partials, other sums


@pytest.mark.parametrize("row_group", [False, True])
def test_compiled_prefill_keeps_states_local(monkeypatch, ckpt, row_group):
    """In a compiled graph (torch.compiler.is_compiling) a row-group instance's _forward_prefill writes no module
    attribute (each would be a fresh NEFF output allocated every call): the states reach the caller (return_states) and
    equal the eager run's attributes, and the mixer output is the same. The TP-world instance (bound caches) keeps its
    attribute writes, so its graph is unchanged."""
    for flag in ("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL", "VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK",
                 "VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT"):
        monkeypatch.delenv(flag, raising=False)
    cfg = _config()
    x = torch.randn(B, T, H, generator=torch.Generator().manual_seed(12))
    lens = torch.randint(4, T + 1, (B,), generator=torch.Generator().manual_seed(9))
    mask = (torch.arange(T).unsqueeze(0) < lens.unsqueeze(1)).to(torch.float32)  # right-padded rows
    grp = _Group(GS, 1) if row_group else _Group(W, 3)
    monkeypatch.setattr(model_bf16, "get_tp_group", lambda: grp)
    la = Qwen3_5MoeGatedDeltaNet(cfg, layer_idx=0, tp_group=grp if row_group else None)
    _load(la, ckpt, 1 if row_group else 3)
    slots = None
    if not row_group:  # TP-world instance with bound caches at slots 2..5
        la.conv_state_cache = torch.zeros(8, la.conv_dim_per_rank, KS - 1)
        la.recurrent_state_cache = torch.zeros(8, la.num_v_heads_per_rank, DK, DV)
        slots = torch.arange(2, 2 + B)
    eager = la(x.reshape(-1, H), is_decode=False, attention_mask=mask, state_slots=slots, num_prefill_seqs=B,
               return_states=True)
    rec_attr, conv_attr = la.recurrent_state.clone(), la.conv_state.clone()
    caches = None if row_group else (la.recurrent_state_cache.clone(), la.conv_state_cache.clone())
    la.conv_state = la.recurrent_state = None
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    comp = la(x.reshape(-1, H), is_decode=False, attention_mask=mask, state_slots=slots, num_prefill_seqs=B,
              return_states=True)
    if row_group:
        assert la.conv_state is None and la.recurrent_state is None, "no module attribute written in a compiled graph"
    else:
        assert torch.equal(la.recurrent_state, rec_attr) and torch.equal(la.conv_state, conv_attr)
    assert torch.equal(comp[0], eager[0])
    assert torch.equal(comp[1], eager[1]) and torch.equal(eager[1], rec_attr)
    assert torch.equal(comp[2], eager[2]) and torch.equal(eager[2], conv_attr)
    if caches is not None:
        assert torch.equal(la.recurrent_state_cache, caches[0]) and torch.equal(la.conv_state_cache, caches[1])


def _layer(rg_world, flag_rows=8192):
    lay = model_bf16.Qwen3_5MoeDecoderLayer.__new__(model_bf16.Qwen3_5MoeDecoderLayer)
    torch.nn.Module.__init__(lay)
    lay.layer_idx, lay.tp_group = 3, _Group(128, 0)
    lay.linear_attn_rg = SimpleNamespace(world_size=rg_world) if rg_world else None
    return lay


@pytest.mark.parametrize("rg_world,sp,seqs,rows_per_rank,decode,expect", [
    (32, True, 8, 128, False, True),      # pb8: 8 x 2048 = 16384 rows
    (32, True, 128, 64, False, True),     # b128S: 128 x 64 = 8192 rows
    (32, True, 1, 17, False, False),      # b1: one sequence
    (32, True, 8, 32, False, False),      # under MIN_ROWS
    (32, True, 6, 128, False, False),     # not divisible by the 4 groups
    (32, False, 8, 128, False, False),    # not sequence-parallel
    (32, True, 8, 128, True, False),      # decode
    (None, True, 8, 128, False, False),   # flag off: no row-group copy
])
def test_row_group_gate(monkeypatch, rg_world, sp, seqs, rows_per_rank, decode, expect):
    monkeypatch.setattr(model_bf16, "_PREFILL_SP", sp)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_MIN_ROWS", raising=False)
    meta = {"layers.3.linear_attn": {"prefill_num_seqs": seqs}}
    normed = torch.zeros(rows_per_rank, 8)
    assert _layer(rg_world)._dn_row_groups(normed, decode, meta, torch.tensor([5])) is expect


def test_row_group_handoff_in_layer(monkeypatch):
    """_dn_row_group_handoff: this layer's final states ([1, B_g, ...], one layer) into its own TP128 linear_attn at the
    step's slots (state_slots[:prefill_num_seqs]), once per layer; ..._NO_HANDOFF=1 skips it."""
    from vllm_neuron.model.qwen3_5_moe import dn_state_handoff as hd

    calls = []
    monkeypatch.setattr(hd, "dn_state_handoff", lambda **kw: calls.append(kw))
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_NO_HANDOFF", raising=False)
    lay = _layer(32)
    lay.linear_attn = SimpleNamespace(state_vk=False)
    lay.linear_attn_rg = SimpleNamespace(world_size=32, recurrent_state=torch.randn(2, 2, 4, 4),
                                         conv_state=torch.randn(2, 12, 3).to(torch.bfloat16))
    slots = torch.arange(10, 0, -1)  # persistent batch + padding; the step has 8 sequences
    meta = {"layers.3.linear_attn": {"prefill_num_seqs": 8, "state_slots": slots}}
    rec, conv = lay.linear_attn_rg.recurrent_state, lay.linear_attn_rg.conv_state
    lay._dn_row_group_handoff(meta, rec, conv)
    assert len(calls) == 1
    kw = calls[0]
    assert torch.equal(kw["final_states"], rec.unsqueeze(0))
    assert torch.equal(kw["conv_states"], conv.unsqueeze(0))
    assert torch.equal(kw["state_slots"], slots[:8])
    assert kw["targets"] == [lay.linear_attn] and kw["group_size"] == 32
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_NO_HANDOFF", "1")
    lay._dn_row_group_handoff(meta, rec, conv)
    assert len(calls) == 1
