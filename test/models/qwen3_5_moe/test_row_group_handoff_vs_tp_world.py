# SPDX-License-Identifier: Apache-2.0
"""Row-group prefill (VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN) at the trn2 bf16 defaults (CPU, NKI simulator):
the DeltaNet states that dn_state_handoff delivers to the TP128 decode caches against the TP-world prefill's own cache
writes for the same sequences. The oracle is the TP-world path, not the handoff's layout rules: real head counts and
dims (16 key / 64 value heads of 128, so the TP128 value-head Dv split), a pb8-like step (8 sequences, 2 per row group,
padded), T = 64 and T = 256 (the GDN prefill kernel, bf16 default from T = 64; at T = 256 also the DN prologue kernel),
decode S^T on and off. Row group 0's rank 0 (value heads 0, 1) feeds TP128 decode ranks 0..3.

Run:
    VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1 pytest test/models/qwen3_5_moe/test_row_group_handoff_vs_tp_world.py -v
"""
import pytest
import torch

from vllm_neuron.model.qwen3_5_moe import gdn_prefill_kernel, model_bf16
from vllm_neuron.model.qwen3_5_moe.dn_state_handoff import pack_dn_state_handoff
from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet
from vllm_neuron.utils.weight_loader import get_weight_loader

NK, NV, DK, DV, H, KS = 16, 64, 128, 128, 256, 4
W, GS = 128, 32  # TP world, row-group size
B = 8  # sequences of the step: 2 per row group (the pb8 step)
N_SLOTS = 16


class _Group:
    def __init__(self, world_size, rank):
        self.world_size, self.rank_in_group, self.rank, self.local_rank = world_size, rank, rank, rank
        self.ranks = list(range(world_size))

    def all_reduce(self, t):  # this rank's partial (the states don't depend on it)
        return t


class _Slice:
    def __init__(self, t):
        self.t = t

    def get_shape(self):
        return list(self.t.shape)

    def __getitem__(self, idx):
        return self.t[idx]


def _config():
    from types import SimpleNamespace

    return SimpleNamespace(hidden_size=H, linear_num_key_heads=NK, linear_num_value_heads=NV, linear_key_head_dim=DK,
                           linear_value_head_dim=DV, linear_conv_kernel_dim=KS, torch_dtype=torch.bfloat16,
                           rms_norm_eps=1e-6)


@pytest.fixture(scope="module")
def ckpt():
    g = torch.Generator().manual_seed(7)
    r = lambda *s: (torch.randn(*s, generator=g) * 0.05).to(torch.bfloat16)
    conv_dim = 2 * NK * DK + NV * DV
    return {"in_proj_qkv.weight": r(conv_dim, H), "in_proj_z.weight": r(NV * DV, H), "in_proj_b.weight": r(NV, H),
            "in_proj_a.weight": r(NV, H), "out_proj.weight": r(H, NV * DV), "conv1d.weight": r(conv_dim, 1, KS) * 4,
            "dt_bias": r(NV) + 1.0, "A_log": (torch.rand(NV, generator=g) * 2).to(torch.bfloat16),
            "norm.weight": 1.0 + r(DV)}


def _load(la, ck, rank):
    for name, keys in Qwen3_5MoeGatedDeltaNet.CHECKPOINT_KEYS.items():
        p = getattr(la, name)
        p.data.copy_(get_weight_loader(p).load([_Slice(ck[k]) for k in keys], rank))
    for name, key in (("conv1d.weight", "conv1d.weight"), ("dt_bias", "dt_bias"), ("A_log", "A_log"),
                      ("norm.weight", "norm.weight")):
        p = la.get_parameter(name)
        p.data.copy_(get_weight_loader(p).load([_Slice(ck[key])], rank))


@pytest.mark.parametrize("T,prologue", [(64, False), (256, False), (256, True), (2048, False), (2048, True)])
@pytest.mark.parametrize("state_vk", ["1", "0"])
def test_handoff_payload_matches_the_tp_world_caches(monkeypatch, ckpt, T, prologue, state_vk):
    monkeypatch.setattr(model_bf16, "_BF16_CHECKPOINT", True)  # the trn2 bf16 defaults (GDN kernel, S^T, state locals)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK", state_vk)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE", "1" if prologue else "0")
    monkeypatch.setattr(model_bf16, "_get_v_split_group", lambda tp_group, n: None if n == 1 else _Group(n, 0))
    calls = {"kernel": 0, "prologue": 0}
    for name, key in (("chunk_gated_delta_rule_nki", "kernel"), ("chunk_gated_delta_rule_nki_from_proj", "prologue")):
        fn = getattr(gdn_prefill_kernel, name)
        monkeypatch.setattr(gdn_prefill_kernel, name,
                            lambda *a, _fn=fn, _k=key, **kw: (calls.__setitem__(_k, calls[_k] + 1), _fn(*a, **kw))[1])
    cfg = _config()
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(B, T, H, generator=g)).to(torch.bfloat16)
    lens = [T, T - 7, T // 2 + 3, T - 1, T - 30, T, 5 * T // 8, T - 2]
    mask = torch.zeros(B, T, dtype=torch.int32)
    for i, n in enumerate(lens):
        mask[i, :n] = 1  # right padding (the runner's prefill bucket)
    slots = torch.tensor([3, 9, 0, 12, 5, 7, 14, 1], dtype=torch.int32)

    world = []
    for r in range(4):  # TP128 decode ranks 0..3: value heads 0, 1 x Dv halves
        monkeypatch.setattr(model_bf16, "get_tp_group", lambda r=r: _Group(W, r))
        la = Qwen3_5MoeGatedDeltaNet(cfg, layer_idx=0)
        assert (la.num_v_heads_per_rank, la.num_v_splits) == (1, 2) and not la.row_group_instance
        assert la.state_vk == (state_vk == "1")
        _load(la, ckpt, r)
        la.recurrent_state_cache = torch.zeros(N_SLOTS, 1, DK, DV // 2, dtype=torch.float32)
        la.conv_state_cache = torch.zeros(N_SLOTS, la.conv_dim_per_rank, KS - 1, dtype=torch.bfloat16)
        with torch.no_grad():
            la(x.reshape(-1, H), is_decode=False, attention_mask=mask, state_slots=slots, num_prefill_seqs=B)
        world.append(la)

    rg = Qwen3_5MoeGatedDeltaNet(cfg, layer_idx=0, tp_group=_Group(GS, 0))
    assert rg.row_group_instance and rg.num_v_heads_per_rank == 2 and not rg.state_vk
    _load(rg, ckpt, 0)  # world rank 0 = row group 0's rank 0
    seqs = slice(0, B // 4)  # row group 0's sequences (step order)
    with torch.no_grad():
        _, rec, conv = rg(x[seqs].reshape(-1, H), is_decode=False, attention_mask=mask[seqs], state_slots=None,
                          num_prefill_seqs=B // 4, return_states=True)
    # the path under test ran on all five instances (4 TP-world ranks + the row-group rank)
    assert calls == {"kernel": 5 * (not prologue), "prologue": 5 * prologue}, calls  # bf16: the GDN kernel from T = 64
    send = pack_dn_state_handoff(rec.float().unsqueeze(0), conv.to(torch.bfloat16).unsqueeze(0), state_vk=world[0].state_vk)
    n_rec = DK * DV // 2
    for c, la in enumerate(world):  # chunk c goes to decode rank 4 j + c = c
        got_rec = send[c, 0, :, :n_rec].reshape(B // 4, 1, DK, DV // 2)
        got_conv = send[c, 0, :, n_rec:].reshape(B // 4, -1, KS - 1)
        want_rec = la.recurrent_state_cache[slots[seqs].long()]
        want_conv = la.conv_state_cache[slots[seqs].long()].float()
        assert want_rec.abs().max() > 0 and want_conv.abs().max() > 0
        scale = want_rec.abs().max().item()
        torch.testing.assert_close(got_rec, want_rec, rtol=2e-2, atol=2e-2 * scale,
                                   msg=lambda m: f"rank {c} recurrent state (T={T}, prologue={prologue}, S^T={state_vk}): {m}")
        torch.testing.assert_close(got_conv, want_conv, rtol=1e-2, atol=1e-2,
                                   msg=lambda m: f"rank {c} conv state (T={T}, prologue={prologue}, S^T={state_vk}): {m}")
