# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_HANDOFF_AFTER_AG on trn2's bf16 path (CPU; trn3 fp8's 9d8f12e9e6
ported):
  - pack_dn_state_handoff with an ordering input gives the same send bytes as without one (-0.0, subnormals and large
    values included), whatever the input holds (NaN, -inf, a negative bf16, int16 bytes);
  - through the real decoder layer, MLP and bf16 Experts.forward_prefill (up to the handoff): off, the layer starts the
    handoff right after its mixer with no ordering input; on, the MoE starts it right after its sequence-parallel
    all-gather with the gathered rows as the ordering input, before any expert work. Same states, slots and target.

Run:
    pytest test/models/qwen3_5_moe/test_dn_handoff_after_ag.py -v
"""
import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_prefill_row_groups_dn import _Group, _layer  # noqa: E402

from vllm_neuron.model.qwen3_5_moe import model_bf16  # noqa: E402
from vllm_neuron.model.qwen3_5_moe.dn_state_handoff import pack_dn_state_handoff  # noqa: E402


def _special(t, g):
    t = t.clone()
    pick = torch.randint(0, 8, t.shape, generator=g)
    tiny = torch.finfo(t.dtype).smallest_normal / 4
    for code, val in ((0, -0.0), (1, 0.0), (2, tiny), (3, -tiny), (4, torch.finfo(t.dtype).max / 2)):
        t[pick == code] = val
    return t


@pytest.mark.parametrize("state_vk", [False, True])
def test_order_after_keeps_the_send_bytes(state_vk):
    g = torch.Generator().manual_seed(5)
    L, B, dk, dv, kc = 1, 8, 8, 8, 3
    S = _special(torch.randn(L, B, 2, dk, dv, generator=g), g)
    conv = _special(torch.randn(L, B, 2 * dk + 2 * dv, kc, generator=g).to(torch.bfloat16), g)
    want = pack_dn_state_handoff(S, conv, state_vk)
    assert (want.view(torch.int32) == -2 ** 31).any(), "the payload must hold -0.0 for the check to mean something"
    for dep in (torch.tensor([float("nan"), 1.0]), torch.tensor([float("-inf")]), torch.tensor([-3.0]).to(torch.bfloat16),
                torch.tensor([[-12345, 7]], dtype=torch.int16)):
        got = pack_dn_state_handoff(S, conv, state_vk, order_after=dep)
        assert got.dtype == want.dtype and torch.equal(got.view(torch.int32), want.view(torch.int32))


class _Stop(Exception):
    pass


class _AGGroup(_Group):
    def __init__(self, world_size, events, name):
        super().__init__(world_size, 0)
        self.events, self.name = events, name

    def all_gather(self, t, dim=0):
        out = torch.cat([t] * self.world_size, dim=dim)
        self.events.append((self.name, out))
        return out


class _RowGroupMixer:
    def __init__(self, events, rows):
        self.world_size, self.events, self.rows = 32, events, rows
        self.tp_group = _AGGroup(32, events, "row_group_ag")
        self.rec, self.conv = torch.randn(2, 2, 4, 4), torch.randn(2, 12, 3).to(torch.bfloat16)

    def __call__(self, x, **kw):
        assert kw["return_states"] and kw["num_prefill_seqs"] == 2
        self.events.append(("mixer", None))
        return torch.zeros(self.rows, x.shape[-1]), self.rec, self.conv


def _layer_with_moe(events, rows=8, H=16):
    lay = _layer(32)
    lay.layer_type = "linear_attention"
    lay.input_layernorm = model_bf16.Qwen3_5MoeRMSNorm(H, 1e-6, torch.float32)
    lay.linear_attn = SimpleNamespace(state_vk=False)
    lay.linear_attn_rg = _RowGroupMixer(events, rows)
    lay.self_attn = None
    lay._use_dn_layer_kernel = lambda *a, **k: False
    mlp = model_bf16.Qwen3_5MoeMLP.__new__(model_bf16.Qwen3_5MoeMLP)
    torch.nn.Module.__init__(mlp)
    mlp.dtype = torch.float32
    ex = model_bf16.Qwen3_5MoeExperts.__new__(model_bf16.Qwen3_5MoeExperts)
    torch.nn.Module.__init__(ex)
    ex.shared_dp = False
    ex.post_attention_layernorm = model_bf16.Qwen3_5MoeRMSNorm(H, 1e-6, torch.float32)
    ex.tp_group = _AGGroup(128, events, "moe_ag")
    ex._use_fused_moe_all_reduce = lambda: True
    ex._prefill_router_local = lambda x: None  # no pre-all-gather routing (ROUTER_PRE_AG off)
    mlp.experts = ex
    lay.mlp = mlp
    return lay


@pytest.mark.parametrize("flag", [False, True])
def test_handoff_after_the_moe_all_gather(monkeypatch, flag):
    from vllm_neuron.model.qwen3_5_moe import dn_state_handoff as hd

    events = []
    lay = _layer_with_moe(events)

    def handoff(**kw):
        events.append(("handoff", kw))
        raise _Stop

    monkeypatch.setattr(hd, "dn_state_handoff", handoff)
    monkeypatch.setattr(model_bf16, "_PREFILL_SP", True)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_MIN_ROWS", "128")
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_NO_HANDOFF", raising=False)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_NORM_KERNEL", raising=False)
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_DN_HANDOFF_AG", raising=False)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_HANDOFF_AFTER_AG", "1" if flag else "0")
    slots = torch.arange(10, 0, -1)
    meta = {"layers.3.linear_attn": {"prefill_num_seqs": 8, "state_slots": slots}}
    torch.manual_seed(42)
    x = torch.randn(8, 16)
    with pytest.raises(_Stop):
        lay(x, positions=torch.arange(8), position_embeddings=None, attn_metadata=meta, rank=torch.tensor([0]),
            is_decode=False)
    names = [e[0] for e in events]
    kw = events[names.index("handoff")][1]
    rg = lay.linear_attn_rg
    assert torch.equal(kw["final_states"], rg.rec.unsqueeze(0)) and torch.equal(kw["conv_states"], rg.conv.unsqueeze(0))
    assert torch.equal(kw["state_slots"], slots[:8]) and kw["targets"] == [lay.linear_attn]
    if flag:
        assert names == ["row_group_ag", "mixer", "moe_ag", "handoff"]
        assert kw["order_after"] is events[2][1]
    else:
        assert names == ["row_group_ag", "mixer", "handoff"]
        assert kw["order_after"] is None
