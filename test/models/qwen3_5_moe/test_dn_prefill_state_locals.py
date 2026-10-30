# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_STATE_LOCALS (CPU): in a compiled graph (torch.compiler.is_compiling) with bound
state caches, Qwen3_5MoeGatedDeltaNet._forward_prefill writes no module attribute (each would be a fresh NEFF output
allocated on every prefill call) and leaves the mixer output and the cache rows as the attribute-writing run does. Eager
runs, and runs without caches, keep the attribute writes. Real __init__, weight loaders and the torch prefill path on a
fake TP group (the all-reduce returns the rank's partial). Adapted from trn3's row-group test (test_prefill_row_groups_dn).

Run:
    VLLM_NEURON_CPU_MODE=1 pytest test/models/qwen3_5_moe/test_dn_prefill_state_locals.py -v
"""
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.qwen3_5_moe import model_bf16
from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet
from vllm_neuron.utils.weight_loader import get_weight_loader

NK, NV, DK, DV, H, KS = 2, 8, 16, 16, 32, 4
W = 8  # TP world: 1 v head per rank
B, T = 4, 64  # sequences of the step, tokens each (the delta rule's chunk 64)


class _Group:
    def __init__(self, world_size, rank):
        self.world_size, self.rank_in_group, self.rank, self.local_rank = world_size, rank, rank, rank
        self.ranks = list(range(world_size))

    def all_reduce(self, t):  # this rank's partial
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
    r = lambda *s: torch.randn(*s, generator=g) * 0.2  # noqa: E731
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


@pytest.mark.parametrize("caches", [True, False], ids=["bound_caches", "no_caches"])
def test_compiled_prefill_keeps_states_local(monkeypatch, ckpt, caches):
    for flag in ("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL", "VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK",
                 "VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT", "VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE"):
        monkeypatch.setenv(flag, "0")
    x = torch.randn(B, T, H, generator=torch.Generator().manual_seed(12))
    lens = torch.randint(4, T + 1, (B,), generator=torch.Generator().manual_seed(9))
    mask = (torch.arange(T).unsqueeze(0) < lens.unsqueeze(1)).to(torch.float32)  # right-padded rows
    grp = _Group(W, 3)
    monkeypatch.setattr(model_bf16, "get_tp_group", lambda: grp)
    la = Qwen3_5MoeGatedDeltaNet(_config(), layer_idx=0)
    _load(la, ckpt, 3)
    slots = None
    if caches:  # bound caches at slots 2..5, as the model binds them
        la.conv_state_cache = torch.zeros(8, la.conv_dim_per_rank, KS - 1)
        la.recurrent_state_cache = torch.zeros(8, la.num_v_heads_per_rank, DK, DV)
        slots = torch.arange(2, 2 + B)

    def run():
        return la(x.reshape(-1, H), is_decode=False, attention_mask=mask, state_slots=slots, num_prefill_seqs=B)

    # reference: the flag off in a compiled graph (attribute writes), the caches written at the slots
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_STATE_LOCALS", "0")
    ref = run()
    rec_attr, conv_attr = la.recurrent_state.clone(), la.conv_state.clone()
    ref_caches = (la.recurrent_state_cache.clone(), la.conv_state_cache.clone()) if caches else None
    if caches:
        la.conv_state_cache.zero_()
        la.recurrent_state_cache.zero_()
    la.conv_state = la.recurrent_state = None

    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_STATE_LOCALS", "1")
    out = run()
    assert torch.equal(out, ref), "mixer output"
    if caches:
        assert la.conv_state is None and la.recurrent_state is None, "no module attribute written in a compiled graph"
        assert torch.equal(la.recurrent_state_cache, ref_caches[0]) and torch.equal(la.conv_state_cache, ref_caches[1])
    else:  # without caches the attributes carry the state: kept
        assert torch.equal(la.recurrent_state, rec_attr) and torch.equal(la.conv_state, conv_attr)

    # eager (not compiling): the attributes are written whatever the flag
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    la.conv_state = la.recurrent_state = None
    eager = run()
    assert torch.equal(eager, ref)
    assert torch.equal(la.recurrent_state, rec_attr) and torch.equal(la.conv_state, conv_attr)
