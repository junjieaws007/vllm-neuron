# SPDX-License-Identifier: Apache-2.0
"""DeltaNet value-head replication at TP128 (LNC-1 on trn2.48xlarge) (CPU).

Qwen3.5 has 64 value heads and 16 key heads. At TP128 each value head lives on 2 consecutive
ranks. Both ranks load the same slices as the one TP64 rank that owns the head, and the second
replica holds a zero out_proj shard, so the out_proj all-reduce counts each head once. The test
drives the real Qwen3_5MoeGatedDeltaNet._setup_weight_loaders with small head dims.

Run:
    pytest test/models/qwen3_5_moe/test_deltanet_v_head_replication.py -v
"""
import pytest
import torch
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet
from vllm_neuron.utils.weight_loader import get_weight_loader

NK, NV, DK, DV, H, KS = 16, 64, 4, 4, 8, 4  # real head counts, small dims
PARAMS = ["in_proj_qkv", "conv1d", "in_proj_z", "in_proj_b", "in_proj_a", "dt_bias", "A_log", "out_proj"]


def _deltanet(world_size):
    """A GatedDeltaNet with the attributes that __init__ derives, built by the same rules."""
    la = Qwen3_5MoeGatedDeltaNet.__new__(Qwen3_5MoeGatedDeltaNet)
    nn.Module.__init__(la)
    la.num_k_heads, la.num_v_heads, la.head_k_dim, la.head_v_dim = NK, NV, DK, DV
    la.world_size = world_size
    la.key_dim, la.value_dim = NK * DK, NV * DV
    if world_size <= NV:
        la.num_v_heads_per_rank, la.num_v_replicas = NV // world_size, 1
    else:
        la.num_v_heads_per_rank, la.num_v_replicas = 1, world_size // NV
    la.value_dim_per_rank = la.num_v_heads_per_rank * DV
    la.num_k_heads_per_rank = max(1, NK // world_size)
    la.key_dim_per_rank = la.num_k_heads_per_rank * DK
    conv_dim = la.key_dim_per_rank * 2 + la.value_dim_per_rank
    la.in_proj_qkv = nn.Linear(H, conv_dim, bias=False)
    la.in_proj_z = nn.Linear(H, la.value_dim_per_rank, bias=False)
    la.in_proj_b = nn.Linear(H, la.num_v_heads_per_rank, bias=False)
    la.in_proj_a = nn.Linear(H, la.num_v_heads_per_rank, bias=False)
    la.out_proj = nn.Linear(la.value_dim_per_rank, H, bias=False)
    la.conv1d = nn.Conv1d(conv_dim, conv_dim, KS, groups=conv_dim, bias=False)
    la.dt_bias = nn.Parameter(torch.ones(la.num_v_heads_per_rank))
    la.A_log = nn.Parameter(torch.zeros(la.num_v_heads_per_rank))
    la._setup_weight_loaders()
    return la


@pytest.fixture(scope="module")
def ckpt():
    torch.manual_seed(42)
    conv_dim = 2 * NK * DK + NV * DV
    return {
        "in_proj_qkv": torch.randn(conv_dim, H),
        "conv1d": torch.randn(conv_dim, 1, KS),
        "in_proj_z": torch.randn(NV * DV, H),
        "in_proj_b": torch.randn(NV, H),
        "in_proj_a": torch.randn(NV, H),
        "dt_bias": torch.randn(NV),
        "A_log": torch.randn(NV),
        "out_proj": torch.randn(H, NV * DV),
    }


class _Slice:
    """Minimal stand-in for a safetensors PySafeSlice: get_shape() and indexing."""

    def __init__(self, t):
        self.t = t

    def get_shape(self):
        return list(self.t.shape)

    def __getitem__(self, idx):
        return self.t[idx]


def _load(la, name, ckpt, rank):
    param = getattr(la, name)
    param = param.weight if isinstance(param, nn.Module) else param
    return get_weight_loader(param).load([_Slice(ckpt[name])], rank)


def test_tp64_has_no_v_replicas():
    la = _deltanet(64)
    assert (la.num_v_heads_per_rank, la.num_v_replicas) == (1, 1)


@pytest.mark.parametrize("name", PARAMS)
def test_tp128_replicas_load_the_tp64_shard(ckpt, name):
    la64, la128 = _deltanet(64), _deltanet(128)
    assert (la128.num_v_heads_per_rank, la128.num_v_replicas) == (1, 2)
    for j in (0, 1, 31, 63):
        ref = _load(la64, name, ckpt, j)
        first, second = _load(la128, name, ckpt, 2 * j), _load(la128, name, ckpt, 2 * j + 1)
        assert torch.equal(first, ref), (name, j)
        if name == "out_proj":
            assert torch.count_nonzero(second) == 0, j
        else:
            assert torch.equal(second, ref), (name, j)


def test_out_proj_sum_over_ranks_is_unchanged(ckpt):
    """sum_r out_proj_r(o_r) at TP128 equals the TP64 sum, so the all-reduce result does not change."""
    torch.manual_seed(42)
    o = torch.randn(NV, DV)  # per-head outputs, identical on the replicas of a head
    la64, la128 = _deltanet(64), _deltanet(128)
    s64 = sum(_load(la64, "out_proj", ckpt, r) @ o[r] for r in range(64))
    s128 = sum(_load(la128, "out_proj", ckpt, r) @ o[r // 2] for r in range(128))
    assert torch.allclose(s64, s128, atol=1e-5)
