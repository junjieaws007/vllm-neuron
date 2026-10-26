# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 attention weights split at load time (CPU).

The checkpoint q_proj holds [query | gate] per head. Qwen3_5MoeAttention loads it with k_proj and v_proj into two
parameters: qkv_weight [H, query | K | V] (the decode kernel's W_qkv) and gate_weight [H, gate]. They must equal what
the decode path computed every step from the fused [H, Q | K | V] parameter before (strided slices and a cat), on
every rank, also for the TP128 replicas (shard rank % 32).

Run:
    pytest test/models/qwen3_5_moe/test_attention_weight_split.py -v
"""
import pytest
import torch
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeAttention
from vllm_neuron.utils.weight_loader import fused_qkv_weight_loader, get_weight_loader

NH, NKV, D, H = 32, 2, 8, 16  # real head counts, small dims


class _Slice:
    def __init__(self, t):
        self.t = t

    def get_shape(self):
        return list(self.t.shape)

    def __getitem__(self, idx):
        return self.t[idx]


def _attention(world_size, row_groups):
    at = Qwen3_5MoeAttention.__new__(Qwen3_5MoeAttention)
    nn.Module.__init__(at)
    at.head_dim, at.hidden_size, at.dtype = D, H, torch.float32
    at.num_attention_heads, at.num_key_value_heads = NH, NKV
    at.attn_tp_size = min(world_size, NH)
    at.num_attn_row_groups = row_groups
    at.num_attention_heads_per_rank = NH // at.attn_tp_size
    at.num_key_value_heads_per_rank = 1
    at.num_kv_replicas = at.attn_tp_size // NKV
    at.q_size = at.num_attention_heads_per_rank * D
    at.kv_size = D
    at.q_gate_size = 2 * at.q_size
    at.qkv_weight = nn.Parameter(torch.empty(H, at.q_size + 2 * at.kv_size))
    at.gate_weight = nn.Parameter(torch.empty(H, at.q_size))
    at.o_proj_weight = nn.Parameter(torch.empty(NH * D // at.attn_tp_size, H))
    at._setup_weight_loaders()
    return at


@pytest.fixture(scope="module")
def ckpt():
    torch.manual_seed(42)
    # HF layout: q_proj [heads * 2D (query | gate per head), H], k/v_proj [kv_heads * D, H]
    return [_Slice(torch.randn(NH * 2 * D, H)), _Slice(torch.randn(NKV * D, H)), _Slice(torch.randn(NKV * D, H))]


def _old_derivation(at, ckpt, rank):
    """The decode path before the split: the fused per-rank weight, then slices + cat each step."""
    fused = fused_qkv_weight_loader(
        q_size=at.q_gate_size, kv_size=at.kv_size, shard_dim=1, num_shards=at.attn_tp_size,
        is_storage_transposed=True, num_kv_replicas=at.num_kv_replicas,
    ).load(ckpt, rank % at.attn_tp_size)
    q = at.q_size
    qg = fused[:, :2 * q].view(H, at.num_attention_heads_per_rank, 2 * D)
    w_q, w_gate = qg[:, :, :D].reshape(H, q), qg[:, :, D:].reshape(H, q)
    return torch.cat([w_q, fused[:, 2 * q:]], dim=1), w_gate


@pytest.mark.parametrize("world_size,row_groups", [(32, 1), (64, 1), (128, 4)], ids=["tp32", "tp64", "tp128_rg"])
def test_split_weights_equal_the_old_per_step_slices(ckpt, world_size, row_groups):
    at = _attention(world_size, row_groups)
    ranks = [0, 1, 17, 31] + ([33, 64, 127] if row_groups > 1 else [])
    for r in ranks:
        qkv = get_weight_loader(at.qkv_weight).load(ckpt, r)
        gate = get_weight_loader(at.gate_weight).load(ckpt, r)
        ref_qkv, ref_gate = _old_derivation(at, ckpt, r)
        assert qkv.shape == at.qkv_weight.shape and gate.shape == at.gate_weight.shape
        assert torch.equal(qkv, ref_qkv), r
        assert torch.equal(gate, ref_gate), r
        assert qkv.is_contiguous() and gate.is_contiguous()


def test_split_params_hold_the_same_bytes_as_the_fused_one():
    at = _attention(128, 4)
    fused_cols = at.q_gate_size + 2 * at.kv_size
    assert at.qkv_weight.numel() + at.gate_weight.numel() == H * fused_cols
