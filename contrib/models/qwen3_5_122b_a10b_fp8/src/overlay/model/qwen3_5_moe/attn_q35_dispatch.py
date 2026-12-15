# SPDX-License-Identifier: Apache-2.0
"""Decode attention of Qwen3_5MoeAttention on the paged FP8 kernel of attn_decode_q35.py, with K stored transposed.

VLLM_NEURON_BACKEND_QWEN35_ATTN_Q35=1 (off by default) selects it. It needs an fp8 KV cache with one KV head per rank,
head_dim 256 and a KV block size that is a power of two from 128 to 2048 (1024 gives few, large page DMAs). Read the
switch here, not in envs.py: an envs.py edit moves traced lines (compile keys).

The switch changes the K cache layout for every write (prefill and decode): each block holds K^T in the "pd" order
of attn_decode_q35.py (partition p of a block holds dims j * 128 + p, j < head_dim / 128, each a run of block_size
positions), in the same bytes as the [num_blocks, 1, block_size, head_dim] cache tensor. The V cache keeps its layout.
Nothing else reads the K cache when prefix caching and chunked prefill are off. Do not turn the switch on with them.

The kernel computes the whole mixer of the decode rows (QKV projection, QK norm, partial RoPE, attention, output gate
and o_proj), writes the new token's K and V to the caches and returns the o_proj partial. forward_decode then
all-reduces the partial, as for the nkilib kernel. A prefill writes whole blocks with qwen35_kv_write_pages_kernel.

The module patches Qwen3_5MoeAttention from outside model_bf16.py, so the lines of the traced prefill code do not move.
"""

import os

import torch

from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .model_bf16 import FP8_KV_MAX, Qwen3_5MoeAttention
from vllm_neuron.model.kv_cache import paged_slot_indices

_ON = os.environ.get("VLLM_NEURON_BACKEND_QWEN35_ATTN_Q35", "0") == "1"
_ORIG_DECODE_ATTENTION_ROWS = Qwen3_5MoeAttention._decode_attention_rows
_ORIG_WRITE_KV_CACHE = Qwen3_5MoeAttention._write_kv_cache
_P = 128


def _layout_on(attn) -> bool:
    """True if this layer keeps K transposed in its cache (the switch, an fp8 cache, one KV head, head_dim 256)."""
    kc = attn.k_cache
    return (_ON and kc is not None and kc.dtype == torch.float8_e4m3fn and kc.dim() == 4 and kc.shape[1] == 1
            and attn.head_dim == 256 and attn.num_key_value_heads_per_rank == 1)


def _write_kv_cache_q35(self, k_flat, v_flat, slot_mapping, block_size, num_kv_heads):
    """_write_kv_cache with K in the transposed "pd" block order (see the module docstring).

    The step kind follows from the token count, not from a flag on the module (Dynamo guards a module attribute,
    and a guard on it fails the next step's graph): a prefill bucket is a multiple of the block size; a decode
    batch (at most 256 rows, block size 1024) is not. A decode step on the kernel has written its new K / V
    already: skip it. A prefill step writes whole blocks with qwen35_kv_write_pages_kernel: its tokens start at
    position 0 of a block (no prefix caching, no chunked prefill)."""
    if not _layout_on(self):
        return _ORIG_WRITE_KV_CACHE(self, k_flat, v_flat, slot_mapping, block_size, num_kv_heads)
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .attn_decode_q35 import qwen35_kv_write_pages_kernel

    nb, _, blk, D = self.k_cache.shape
    T = k_flat.shape[0]
    if block_size != blk:
        raise ValueError(f"The KV block size {block_size} does not match the cache block {blk}.")
    if T % block_size != 0:
        return None  # a decode step: qwen35_attn_decode_kernel wrote its K / V
    page_ids, _ = paged_slot_indices(slot_mapping[::block_size], block_size, nb)
    wrap_nki(qwen35_kv_write_pages_kernel)[get_logical_nc_config()](
        k_flat.to(torch.bfloat16).contiguous(), v_flat.to(torch.bfloat16).contiguous(),
        page_ids.to(torch.int32).reshape(1, -1), self.k_cache, self.v_cache)
    return None


def _use_q35(self, X, S_decode, block_size, S_ctx) -> bool:
    return (_layout_on(self) and can_run_kernel(X) and S_decode == 1 and block_size >= _P
            and X.shape[0] % block_size != 0  # _write_kv_cache_q35 tells decode from prefill by this
            and block_size & (block_size - 1) == 0 and 2048 % block_size == 0 and S_ctx % block_size == 0
            and S_ctx <= 16384 and _P % self.num_attention_heads_per_rank == 0)


def _decode_attention_rows_q35(self, X, positions, cos, sin, block_table, B, S_decode, S_ctx, block_size):
    if not _use_q35(self, X, S_decode, block_size, S_ctx):
        if _layout_on(self):
            raise ValueError(
                f"The ATTN_Q35 K cache layout needs the qwen35 decode kernel, but this decode step does not fit it "
                f"(rows {X.shape[0]}, S_decode {S_decode}, block size {block_size}, context {S_ctx}). "
                f"Set VLLM_NEURON_BACKEND_QWEN35_ATTN_Q35=0.")
        return _ORIG_DECODE_ATTENTION_ROWS(self, X, positions, cos, sin, block_table, B, S_decode, S_ctx, block_size)
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .attn_decode_q35 import ROT, qwen35_attn_decode_kernel

    nb, _, blk, D = self.k_cache.shape
    x = X.reshape(B, -1).to(torch.bfloat16)
    half = ROT // 2
    c = cos.reshape(B, -1)[:, :half].float().contiguous()
    s = sin.reshape(B, -1)[:, :half].float().contiguous()
    pos = positions.reshape(B, 1).to(torch.int32)
    # The kernel reads every page of a row's table width: send an entry outside [0, nb) (a pad) to the null block 0.
    bt = block_table[:, :S_ctx // block_size].to(torch.int32)
    bt = torch.where((bt >= 0) & (bt < nb), bt, torch.zeros_like(bt)).contiguous()
    out, k_new, v_new, _, _ = wrap_nki(qwen35_attn_decode_kernel)[get_logical_nc_config()](
        x, self.qkv_weight, self.q_layernorm.weight.float().reshape(1, D),
        self.k_layernorm.weight.float().reshape(1, D), self.gate_weight, c, s, self.k_cache, self.v_cache, pos,
        self.o_proj_weight, bt, write_cache=True)
    # the nkilib kernel's formats: K_new [D, B, S] (head-dim major), V_new [B, S, D]
    return out, k_new.t().reshape(D, B, 1), v_new.reshape(B, 1, D)


# Patch only when the switch is on: the wrappers sit in the traced code, so they would change the compile keys of
# every prefill and decode graph.
if _ON:
    Qwen3_5MoeAttention._write_kv_cache = _write_kv_cache_q35
    Qwen3_5MoeAttention._decode_attention_rows = _decode_attention_rows_q35
