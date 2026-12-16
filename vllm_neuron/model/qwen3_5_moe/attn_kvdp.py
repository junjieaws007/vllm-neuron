# SPDX-License-Identifier: Apache-2.0
"""KV data parallel decode attention (KVDP) for Qwen3_5MoeAttention: VLLM_NEURON_BACKEND_QWEN35_DECODE_KVDP.

At TP16, Qwen3.5-122B-A10B has 2 KV heads, so 8 consecutive ranks hold the same KV head and each of them reads that
head's whole context for every decode row. With KVDP, nkilib attention_block_tkg gives each of the 8 ranks B / 8 of the
rows: an in-kernel all-to-all gathers the 16 query heads of the rank's rows onto it before attention and returns every
rank its own 2 heads for all B rows after it. The gate, the o_proj and everything else stay TP16. Each rank reads 1/8
of the K/V bytes.

The kernel returns the new K/V of the rank's own B / 8 rows only. The runner can move a sequence to another batch row
on the next step, so every rank must hold the K/V of all rows: one TP all-gather collects the rows of the group, and
each rank writes all B rows into its cache as before.
"""

import nki
import nki.collectives as ncc
import torch
from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg as _nki_attention_block_tkg
from nkilib.experimental.transformer.attention_block_tkg_sharding import KVDPCollectiveMode
from nkilib.core.utils.common_types import QuantizationType

from vllm_neuron.functional.attention.attention_decode_mask import maybe_transpose_mask_for_qk_swap


@nki.jit
def kvdp_attention_block_tkg(X, W_qkv=None, rmsnorm_QK_pre_rope_W_Q=None, rmsnorm_QK_pre_rope_W_K=None, cos=None,
                             sin=None, active_blocks_table=None, K_cache=None, V_cache=None, attention_mask=None,
                             softmax_scale=None, k_scale=None, v_scale=None, KVDP=1, KVDP_groups=None,
                             KVDP_rank=None, rmsnorm_QK_pre_rope_eps=1e-6):
    """attention_block_tkg with KVDP in the Qwen3.5 decode configuration (pre-RoPE Q/K RMSNorm, contiguous RoPE layout,
    block KV cache, no cache update, no output projection). KVDP_groups is a tuple of rank tuples (every group, so the
    graph is the same on every rank); the ReplicaGroup cannot cross the HOP boundary, so it is built here."""
    return _nki_attention_block_tkg(
        X=X, X_hidden_dim_actual=None, rmsnorm_X_enabled=False, rmsnorm_X_eps=None, rmsnorm_X_gamma=None,
        W_qkv=W_qkv, bias_qkv=None, quantization_type_qkv=QuantizationType.NONE, weight_dequant_scale_qkv=None,
        input_dequant_scale_qkv=None, rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=rmsnorm_QK_pre_rope_eps,
        rmsnorm_QK_pre_rope_W_Q=rmsnorm_QK_pre_rope_W_Q, rmsnorm_QK_pre_rope_W_K=rmsnorm_QK_pre_rope_W_K,
        cos=cos, sin=sin, rope_contiguous_layout=True, rmsnorm_QK_post_rope_enabled=False,
        rmsnorm_QK_post_rope_eps=1e-6, rmsnorm_QK_post_rope_W_Q=None, rmsnorm_QK_post_rope_W_K=None,
        K_cache_transposed=False, active_blocks_table=active_blocks_table, K_cache=K_cache, V_cache=V_cache,
        attention_mask=attention_mask, sink=None, update_cache=False, kv_cache_update_idx=None, W_out=None,
        bias_out=None, quantization_type_out=QuantizationType.NONE, weight_dequant_scale_out=None,
        input_dequant_scale_out=None, transposed_out=False, out_in_sb=False, softmax_scale=softmax_scale, fp8_packed=False,
        k_scale=k_scale, v_scale=v_scale, KVDP=KVDP,
        KVDP_replica_group=ncc.ReplicaGroup([list(g) for g in KVDP_groups]),
        KVDP_collective_mode=KVDPCollectiveMode.ALL_TO_ALL, KVDP_rank=KVDP_rank, pos_ids=None,
    )


def use_kvdp(attn, B: int, S_decode: int) -> bool:
    """Return True if KVDP applies to this decode attention call (B rows of S_decode tokens)."""
    from vllm_neuron import envs

    K = attn.num_kv_replicas
    return bool(envs.VLLM_NEURON_BACKEND_QWEN35_DECODE_KVDP and K > 1 and B % K == 0
                and attn.num_key_value_heads_per_rank == 1 and attn.k_cache.dtype == torch.float8_e4m3fn
                and getattr(attn, "num_attn_row_groups", 1) == 1 and attn.attn_tp_size == attn.tp_group.world_size)


def kvdp_decode_attention_rows(attn, X, positions, cos, sin, block_table, B, S_decode, S_ctx, block_size):
    """Qwen3_5MoeAttention._decode_attention_rows with KVDP: returns the o_proj partial [B S, H] (before the all-reduce)
    and the new K [D, B, S] and V [B, 1, S, D] of all B rows."""
    import vllm_neuron.functional as NF
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from libtorch_neuronx_lite.parallel.replica_mesh import resolve_full_mesh

    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    from .model_bf16 import FP8_KV_SCALE, decode_rope_tables

    K = attn.num_kv_replicas
    Ba = B // K
    QH = attn.num_attention_heads_per_rank
    group = attn.tp_group
    world = group.world_size
    rank = group.rank_in_group_tensor.reshape(-1)[:1].to(torch.int64)
    kr = rank % K  # the rank's position in its KVDP group (8 consecutive ranks hold one KV head)
    rows = kr * Ba + torch.arange(Ba, device=X.device, dtype=torch.int64)

    cos_kernel, sin_kernel = decode_rope_tables(cos, sin, B, S_decode, attn.dtype)
    pos_kv = positions.reshape(B, S_decode).index_select(0, rows)
    bt_kv = block_table.index_select(0, rows)
    mask = NF.gen_attention_decode_mask(pos_ids=pos_kv.reshape(1, Ba * S_decode).to(torch.float32), bs=Ba,
                                        q_head=QH * K, s_active=S_decode, s_prior=S_ctx, start_pos=None,
                                        block_len=block_size)
    mask = maybe_transpose_mask_for_qk_swap(mask, d_head=attn.head_dim, is_fp8_kv=True, fp8_packed=False)
    k_cache = attn.k_cache.squeeze(1) if attn.k_cache.dim() == 4 else attn.k_cache
    v_cache = attn.v_cache.squeeze(1) if attn.v_cache.dim() == 4 else attn.v_cache
    W_q_norm = (1.0 + attn.q_layernorm.weight).view(attn.head_dim, 1)
    W_k_norm = (1.0 + attn.k_layernorm.weight).view(attn.head_dim, 1)
    gate = torch.sigmoid((X @ attn.gate_weight).reshape(B * S_decode, -1))
    one = torch.full((1, 1), FP8_KV_SCALE, dtype=torch.float32, device=X.device)
    mesh = tuple(tuple(c) for c in resolve_full_mesh(group))
    groups = tuple(mesh[0][i:i + K] for i in range(0, len(mesh[0]), K))
    output, k_loc, v_loc = wrap_nki(kvdp_attention_block_tkg)[get_logical_nc_config()](
        X, W_qkv=attn.qkv_weight, rmsnorm_QK_pre_rope_W_Q=W_q_norm, rmsnorm_QK_pre_rope_W_K=W_k_norm,
        cos=cos_kernel, sin=sin_kernel, active_blocks_table=bt_kv, K_cache=k_cache, V_cache=v_cache,
        attention_mask=mask, softmax_scale=attn.scaling, k_scale=one, v_scale=one, KVDP=K, KVDP_groups=groups,
        KVDP_rank=kr.to(torch.uint32).reshape(1))

    # The new K/V of the group's B rows: all-gather the [Ba, ...] rows of every rank, keep the own group's K ranks
    k_rows = group.all_gather(k_loc.permute(1, 0, 2).contiguous(), dim=0)  # [world Ba, D, S]
    v_rows = group.all_gather(v_loc.contiguous(), dim=0)  # [world Ba, 1, S, D]
    g0 = (rank // K) * (K * Ba)
    sel = g0 + torch.arange(B, device=X.device, dtype=torch.int64)
    K_new = k_rows.index_select(0, sel).permute(1, 0, 2)  # [D, B, S]
    V_new = v_rows.index_select(0, sel)  # [B, 1, S, D]
    assert world % K == 0

    output = output.reshape(B * S_decode, -1) * gate
    output = (output @ attn.o_proj_weight).reshape(B * S_decode, attn.hidden_size)
    return output, K_new, V_new


def _debug_trace_errors():  # VLLM_NEURON_BACKEND_QWEN35_KVDP_DEBUG=1: print the NKI trace error that Dynamo hides
    import os
    import traceback

    if os.environ.get("VLLM_NEURON_BACKEND_QWEN35_KVDP_DEBUG") != "1":
        return
    import libtorch_neuronx_lite.nki.nki_hop as hop

    orig = hop._get_kernel_config

    def cfg(*a, **k):
        try:
            return orig(*a, **k)
        except Exception:
            print("==== KVDP kernel trace error ====\n" + traceback.format_exc()[-3000:], flush=True)
            raise

    hop._get_kernel_config = cfg


_debug_trace_errors()
