# SPDX-License-Identifier: Apache-2.0
"""One Qwen3.5 DeltaNet decoder layer of the MXFP4 W4A4 decode as one NKI kernel (LNC1, one program, TP128): step M1
of the decode giga kernel (reports/research/qwen-gk-port-plan.md).

It computes Qwen3_5MoeDecoderLayer.forward on a decode batch with the v4 DeltaNet mixer and the MoE block kernel, in
the same dtypes and order:
  hn  = input_layernorm(x)                                     (Qwen3_5MoeRMSNorm, rms_norm_rows)
  mix = all_reduce(deltanet_decode_v4_body(hn))                (fp32 partial per rank, in-kernel all-reduce over tp_mesh)
  h1  = x + bf16(mix)                                          (bf16 residual add)
  moe = all_reduce(_moe_block(h1))                             (post-attention norm, router, routed + gated shared
                                                                expert; fp32, in-kernel all-reduce over tp_mesh)
  y   = h1 + bf16(moe)
The DeltaNet caches are updated in place at the slots (as deltanet_decode_kernel_v3/v4). The activations stay in SBUF
except the collective buffers (private_hbm, as LNC1 collectives require) and h1, which _moe_block reads from HBM.

Inputs: x [N, H] bf16 (the residual stream); in_gamma3 / post_gamma3 [3, H] bf16 (split_gamma_bf16x3 of 1 + w of
input_layernorm / post_attention_layernorm); the deltanet_decode_kernel_v4 inputs (w_in, conv_cache, rec_cache, slots,
conv_w, gate_params, norm_w, w_out, dv_full); the mxfp4_moe_block_kernel inputs (router_w, local_ids, wg, sg, wd, sd,
sh_gu, sh_d, sh_g, top_k). tp_mesh: the replica groups (rank tuples) of the mixer and MoE all-reduces; v_mesh: those of
the split value heads (dv_full > Dv).
Outputs: y [N, H] bf16, then conv_cache and rec_cache.
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from .deltanet_decode import DGE, deltanet_decode_v4_body
from .moe_block_common import rms_norm_rows


@nki.jit
def qwen35_dn_layer_kernel(x, in_gamma3, w_in, conv_cache, rec_cache, slots, conv_w, gate_params, norm_w, w_out,
                           post_gamma3, router_w, local_ids, wg, sg, wd, sd, sh_gu, sh_d, sh_g, dv_full, tp_mesh,
                           v_mesh=None, top_k=10, li=None, lt=None, ar_bf16=False, state_vk=False):
    # state_vk: rec_cache holds S^T (VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK, deltanet_decode_v4_body)
    if li is not None:  # GK stacks [L, ...]: this layer's rows (li among all layers, lt among the DeltaNet layers)
        in_gamma3, post_gamma3, router_w, wg, sg, wd, sd, sh_gu, sh_d, sh_g = (
            t[li] for t in (in_gamma3, post_gamma3, router_w, wg, sg, wd, sd, sh_gu, sh_d, sh_g))
        w_in, conv_w, gate_params, norm_w, w_out = (t[lt] for t in (w_in, conv_w, gate_params, norm_w, w_out))
    moe_fn = mxfp4_moe_fn(post_gamma3, router_w, local_ids, wg, sg, wd, sd, sh_gu, sh_d, sh_g, top_k)
    return _dn_layer(x, in_gamma3, w_in, conv_cache, rec_cache, slots, conv_w, gate_params, norm_w, w_out, moe_fn,
                     wg.shape[0], dv_full, tp_mesh, v_mesh, nl.bfloat16 if ar_bf16 else nl.float32, state_vk)


@nki.jit
def qwen35_dn_layer_kernel_bf16(x, in_gamma3, w_in, conv_cache, rec_cache, slots, conv_w, gate_params, norm_w, w_out,
                                post_gamma3, router_w, local_ids, wgu, wd, sh_gu, sh_d, sh_g, dv_full, tp_mesh,
                                v_mesh=None, top_k=10, li=None, lt=None, ar_bf16=False, state_vk=False):
    """qwen35_dn_layer_kernel with the bf16 MoE block (bf16_moe_block.py, trn2): wgu [E_L, H, 2I] bf16 and
    wd [E_L, I, H] bf16 are the local experts' weights in the model layout. state_vk: as qwen35_dn_layer_kernel."""
    from .bf16_moe_block import bf16_moe_fn

    if li is not None:  # GK stacks [L, ...]: this layer's rows (li among all layers, lt among the DeltaNet layers)
        in_gamma3, post_gamma3, router_w, sh_gu, sh_d, sh_g = (
            t[li] for t in (in_gamma3, post_gamma3, router_w, sh_gu, sh_d, sh_g))
        # the routed experts: a [L, E_L, ...] stack, or this layer's [E_L, ...] tensor (bf16 in the model)
        wgu, wd = (t[li] if len(t.shape) == 4 else t for t in (wgu, wd))
        w_in, conv_w, gate_params, norm_w, w_out = (t[lt] for t in (w_in, conv_w, gate_params, norm_w, w_out))
    moe_fn = bf16_moe_fn(post_gamma3, router_w, local_ids, wgu, wd, sh_gu, sh_d, sh_g, top_k)
    return _dn_layer(x, in_gamma3, w_in, conv_cache, rec_cache, slots, conv_w, gate_params, norm_w, w_out, moe_fn,
                     wgu.shape[0], dv_full, tp_mesh, v_mesh, nl.bfloat16 if ar_bf16 else nl.float32, state_vk)


def _dn_layer(x, in_gamma3, w_in, conv_cache, rec_cache, slots, conv_w, gate_params, norm_w, w_out, moe_fn,
              n_local_experts, dv_full, tp_mesh, v_mesh, ar_dtype=nl.float32, state_vk=False):
    """The DeltaNet decode layer body shared by the MXFP4 and the bf16 kernels; moe_fn is the MoE step, ar_dtype
    the dtype of the two all-reduces (see decode_layer_tail) and state_vk the recurrent-state layout."""
    N, H = x.shape
    assert nl.num_programs(0) == 1 and N <= 128 and N % 4 == 0, "LNC1: one program, rows on the partitions"
    rg_tp = ncc.ReplicaGroup([list(cell) for cell in tp_mesh])
    rg_v = ncc.ReplicaGroup([list(cell) for cell in v_mesh]) if v_mesh is not None else None
    y = nl.ndarray((N, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    xb = nl.ndarray((N, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xb, src=x, dge_mode=DGE)
    slot_sb = nl.ndarray((N, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slot_sb, src=slots, dge_mode=DGE)
    yb = dn_layer_rows(xb, in_gamma3, w_in, conv_cache, rec_cache, slot_sb, conv_w, gate_params, norm_w, w_out, moe_fn,
                       n_local_experts, dv_full, rg_tp, rg_v, ar_dtype, state_vk)
    nisa.dma_copy(dst=y, src=yb, dge_mode=DGE)
    return y, conv_cache, rec_cache


def dn_layer_rows(xb, in_gamma3, w_in, conv_cache, rec_cache, slot_sb, conv_w, gate_params, norm_w, w_out, moe_fn,
                  n_local_experts, dv_full, rg_tp, rg_v, ar_dtype=nl.float32, state_vk=False):
    """_dn_layer on rows in SBUF: xb [N, H] bf16 (the layer input) and slot_sb [N, 1] int32 in SBUF, returns the layer
    output [N, H] bf16 in SBUF (a multi-layer kernel keeps the residual stream there). rg_tp / rg_v: ReplicaGroups."""
    N, H = xb.shape
    # ---- input_layernorm ----
    hn = nl.ndarray((N, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    rms_norm_rows(xb, in_gamma3, hn)

    # ---- DeltaNet mixer (v4 body) + mixer all-reduce ----
    mix = dn_mixer_rows(hn, w_in, conv_cache, rec_cache, slot_sb, conv_w, gate_params, norm_w, w_out, dv_full, rg_v,
                        ar_dtype, state_vk)
    return decode_layer_tail(xb, mix, moe_fn, rg_tp, n_local_experts)


def dn_mixer_rows(hn, w_in, conv_cache, rec_cache, slot_sb, conv_w, gate_params, norm_w, w_out, dv_full, rg_v,
                  ar_dtype=nl.float32, state_vk=False):
    """The DeltaNet mixer (v4 body) on the normed rows hn [N, H] bf16 (SBUF): returns this rank's mixer partial
    [N, H] ar_dtype in private_hbm (the source of the mixer collective)."""
    mix = nl.ndarray(hn.shape, dtype=ar_dtype, buffer=nl.private_hbm)
    deltanet_decode_v4_body(hn, w_in, conv_cache, rec_cache, slot_sb, conv_w, gate_params, norm_w, w_out, mix,
                            dv_full, rg_v, state_vk=state_vk)
    return mix


def mxfp4_moe_fn(post_gamma3, router_w, local_ids, wg, sg, wd, sd, sh_gu, sh_d, sh_g, top_k):
    """decode_layer_tail's MoE step for the MXFP4 W4A4 block: moe_fn(h1_hbm, out, aff_out, mesh) runs _moe_block
    (post-attention norm, router, routed + gated shared experts, in-kernel all-reduce over mesh) into out.
    With xqdq [N, H] bf16 (the giga kernel's sequence-parallel path), h1_hbm is the normed rows and xqdq their MXFP4
    QDQ: no norm and no x QDQ in the block (the router stays); mesh None leaves the partial in out."""
    from .mxfp4_moe_block import _moe_block  # lazy: a branch without the MX modules still imports this file

    def moe_fn(h1_hbm, out, aff_out, mesh, xqdq=None):
        _moe_block(h1_hbm, post_gamma3 if xqdq is None else None, router_w, local_ids, wg, sg, wd, sd, sh_gu, sh_d,
                   sh_g, top_k, mesh, xqdq=xqdq, out=out, aff_out=aff_out)
    return moe_fn


def decode_layer_tail(xb, mix, moe_fn, rg_tp, n_local_experts):
    """The part of a decoder layer after its mixer, shared by the DeltaNet and the attention layer kernels and by both
    chips: the mixer all-reduce, h1 = x + bf16(mix), the MoE block on h1 with its all-reduce, y = h1 + bf16(moe).
    xb [N, H] bf16 (SBUF): the layer input; mix [N, H] fp32 (private_hbm): this rank's mixer partial; moe_fn(h1_hbm,
    out, aff_out, mesh): the MoE block (e.g. mxfp4_moe_fn), writing the all-reduced [N, H] fp32 into out and the local
    affinities [N, n_local_experts] fp32 into aff_out. Returns the layer output [N, H] bf16 in SBUF.
    A bf16 mix (ar_bf16 of the layer kernels) makes both all-reduces bf16: the partials are rounded to bf16 and summed
    by a bf16 all-reduce (half the bytes; the sums round in bf16, unlike the model's fp32 sum and one bf16 rounding),
    and out is bf16."""
    N, H = xb.shape
    E_L = n_local_experts
    f32, bf16 = nl.float32, nl.bfloat16
    adt = mix.dtype
    mix_red = nl.ndarray((N, H), dtype=adt, buffer=nl.private_hbm)
    ncc.all_reduce(srcs=[mix], dsts=[mix_red], replica_group=rg_tp, op=nl.add)

    # ---- h1 = x + bf16(mix) ----
    mb = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
    if adt == bf16:
        nisa.dma_copy(dst=mb, src=mix_red, dge_mode=DGE)
    else:
        mr = nl.ndarray((N, H), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=mr, src=mix_red, dge_mode=DGE)
        nisa.tensor_copy(dst=mb, src=mr)
    h1 = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=h1, data1=xb, data2=mb, op=nl.add)
    h1_hbm = nl.ndarray((N, H), dtype=bf16, buffer=nl.private_hbm)
    nisa.dma_copy(dst=h1_hbm, src=h1, dge_mode=DGE)

    # ---- MoE block + MoE all-reduce (in _moe_block) ----
    moe = nl.ndarray((N, H), dtype=adt, buffer=nl.private_hbm)
    aff = nl.ndarray((N, E_L), dtype=f32, buffer=nl.private_hbm)
    moe_fn(h1_hbm, moe, aff, rg_tp)

    # ---- y = h1 + bf16(moe) ----
    mob = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
    if adt == bf16:
        nisa.dma_copy(dst=mob, src=moe, dge_mode=DGE)
    else:
        mo = nl.ndarray((N, H), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=mo, src=moe, dge_mode=DGE)
        nisa.tensor_copy(dst=mob, src=mo)
    yb = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=yb, data1=h1, data2=mob, op=nl.add)
    return yb
