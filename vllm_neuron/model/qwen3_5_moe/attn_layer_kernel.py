# SPDX-License-Identifier: Apache-2.0
"""One Qwen3.5 full-attention decoder layer of the MXFP4 W4A4 decode as one NKI kernel (LNC1, one program, TP128 with
decode row groups): step M2 of the decode giga kernel (reports/research/gk-m2-attention-body.md).

It computes Qwen3_5MoeDecoderLayer.forward on a decode batch with the attention row groups
(Qwen3_5MoeAttention.forward_decode, G groups of R = N / G rows), in the same dtypes and order:
  hn   = input_layernorm(x)                                   (rms_norm_rows)
  rows of this rank's group g: X_g = hn[g R:(g + 1) R]        (one DMA at a register offset, as row_block_kernel)
  attn = attention_block_tkg(X_g, ...)                        (the kernel's own QKV projection, QK norm and RoPE;
                                                               update_cache=False; the prior K/V from the caches)
  part = bf16(bf16(attn * sigmoid(bf16(X_g @ w_gate))) @ w_o)  (output gate and o_proj, bf16 as XLA computes them)
  mix  = part in rows [g R, (g + 1) R) of a zero [N, H] fp32   (the all-reduce over all ranks sums each row once)
  K/V of all N rows, as forward_decode computes them for the cache write: k = rope(k_norm(bf16(hn @ W_k))),
  v = bf16(hn @ W_v), written to the caches at slots[n] (rows on partitions, d = 256 in the free dim; a pad slot is
  out of range and skipped), after the attention call, which reads the prior positions only
  then decode_layer_tail: all-reduce, h1 = x + bf16(mix), _moe_block with its all-reduce, y = h1 + bf16(moe).

Inputs: x [N, H] bf16; in_gamma3 / post_gamma3 [3, H] bf16 (split_gamma_bf16x3 of 1 + w); w_qkv [H, 3 D] bf16
(q | k | v of this rank's one q head and one kv head: the decode kernel's W_qkv); w_gate [H, D] bf16; w_o [D, H] bf16;
qn_w1 / kn_w1 [D, 1] bf16 (1 + q_norm / k_norm weight); kn_w [1, D] bf16 (k_norm weight, for the cache K); cos_hf /
sin_hf [N, RD] bf16 (the HF rotary tables, RD = rotary dims); the group's control rows, computed once per step outside:
cos_k_g / sin_k_g [RD / 2, R, 1] (decode_rope_tables), bt_g [R, nblk] int32, mask_g [S_ctx, R, 1, 1]; k_cache /
v_cache [nb, blk, D] bf16; slots [N, 1] int32 (pad: nb * blk); g [1, 1] int32; the mxfp4_moe_block_kernel inputs.
tp_mesh: the replica groups (rank tuples) of the all-reduces (all ranks). softmax_scale: D ** -0.5.
Outputs: y [N, H] bf16, then k_cache and v_cache (updated in place).
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nkilib.experimental.transformer.attention_block_tkg import attention_block_tkg
from nkilib.experimental.transformer.attention_block_tkg_sharding import KVDPCollectiveMode
from nkilib.core.utils.common_types import QuantizationType

from .deltanet_decode import ACT, DGE
from .dn_layer_kernel import decode_layer_tail, mxfp4_moe_fn
from .moe_block_common import NORM_EPS, rms_norm_rows
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

HWDGE = nisa.dge_mode.hwdge
# The fp8 KV cache clamp is the largest finite value of the fp8 type of the target: 240 on trn2 (e4m3), 448 on
# trn3 (e4m3fn). A value above 240 does not fit in the trn2 e4m3 type.
FP8_KV_MAX = FP8_CLAMP_MAX
FP8_KV_SCALE = 1.0  # the static K / V scale of the fp8 KV cache (model_bf16.check_fp8_kv_scale refuses another)
NC = 512  # fp32 columns per PSUM bank


def _rows_transposed(src, n):
    """[n, H] bf16 (SBUF, rows on partitions) -> [128, H / 128, n] (H on partitions), by exact PE transposes, 8 per
    PSUM bank."""
    H = src.shape[1]
    HT = H // 128
    dst = nl.ndarray((128, HT, n), dtype=nl.bfloat16, buffer=nl.sbuf)
    TB = 8
    for j0 in range(0, HT, TB):
        tb = min(TB, HT - j0)
        pt = nl.ndarray((128, tb, n), dtype=nl.bfloat16, buffer=nl.psum)
        for k in range(tb):
            nisa.nc_transpose(dst=pt[:, k, :], data=src[:, (j0 + k) * 128:(j0 + k + 1) * 128],
                              engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=dst[:, j0:j0 + tb, :], src=pt, engine=ACT)
    return dst


def _project(srcT, w_sb, c0, cw, n):
    """bf16(src @ w[:, c0:c0 + cw]) [n, cw] (fp32 PSUM accumulation over the H tiles; cw <= 512): srcT [128, HT, n]
    stationary, w_sb [128, HT, C] moving."""
    HT = srcT.shape[1]
    pp = nl.ndarray((n, cw), dtype=nl.float32, buffer=nl.psum)
    for j in range(HT):
        nisa.nc_matmul(dst=pp, stationary=srcT[:, j, :], moving=w_sb[:, j, c0:c0 + cw], accumulate=j > 0)
    out = nl.ndarray((n, cw), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=pp, engine=ACT)
    return out


@nki.jit
def qwen35_attn_layer_kernel(x, in_gamma3, w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w, cos_hf, sin_hf, cos_k_g, sin_k_g,
                             bt_g, mask_g, k_cache, v_cache, slots, g, post_gamma3, router_w, local_ids, wg, sg, wd,
                             sd, sh_gu, sh_d, sh_g, tp_mesh, softmax_scale, top_k=10, li=None, lt=None,
                             ar_bf16=False, kv_mesh=None, kvdp_rank=None, bt_kv=None, mask_kv=None, kv_a2a=False):
    # kv_mesh (rank tuples of the KVDP groups), kvdp_rank / bt_kv / mask_kv, kv_a2a: KV data parallelism
    # (attn_mixer_rows kvdp)
    if li is not None:  # GK stacks [L, ...]: this layer's rows (li among all layers, lt among the attention layers)
        in_gamma3, post_gamma3, router_w, wg, sg, wd, sd, sh_gu, sh_d, sh_g = (
            t[li] for t in (in_gamma3, post_gamma3, router_w, wg, sg, wd, sd, sh_gu, sh_d, sh_g))
        w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w = (t[lt] for t in (w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w))
    moe_fn = mxfp4_moe_fn(post_gamma3, router_w, local_ids, wg, sg, wd, sd, sh_gu, sh_d, sh_g, top_k)
    return _attn_layer(x, in_gamma3, w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w, cos_hf, sin_hf, cos_k_g, sin_k_g, bt_g,
                       mask_g, k_cache, v_cache, slots, g, moe_fn, wg.shape[0], tp_mesh, softmax_scale,
                       nl.bfloat16 if ar_bf16 else nl.float32,
                       None if kv_mesh is None else (kv_mesh, kvdp_rank, bt_kv, mask_kv, kv_a2a))


@nki.jit
def qwen35_attn_layer_kernel_bf16(x, in_gamma3, w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w, cos_hf, sin_hf, cos_k_g,
                                  sin_k_g, bt_g, mask_g, k_cache, v_cache, slots, g, post_gamma3, router_w, local_ids,
                                  wgu, wd, sh_gu, sh_d, sh_g, tp_mesh, softmax_scale, top_k=10, li=None, lt=None,
                                  ar_bf16=False, kv_mesh=None, kvdp_rank=None, bt_kv=None, mask_kv=None, kv_a2a=False):
    """qwen35_attn_layer_kernel with the bf16 MoE block (bf16_moe_block.py, trn2): wgu [E_L, H, 2I] bf16 and
    wd [E_L, I, H] bf16 are the local experts' weights in the model layout. kv_mesh, kvdp_rank / bt_kv / mask_kv,
    kv_a2a: KV data parallelism, as qwen35_attn_layer_kernel."""
    from .bf16_moe_block import bf16_moe_fn

    if li is not None:  # GK stacks [L, ...]: this layer's rows (li among all layers, lt among the attention layers)
        in_gamma3, post_gamma3, router_w, sh_gu, sh_d, sh_g = (
            t[li] for t in (in_gamma3, post_gamma3, router_w, sh_gu, sh_d, sh_g))
        # the routed experts: a [L, E_L, ...] stack, or this layer's [E_L, ...] tensor (bf16 in the model)
        wgu, wd = (t[li] if len(t.shape) == 4 else t for t in (wgu, wd))
        w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w = (t[lt] for t in (w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w))
    moe_fn = bf16_moe_fn(post_gamma3, router_w, local_ids, wgu, wd, sh_gu, sh_d, sh_g, top_k)
    return _attn_layer(x, in_gamma3, w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w, cos_hf, sin_hf, cos_k_g, sin_k_g, bt_g,
                       mask_g, k_cache, v_cache, slots, g, moe_fn, wgu.shape[0], tp_mesh, softmax_scale,
                       nl.bfloat16 if ar_bf16 else nl.float32,
                       None if kv_mesh is None else (kv_mesh, kvdp_rank, bt_kv, mask_kv, kv_a2a))


def _attn_layer(x, in_gamma3, w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w, cos_hf, sin_hf, cos_k_g, sin_k_g, bt_g, mask_g,
                k_cache, v_cache, slots, g, moe_fn, n_local_experts, tp_mesh, softmax_scale, ar_dtype=nl.float32,
                kvdp=None):
    """The attention decode layer body shared by the MXFP4 and the bf16 kernels; moe_fn is the MoE step, ar_dtype
    the dtype of the two all-reduces (see decode_layer_tail) and kvdp the KV data parallelism (attn_mixer_rows)."""
    N, H = x.shape
    R = bt_g.shape[0]
    G = N // R
    D = w_gate.shape[1]
    RD = cos_hf.shape[1]
    assert nl.num_programs(0) == 1 and N <= 128 and N % 4 == 0 and G * R == N, "LNC1: one program, rows on partitions"
    assert w_qkv.shape == (H, 3 * D) and w_o.shape == (D, H) and D % 128 == 0 and RD % 2 == 0 and RD <= D
    # The caches as the model holds them, [nb, 1, blk, D] (one kv head) or [nb, blk, D]: the kernel updates them in
    # place and returns them, so they must be the graph's own tensors (a view, e.g. a squeeze, makes the graph copy
    # the whole cache back after the kernel). The 3-D views here are kernel-side reshapes, free.
    if len(k_cache.shape) == 4:
        assert k_cache.shape[1] == 1 and v_cache.shape[1] == 1, "one kv head per rank"
        nb, _, blk, _ = k_cache.shape
        kc3, vc3 = k_cache.reshape((nb, blk, D)), v_cache.reshape((nb, blk, D))
    else:
        nb, blk, _ = k_cache.shape
        kc3, vc3 = k_cache, v_cache
    bf16 = nl.bfloat16
    rg_tp = ncc.ReplicaGroup([list(cell) for cell in tp_mesh])
    y = nl.ndarray((N, H), dtype=bf16, buffer=nl.shared_hbm)
    xb = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xb, src=x, dge_mode=DGE)
    yb = attn_layer_rows(xb, in_gamma3, w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w, cos_hf, sin_hf, cos_k_g, sin_k_g, bt_g,
                         mask_g, kc3, vc3, slots, g, moe_fn, n_local_experts, rg_tp, softmax_scale, ar_dtype, kvdp)
    nisa.dma_copy(dst=y, src=yb, dge_mode=DGE)
    return y, k_cache, v_cache


def attn_layer_rows(xb, in_gamma3, w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w, cos_hf, sin_hf, cos_k_g, sin_k_g, bt_g,
                    mask_g, kc3, vc3, slots, g, moe_fn, n_local_experts, rg_tp, softmax_scale, ar_dtype=nl.float32,
                    kvdp=None):
    """_attn_layer on rows in SBUF: xb [N, H] bf16 (the layer input) in SBUF, kc3 / vc3 the caches as [nb, blk, D]
    (kernel-side views of the caller's tensors), returns the layer output [N, H] bf16 in SBUF."""
    mix = attn_mixer_rows(xb, in_gamma3, w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w, cos_hf, sin_hf, cos_k_g, sin_k_g,
                          bt_g, mask_g, kc3, vc3, slots, g, softmax_scale, ar_dtype, kvdp=kvdp)
    return decode_layer_tail(xb, mix, moe_fn, rg_tp, n_local_experts)


def attn_mixer_rows(xb, in_gamma3, w_qkv, w_gate, w_o, qn_w1, kn_w1, kn_w, cos_hf, sin_hf, cos_k_g, sin_k_g, bt_g,
                    mask_g, kc3, vc3, slots, g, softmax_scale, ar_dtype=nl.float32, hn_hbm=None, kvdp=None):
    """The attention mixer of attn_layer_rows (input norm, attention on the row group, K/V cache write): returns this
    rank's mixer partial [N, H] ar_dtype in private_hbm. With hn_hbm [N, H] bf16 (HBM: the normed rows, e.g. the giga
    kernel's all-gathered ones) xb and in_gamma3 are unused: no norm here.
    kvdp = (mesh, kvdp_rank, bt_kv, mask_kv, a2a): KV data parallelism inside the row group (attention_block_tkg
    KVDP). The K ranks of a group that share a kv head (mesh: their rank tuples) exchange their q heads, each runs the
    attention of R / K rows x K q heads (kvdp_rank [1] uint32: its position in its tuple, the rows
    kvdp_rank * R / K .. of the group; bt_kv [R / K, nblk] int32 and mask_kv [S_ctx, R / K, K, 1]: those rows'), and
    the outputs go back, so each rank still gets its q head for the group's R rows. The same math per (row, q head),
    with 1 / K of the prior K / V loads and K transposes per rank. a2a: all_to_all (else all_gather + slice)."""
    N, H = (xb if hn_hbm is None else hn_hbm).shape
    R = bt_g.shape[0]
    G = N // R
    D = w_gate.shape[1]
    RD = cos_hf.shape[1]
    HT = H // 128
    nb, blk, _ = kc3.shape
    f32, bf16 = nl.float32, nl.bfloat16
    # fp8 KV cache (vLLM --kv-cache-dtype fp8): static per-tensor scale 1.0 (the checkpoint has no k/v scales; vLLM's
    # GPU default). attention_block_tkg quantizes the active K/V and reads the fp8 prior with k_scale / v_scale; with
    # 1.0 no dequant correction is needed (softmax_scale and the output stay as they are).
    fp8_kv = kc3.dtype in (nl.float8_e4m3fn, nl.float8_e4m3)

    # ---- weights first (static descriptors) ----
    wqkv_sb = nl.ndarray((128, HT, 3 * D), dtype=bf16, buffer=nl.sbuf)  # the K | V columns are used here
    nisa.dma_copy(dst=wqkv_sb, src=w_qkv.reshape((HT, 128, 3 * D)).ap(
        pattern=[[3 * D, 128], [128 * 3 * D, HT], [1, 3 * D]], offset=0), dge_mode=DGE)
    wg_sb = nl.ndarray((128, HT, D), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wg_sb, src=w_gate.reshape((HT, 128, D)).ap(pattern=[[D, 128], [128 * D, HT], [1, D]], offset=0),
                  dge_mode=DGE)
    DT = D // 128
    wo_sb = nl.ndarray((128, DT, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wo_sb, src=w_o.reshape((DT, 128, H)).ap(pattern=[[H, 128], [128 * H, DT], [1, H]], offset=0),
                  dge_mode=DGE)

    # ---- input_layernorm; the group's rows at a register offset (dynamic APs must touch DRAM: stage hn) ----
    hn = nl.ndarray((N, H), dtype=bf16, buffer=nl.sbuf)
    if hn_hbm is None:
        rms_norm_rows(xb, in_gamma3, hn)
        hn_hbm = nl.ndarray((N, H), dtype=bf16, buffer=nl.private_hbm)
        nisa.dma_copy(dst=hn_hbm, src=hn, dge_mode=DGE)
    else:
        nisa.dma_copy(dst=hn, src=hn_hbm, dge_mode=DGE)
    g_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=g_sb, src=g)
    x_g = nl.ndarray((R, 1, H), dtype=bf16, buffer=nl.private_hbm)
    nisa.dma_copy(dst=x_g.reshape((R, H)), src=hn_hbm.reshape((G, R, H)).ap(
        pattern=[[H, R], [1, H]], offset=0, scalar_offset=g_sb, indirect_dim=0), dge_mode=HWDGE)

    # ---- attention on the group's rows (prior K/V from the caches; the active token's K/V from its projection) ----
    bt_a, mask_a, kv_args = bt_g, mask_g, {}
    if fp8_kv:
        one = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=one, value=FP8_KV_SCALE)
        kv_scale = nl.ndarray((1, 1), dtype=f32, buffer=nl.private_hbm)
        nisa.dma_copy(dst=kv_scale, src=one, dge_mode=DGE)
        kv_args.update(k_scale=kv_scale, v_scale=kv_scale)
    if kvdp is not None:  # the attention runs on this rank's R / K rows (its KVDP slice) with K q heads
        kv_mesh, kv_rank, bt_a, mask_a, a2a = kvdp
        kv_args.update(KVDP=len(kv_mesh[0]), KVDP_replica_group=ncc.ReplicaGroup([list(c) for c in kv_mesh]),
                       KVDP_rank=kv_rank, KVDP_collective_mode=KVDPCollectiveMode.ALL_TO_ALL if a2a else
                       KVDPCollectiveMode.ALL_GATHER_SLICE)
    attn, _, _ = attention_block_tkg(
        X=x_g, X_hidden_dim_actual=None, rmsnorm_X_enabled=False, rmsnorm_X_eps=None, rmsnorm_X_gamma=None,
        W_qkv=w_qkv, bias_qkv=None, quantization_type_qkv=QuantizationType.NONE, weight_dequant_scale_qkv=None,
        input_dequant_scale_qkv=None, rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=NORM_EPS,
        rmsnorm_QK_pre_rope_W_Q=qn_w1, rmsnorm_QK_pre_rope_W_K=kn_w1, cos=cos_k_g, sin=sin_k_g,
        rope_contiguous_layout=True, rmsnorm_QK_post_rope_enabled=False, rmsnorm_QK_post_rope_eps=0.0,
        rmsnorm_QK_post_rope_W_Q=None, rmsnorm_QK_post_rope_W_K=None, K_cache_transposed=False,
        active_blocks_table=bt_a, K_cache=kc3, V_cache=vc3, attention_mask=mask_a, sink=None,
        update_cache=False, kv_cache_update_idx=None, W_out=None, bias_out=None,
        quantization_type_out=QuantizationType.NONE, weight_dequant_scale_out=None, input_dequant_scale_out=None,
        transposed_out=False, out_in_sb=False, softmax_scale=softmax_scale, **kv_args)

    # ---- K/V of all rows for the cache write (as forward_decode): bf16 projection, k_norm, partial RoPE ----
    hT = _rows_transposed(hn, N)
    k = _project(hT, wqkv_sb, D, D, N)
    v = _project(hT, wqkv_sb, 2 * D, D, N)
    kf = nl.ndarray((N, D), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kf, src=k)
    sq = nl.ndarray((N, D), dtype=f32, buffer=nl.sbuf)
    ss = nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sq, op=nl.square, data=kf, reduce_op=nl.add, reduce_res=ss,
                    reduce_cmd=nisa.reduce_cmd.reset_reduce)
    r = nl.ndarray((N, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / D, bias=NORM_EPS)
    knw = nl.ndarray((N, D), dtype=f32, buffer=nl.sbuf)  # 1 + k_norm weight, broadcast to the rows (fp32, exact)
    knw_b = nl.ndarray((N, D), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=knw_b, src=kn_w.ap(pattern=[[0, N], [1, D]], offset=0), dge_mode=DGE)
    nisa.tensor_scalar(dst=knw, data=knw_b, op0=nl.add, operand0=1.0)
    kn = nl.ndarray((N, D), dtype=bf16, buffer=nl.sbuf)  # bf16((1 + w) * (k * r)), Qwen3_5MoeRMSNorm
    nisa.scalar_tensor_tensor(dst=kn, data=kf, op0=nl.multiply, operand0=r, op1=nl.multiply, operand1=knw)
    cs = nl.ndarray((N, RD), dtype=bf16, buffer=nl.sbuf)
    sn = nl.ndarray((N, RD), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs, src=cos_hf, dge_mode=DGE)
    nisa.dma_copy(dst=sn, src=sin_hf, dge_mode=DGE)
    half = RD // 2
    t1 = nl.ndarray((N, RD), dtype=bf16, buffer=nl.sbuf)  # bf16(k_rot * cos)
    nisa.tensor_tensor(dst=t1, data1=kn[:, 0:RD], data2=cs, op=nl.multiply)
    t2 = nl.ndarray((N, RD), dtype=bf16, buffer=nl.sbuf)  # bf16(rotate_half(k_rot) * sin): [-x2 * s1, x1 * s2]
    x2s = nl.ndarray((N, half), dtype=bf16, buffer=nl.sbuf)  # bf16(x2 * s1); its negation is exact
    nisa.tensor_tensor(dst=x2s, data1=kn[:, half:RD], data2=sn[:, 0:half], op=nl.multiply)
    nisa.tensor_scalar(dst=t2[:, 0:half], data=x2s, op0=nl.multiply, operand0=-1.0)  # not in place (aliasing trap)
    nisa.tensor_tensor(dst=t2[:, half:RD], data1=kn[:, 0:half], data2=sn[:, half:RD], op=nl.multiply)
    kc = nl.ndarray((N, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=kc[:, 0:RD], data1=t1, data2=t2, op=nl.add)
    if RD < D:
        nisa.tensor_copy(dst=kc[:, RD:D], src=kn[:, RD:D])

    # ---- gate + o_proj on the group's rows ----
    xg_sb = nl.ndarray((R, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xg_sb, src=x_g.reshape((R, H)), dge_mode=DGE)
    xgT = _rows_transposed(xg_sb, R)
    gl = _project(xgT, wg_sb, 0, D, R)  # bf16(X_g @ w_gate)
    gs = nl.ndarray((R, D), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=gs, op=nl.sigmoid, data=gl)
    at = nl.ndarray((R, D), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=at, src=attn.reshape((R, D)), dge_mode=DGE)
    a = nl.ndarray((R, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=a, data1=at, data2=gs, op=nl.multiply)
    aT = nl.ndarray((128, DT, R), dtype=bf16, buffer=nl.sbuf)
    paT = nl.ndarray((128, DT, R), dtype=bf16, buffer=nl.psum)
    for j in range(DT):
        nisa.nc_transpose(dst=paT[:, j, :], data=a[:, j * 128:(j + 1) * 128], engine=nisa.engine.tensor)
    nisa.tensor_copy(dst=aT, src=paT, engine=ACT)
    part = nl.ndarray((R, H), dtype=ar_dtype, buffer=nl.sbuf)  # (fp32 of) bf16(a @ w_o): XLA's bf16 o_proj output
    for n in range(H // NC):
        po = nl.ndarray((R, NC), dtype=f32, buffer=nl.psum)
        for j in range(DT):
            nisa.nc_matmul(dst=po, stationary=aT[:, j, :], moving=wo_sb[:, j, n * NC:(n + 1) * NC], accumulate=j > 0)
        pb = nl.ndarray((R, NC), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pb, src=po, engine=ACT)
        nisa.tensor_copy(dst=part[:, n * NC:(n + 1) * NC], src=pb)

    # ---- mix: zero rows, the group's rows at the register offset ----
    mix = nl.ndarray((N, H), dtype=ar_dtype, buffer=nl.private_hbm)
    zero = nl.ndarray((N, H), dtype=ar_dtype, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0, engine=nisa.engine.gpsimd)
    nisa.dma_copy(dst=mix, src=zero, dge_mode=DGE)
    nisa.dma_copy(dst=mix.reshape((G, R, H)).ap(pattern=[[H, R], [1, H]], offset=0, scalar_offset=g_sb,
                                                indirect_dim=0), src=part, dge_mode=HWDGE)

    # ---- K/V cache write at the slots, after the attention call (it reads the prior positions only) ----
    slot_sb = nl.ndarray((N, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slot_sb, src=slots, dge_mode=DGE)
    for cache, rows in ((kc3, kc), (vc3, v)):
        if fp8_kv:  # clamp to the e4m3 range (scale 1.0), then cast, as _write_kv_cache does in XLA
            cl = nl.ndarray((N, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=cl, data=rows, op0=nl.minimum, operand0=FP8_KV_MAX, op1=nl.maximum,
                               operand1=-FP8_KV_MAX)
            q8 = nl.ndarray((N, D), dtype=cache.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=q8, src=cl)
            rows = q8
        flat = cache.reshape((nb * blk, D))
        nisa.dma_copy(dst=flat.ap(pattern=[[D, N], [1, D]], offset=0, vector_offset=slot_sb, indirect_dim=0),
                      src=rows, oob_mode=nisa.oob_mode.skip)
    return mix
