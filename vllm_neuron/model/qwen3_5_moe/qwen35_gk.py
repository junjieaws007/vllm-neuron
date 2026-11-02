# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.5 decode giga kernel (step M3 E1): all decoder layers of a decode step as one NKI kernel at LNC1 (one
program, TP128), with the residual stream kept in SBUF between layers. Both checkpoints: MXFP4 W4A4 (trn3, the MXFP4
MoE block) and bf16 (trn2, the bf16 MoE block, bf16_moe_block.py).

Each layer runs the body of its layer kernel unchanged (dn_layer_kernel.dn_layer_rows for a DeltaNet layer,
attn_layer_kernel.attn_layer_rows for a full-attention layer, both ending in decode_layer_tail), so the kernel computes
the same values in the same order as the per-layer kernels. Weights come from the [L, ...] GK stacks (row li of all
layers, row lt of the layer's type); the per-layer caches (DeltaNet conv / recurrent, attention K / V) are explicit
keyword slots, updated in place and returned so that the graph aliases them (the GPT-OSS giga kernel passes its K / V
the same way), so the signature is generated for the layer pattern (make_qwen35_decode_gk). The bf16 routed experts are
not stacked (Qwen3_5MoeForCausalLM.gk_stack_keys): they are keyword slots too, one pair per layer.

Inputs:
  x [N, H] bf16: the residual stream after the embedding;
  the GK stacks (Qwen3_5MoeModel.gk_decode_inputs: in_g3, post_g3, router_w, wg, sg, wd, sd, sh_gu, sh_d, sh_g over all
  layers, without wg, sg, wd, sd for bf16; dn_w_in, dn_conv_w, dn_gate_params, dn_norm_w, dn_w_out over the DeltaNet layers; at_qkv, at_gate, at_o,
  at_qn1, at_kn1, at_kn over the attention layers);
  per step: local_ids [1, E_L] fp32 (or [1, L * E_L], one row per layer, under an expert permutation; bf16 only), dn_slots [N, 1] int32 (the DeltaNet state slots, out of range for pad rows), and
  for the attention layers cos_hf / sin_hf [N, RD], cos_k / sin_k / bt_g / mask (the row group's), kv_slots [N, 1]
  int32, g [1, 1] int32 (the row group), as qwen35_attn_layer_kernel takes them; with kv_mesh (KV data parallel
  attention, attn_layer_kernel.attn_mixer_rows kvdp) also kvdp_rank [1] uint32, bt_kv / mask_kv (the rank's KVDP slice
  of the group's rows);
  conv_<i> / rec_<i> (DeltaNet layer i), k_<j> / v_<j> (attention layer j): the caches;
  bf16 only: wgu_<l> [E_L, H, 2I] / wd_<l> [E_L, I, H] bf16, layer l's local routed experts.
Outputs: y [N, H] bf16 (the last layer's output, before the final norm), then every cache in slot order.

sp=True (sequence-parallel residual, N == the TP group size): each rank keeps one row of the residual stream (the row of
its position in the group, sp_row [1, 1] int32), as [128, H/128] across the partitions. Per layer: the input norm of
the row, an all-gather of the normed rows for the mixer, a reduce-scatter of the mixer partial, the residual add, the
post-attention norm and the MXFP4 QDQ of the row, one all-gather of normed | QDQ rows for the MoE block (no norm or x
QDQ there; bf16: no QDQ, an all-gather of the normed rows), a reduce-scatter of the MoE partial and the residual add; y is all-gathered at the end. The collectives
cost about what the two all-reduces do; the row-wise work runs on 1/128 of the elements. Same ops per element as
sp=False except the norms' sums of squares and the collectives' sums, which may round differently.
"""

import contextlib
import linecache

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from .attn_layer_kernel import HWDGE, attn_layer_rows, attn_mixer_rows
from .bf16_moe_block import bf16_moe_fn
from .deltanet_decode import DGE
from .dn_layer_kernel import dn_layer_rows, dn_mixer_rows, mxfp4_moe_fn
from .moe_block_common import rms_norm_shard

ALL_KEYS = ("in_g3", "post_g3", "router_w", "wg", "sg", "wd", "sd", "sh_gu", "sh_d", "sh_g")
BF16_ALL_KEYS = ("in_g3", "post_g3", "router_w", "sh_gu", "sh_d", "sh_g")  # the bf16 routed experts are per-layer slots
DN_KEYS = ("dn_w_in", "dn_conv_w", "dn_gate_params", "dn_norm_w", "dn_w_out")
AT_KEYS = ("at_qkv", "at_gate", "at_o", "at_qn1", "at_kn1", "at_kn")
STEP_KEYS = ("local_ids", "dn_slots", "cos_hf", "sin_hf", "cos_k", "sin_k", "bt_g", "mask", "kv_slots", "g")
KVDP_KEYS = ("kvdp_rank", "bt_kv", "mask_kv")  # per-step inputs of the KV data parallel attention (keyword, optional)
_KERNELS = {}


@contextlib.contextmanager
def _op_name_scope(prefix):
    """Prefix every named op traced inside the scope. nki's tracer rejects a duplicate op name, and nkilib's core
    attention kernels give some DMAs and buffers fixed names, so a second attention layer in one kernel fails to trace
    (the GPT-OSS giga kernel carries forked kernels with name scopes instead). Patches the tracer context's setup_loc
    for the duration (a private API: without it, the scope does nothing)."""
    try:
        from nki._backends.mlir_tracer.context import MLIRTracerContext as ctx_cls
    except ImportError:
        ctx_cls = None
    orig = getattr(ctx_cls, "setup_loc", None)
    if orig is None:
        yield
        return

    def setup_loc(self, name=None):
        return orig(self, f"{prefix}{name}" if name else name)

    ctx_cls.setup_loc = setup_loc
    try:
        yield
    finally:
        ctx_cls.setup_loc = orig


def _kvdp(step, kv_mesh, kv_a2a):
    """The kvdp argument of attn_mixer_rows (None: row-group attention)."""
    if kv_mesh is None:
        return None
    return (kv_mesh, step["kvdp_rank"], step["bt_kv"], step["mask_kv"], kv_a2a)


def _gk_body(layer_types, x, w, step, conv, rec, kc, vc, experts, dv_full, tp_mesh, v_mesh, softmax_scale, top_k,
             ar_bf16, sp=False, sp_row=None, kv_mesh=None, kv_a2a=True, state_vk=False, router_after_mix=False):
    """experts: None (MXFP4: the routed experts are rows of the wg / sg / wd / sd stacks) or the bf16 routed experts,
    one (wgu, wd) per layer."""
    if sp:  # sp == "exact": the row norms bit-identical to sp=False (rms_norm_shard exact=True; for tests)
        return _gk_body_sp(layer_types, x, w, step, conv, rec, kc, vc, experts, dv_full, tp_mesh, v_mesh,
                           softmax_scale, top_k, ar_bf16, sp_row, exact=sp == "exact", kvdp=_kvdp(step, kv_mesh, kv_a2a),
                           state_vk=state_vk, router_after_mix=router_after_mix)
    assert not router_after_mix, "router_after_mix: sequence-parallel residual (sp) only"
    N, H = x.shape
    assert nl.num_programs(0) == 1 and N <= 128 and N % 4 == 0, "LNC1: one program, rows on the partitions"
    ar_dtype = nl.bfloat16 if ar_bf16 else nl.float32
    rg_tp = ncc.ReplicaGroup([list(cell) for cell in tp_mesh])
    rg_v = ncc.ReplicaGroup([list(cell) for cell in v_mesh]) if v_mesh is not None else None
    n_local = w["wg"].shape[1] if experts is None else experts[0][0].shape[0]
    xb = nl.ndarray((N, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xb, src=x, dge_mode=DGE)
    slot_sb = nl.ndarray((N, 1), dtype=nl.int32, buffer=nl.sbuf)
    if conv:
        nisa.dma_copy(dst=slot_sb, src=step["dn_slots"], dge_mode=DGE)
    i_dn = i_at = 0
    for li, typ in enumerate(layer_types):
        moe_fn = _layer_moe_fn(w, step, experts, li, top_k)
        with _op_name_scope(f"L{li}_"):  # unique op names per layer
            if typ == "dn":
                t = i_dn
                xb = dn_layer_rows(xb, w["in_g3"][li], w["dn_w_in"][t], conv[t], rec[t], slot_sb,
                                   w["dn_conv_w"][t], w["dn_gate_params"][t], w["dn_norm_w"][t], w["dn_w_out"][t],
                                   moe_fn, n_local, dv_full, rg_tp, rg_v, ar_dtype, state_vk)
                i_dn += 1
            else:
                t = i_at
                kcache, vcache = _caches_3d(kc[t], vc[t])
                xb = attn_layer_rows(xb, w["in_g3"][li], w["at_qkv"][t], w["at_gate"][t], w["at_o"][t],
                                     w["at_qn1"][t], w["at_kn1"][t], w["at_kn"][t], step["cos_hf"], step["sin_hf"],
                                     step["cos_k"], step["sin_k"], step["bt_g"], step["mask"], kcache, vcache,
                                     step["kv_slots"], step["g"], moe_fn, n_local, rg_tp, softmax_scale, ar_dtype,
                                     kvdp=_kvdp(step, kv_mesh, kv_a2a))
                i_at += 1
    y = nl.ndarray((N, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=y, src=xb, dge_mode=DGE)
    return (y, *conv, *rec, *kc, *vc)


def _layer_moe_fn(w, step, experts, li, top_k):
    """Layer li's MoE step: the MXFP4 block on rows of the expert stacks (experts None) or the bf16 block on layer li's
    routed experts."""
    lids = step["local_ids"]
    if experts is None:
        return mxfp4_moe_fn(*(w[k][li] for k in ("post_g3", "router_w")), lids,
                            *(w[k][li] for k in ("wg", "sg", "wd", "sd", "sh_gu", "sh_d", "sh_g")), top_k)
    E_L = experts[li][0].shape[0]
    # local_ids [1, E_L] (every layer's) or [1, L * E_L] (expert permutation: layer li's ids at li * E_L)
    return bf16_moe_fn(*(w[k][li] for k in ("post_g3", "router_w")), lids, *experts[li],
                       *(w[k][li] for k in ("sh_gu", "sh_d", "sh_g")), top_k,
                       lid_offset=li * E_L if lids.shape[1] > E_L else 0)


def _caches_3d(kcache, vcache):
    if len(kcache.shape) == 4:  # [nb, 1, blk, D] as the model holds them: kernel-side 3-D views
        nb, _, blk, D = kcache.shape
        return kcache.reshape((nb, blk, D)), vcache.reshape((nb, blk, D))
    return kcache, vcache


def _add_row(a_sh, b_row):
    """a_sh + bf16(b_row): a_sh [P, C] bf16 (SBUF), b_row [1, P * C] (HBM, fp32 or bf16) -> [P, C] bf16 (SBUF), the
    residual add of decode_layer_tail on one row."""
    P, C = a_sh.shape
    bf16 = nl.bfloat16
    b = nl.ndarray((P, C), dtype=bf16, buffer=nl.sbuf)
    if b_row.dtype == bf16:
        nisa.dma_copy(dst=b, src=b_row.reshape((P, C)), dge_mode=DGE)
    else:
        bf = nl.ndarray((P, C), dtype=b_row.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=bf, src=b_row.reshape((P, C)), dge_mode=DGE)
        nisa.tensor_copy(dst=b, src=bf)
    out = nl.ndarray((P, C), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=out, data1=a_sh, data2=b, op=nl.add)
    return out


def _sp_norm_gather(x_sh, gamma3, rg, N, exact):
    """input_layernorm of this rank's row, all-gathered: [N, H] bf16 normed rows (private_hbm)."""
    P, C = x_sh.shape
    hn_sh = nl.ndarray((P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    rms_norm_shard(x_sh, gamma3, hn_sh, exact)
    row = nl.ndarray((1, P * C), dtype=nl.bfloat16, buffer=nl.private_hbm)
    nisa.dma_copy(dst=row.reshape((P, C)), src=hn_sh, dge_mode=DGE)
    full = nl.ndarray((N, P * C), dtype=nl.bfloat16, buffer=nl.private_hbm)
    ncc.all_gather(srcs=[row], dsts=[full], replica_group=rg, collective_dim=0)
    return full


def _sp_tail(x_sh, mix, moe_fn, post_gamma3, rg, n_local, exact, bf16_moe=False, router_after_mix=False):
    """decode_layer_tail with the residual row of this rank: reduce-scatter of the mixer partial mix [N, H], h1 = x +
    bf16(mix), post-attention norm + MXFP4 QDQ of the row, one all-gather of normed | QDQ, the MoE block on the gathered
    rows (no norm or x QDQ), reduce-scatter of its partial, y = h1 + bf16(moe). Returns y's row [P, C] bf16 (SBUF).
    bf16_moe: the bf16 MoE block (no QDQ): one all-gather of the normed rows. router_after_mix (bf16_moe only): the
    router weight load waits for mix to be written."""
    N, H = mix.shape
    P, C = x_sh.shape
    adt, bf16 = mix.dtype, nl.bfloat16
    mix_row = nl.ndarray((1, H), dtype=adt, buffer=nl.private_hbm)
    ncc.reduce_scatter(srcs=[mix], dsts=[mix_row], replica_group=rg, op=nl.add, collective_dim=0)
    h1 = _add_row(x_sh, mix_row)
    normed = nl.ndarray((P, C), dtype=bf16, buffer=nl.sbuf)
    rms_norm_shard(h1, post_gamma3, normed, exact)
    part = nl.ndarray((N, H), dtype=adt, buffer=nl.private_hbm)
    aff = nl.ndarray((N, n_local), dtype=nl.float32, buffer=nl.private_hbm)
    if bf16_moe:
        row = nl.ndarray((1, H), dtype=bf16, buffer=nl.private_hbm)
        nisa.dma_copy(dst=row.reshape((P, C)), src=normed, dge_mode=DGE)
        full = nl.ndarray((N, H), dtype=bf16, buffer=nl.private_hbm)
        ncc.all_gather(srcs=[row], dsts=[full], replica_group=rg, collective_dim=0)
        moe_fn(full, part, aff, None, normed=True, router_after=mix if router_after_mix else None)
    else:
        from .mxfp4_moe_tkg import _qdq_rows_inplace  # lazy: a branch without the MX modules still imports this file

        xq = nl.ndarray((P, C), dtype=bf16, buffer=nl.sbuf)  # Quark MXFP4 QDQ: one 32-group per partition
        nisa.tensor_copy(dst=xq, src=normed)
        _qdq_rows_inplace(xq, P, C)
        pk = nl.ndarray((1, 2 * H), dtype=bf16, buffer=nl.private_hbm)  # normed | QDQ, one all-gather
        pk3 = pk.reshape((2, P, C))
        nisa.dma_copy(dst=pk3[0], src=normed, dge_mode=DGE)
        nisa.dma_copy(dst=pk3[1], src=xq, dge_mode=DGE)
        full = nl.ndarray((N, 2 * H), dtype=bf16, buffer=nl.private_hbm)
        ncc.all_gather(srcs=[pk], dsts=[full], replica_group=rg, collective_dim=0)
        moe_fn(full[:, 0:H], part, aff, None, xqdq=full[:, H:2 * H])
    moe_row = nl.ndarray((1, H), dtype=adt, buffer=nl.private_hbm)
    ncc.reduce_scatter(srcs=[part], dsts=[moe_row], replica_group=rg, op=nl.add, collective_dim=0)
    return _add_row(h1, moe_row)


def _gk_body_sp(layer_types, x, w, step, conv, rec, kc, vc, experts, dv_full, tp_mesh, v_mesh, softmax_scale, top_k,
                ar_bf16, sp_row, exact=False, kvdp=None, state_vk=False, router_after_mix=False):
    N, H = x.shape
    assert nl.num_programs(0) == 1 and len(tp_mesh) == 1 and N == len(tp_mesh[0]) and H % 128 == 0, \
        "sequence-parallel residual: LNC1, one TP group, one row per rank"
    P, C = 128, H // 128
    ar_dtype = nl.bfloat16 if ar_bf16 else nl.float32
    rg_tp = ncc.ReplicaGroup([list(cell) for cell in tp_mesh])
    rg_v = ncc.ReplicaGroup([list(cell) for cell in v_mesh]) if v_mesh is not None else None
    n_local = w["wg"].shape[1] if experts is None else experts[0][0].shape[0]
    row_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=row_sb, src=sp_row)
    x_sh = nl.ndarray((P, C), dtype=nl.bfloat16, buffer=nl.sbuf)  # x[sp_row] across the partitions
    nisa.dma_copy(dst=x_sh, src=x.reshape((N, P, C)).ap(pattern=[[C, P], [1, C]], offset=0, scalar_offset=row_sb,
                                                         indirect_dim=0), dge_mode=HWDGE)
    slot_sb = nl.ndarray((N, 1), dtype=nl.int32, buffer=nl.sbuf)
    if conv:
        nisa.dma_copy(dst=slot_sb, src=step["dn_slots"], dge_mode=DGE)
    assert experts is not None or not router_after_mix, "router_after_mix: bf16 MoE only"
    i_dn = i_at = 0
    for li, typ in enumerate(layer_types):
        moe_fn = _layer_moe_fn(w, step, experts, li, top_k)
        with _op_name_scope(f"L{li}_"):  # unique op names per layer
            hn_hbm = _sp_norm_gather(x_sh, w["in_g3"][li], rg_tp, N, exact)
            if typ == "dn":
                t = i_dn
                hn = nl.ndarray((N, H), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=hn, src=hn_hbm, dge_mode=DGE)
                mix = dn_mixer_rows(hn, w["dn_w_in"][t], conv[t], rec[t], slot_sb, w["dn_conv_w"][t],
                                    w["dn_gate_params"][t], w["dn_norm_w"][t], w["dn_w_out"][t], dv_full, rg_v,
                                    ar_dtype, state_vk)
                i_dn += 1
            else:
                t = i_at
                kcache, vcache = _caches_3d(kc[t], vc[t])
                mix = attn_mixer_rows(None, None, w["at_qkv"][t], w["at_gate"][t], w["at_o"][t], w["at_qn1"][t],
                                      w["at_kn1"][t], w["at_kn"][t], step["cos_hf"], step["sin_hf"], step["cos_k"],
                                      step["sin_k"], step["bt_g"], step["mask"], kcache, vcache, step["kv_slots"],
                                      step["g"], softmax_scale, ar_dtype, hn_hbm=hn_hbm, kvdp=kvdp)
                i_at += 1
            x_sh = _sp_tail(x_sh, mix, moe_fn, w["post_g3"][li], rg_tp, n_local, exact, experts is not None,
                            router_after_mix)
    row = nl.ndarray((1, H), dtype=nl.bfloat16, buffer=nl.private_hbm)
    nisa.dma_copy(dst=row.reshape((P, C)), src=x_sh, dge_mode=DGE)
    yg = nl.ndarray((N, H), dtype=nl.bfloat16, buffer=nl.private_hbm)
    ncc.all_gather(srcs=[row], dsts=[yg], replica_group=rg_tp, collective_dim=0)
    y = nl.ndarray((N, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=y, src=yg, dge_mode=DGE)
    return (y, *conv, *rec, *kc, *vc)


def gk_all_keys(bf16):
    """The all-layer GK stack keys that the giga kernel takes (the MXFP4 or the bf16 checkpoint)."""
    return BF16_ALL_KEYS if bf16 else ALL_KEYS


def make_qwen35_decode_gk(layer_types, bf16=False):
    """The @nki.jit giga kernel for a layer pattern (a tuple of "dn" / "attn", one per decoder layer), with one keyword
    slot per cache (cached per pattern). Call it as qwen35_decode_gk(x, **gk_stacks, **step, **caches, dv_full=...,
    tp_mesh=..., v_mesh=..., softmax_scale=..., top_k=..., ar_bf16=...). bf16: the bf16 MoE block, with the routed
    experts of layer l in the slots wgu_<l> / wd_<l>. Add sp=True, sp_row=... for the sequence-parallel residual and
    kv_mesh=... (the KVDP rank tuples), kv_a2a for the KV data parallel attention and state_vk for the transposed
    DeltaNet recurrent-state caches."""
    layer_types = tuple(layer_types)
    if (layer_types, bf16) in _KERNELS:
        return _KERNELS[(layer_types, bf16)]
    n_dn, n_at = layer_types.count("dn"), layer_types.count("attn")
    assert n_dn + n_at == len(layer_types)
    conv = [f"conv_{i}" for i in range(n_dn)]
    rec = [f"rec_{i}" for i in range(n_dn)]
    kk = [f"k_{j}" for j in range(n_at)]
    vv = [f"v_{j}" for j in range(n_at)]
    ek = [f"{k}_{li}" for li in range(len(layer_types)) for k in ("wgu", "wd")] if bf16 else []
    wkeys = gk_all_keys(bf16) + (DN_KEYS if n_dn else ()) + (AT_KEYS if n_at else ())
    params = ["x", *wkeys, *STEP_KEYS, *conv, *rec, *kk, *vv, *ek]
    step_keys = STEP_KEYS + KVDP_KEYS
    experts = "[" + ", ".join(f"({ek[2 * li]}, {ek[2 * li + 1]})" for li in range(len(layer_types))) + "]" if bf16 \
        else "None"
    src = (
        f"def qwen35_decode_gk({', '.join(params)}, sp_row=None, dv_full=None, tp_mesh=None, v_mesh=None, "
        f"softmax_scale=1.0, top_k=10, ar_bf16=False, sp=False, kv_mesh=None, kv_a2a=True, state_vk=False, "
        f"router_after_mix=False, "
        f"{', '.join(f'{k}=None' for k in KVDP_KEYS)}):\n"
        f"    return _gk_body(LAYER_TYPES, x, dict({', '.join(f'{k}={k}' for k in wkeys)}), "
        f"dict({', '.join(f'{k}={k}' for k in step_keys)}), [{', '.join(conv)}], [{', '.join(rec)}], "
        f"[{', '.join(kk)}], [{', '.join(vv)}], {experts}, dv_full, tp_mesh, v_mesh, softmax_scale, top_k, ar_bf16, "
        f"sp, sp_row, kv_mesh, kv_a2a, state_vk, router_after_mix)\n"
    )
    fname = f"<qwen35_decode_gk {len(layer_types)}L{' bf16' if bf16 else ''} {abs(hash(layer_types)):x}>"
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)  # source for tracebacks / inspect
    ns = {"_gk_body": _gk_body, "LAYER_TYPES": layer_types}
    exec(compile(src, fname, "exec"), ns)
    kernel = nki.jit(ns["qwen35_decode_gk"])
    _KERNELS[(layer_types, bf16)] = kernel
    return kernel
