# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.5 decode giga kernel (step M3 E1): all decoder layers of an MXFP4 W4A4 decode step as one NKI kernel at
LNC1 (one program, TP128), with the residual stream kept in SBUF between layers.

Each layer runs the body of its layer kernel unchanged (dn_layer_kernel.dn_layer_rows for a DeltaNet layer,
attn_layer_kernel.attn_layer_rows for a full-attention layer, both ending in decode_layer_tail), so the kernel computes
the same values in the same order as the per-layer kernels. Weights come from the [L, ...] GK stacks (row li of all
layers, row lt of the layer's type); the per-layer caches (DeltaNet conv / recurrent, attention K / V) are explicit
keyword slots, updated in place and returned so that the graph aliases them (the GPT-OSS giga kernel passes its K / V
the same way), so the signature is generated for the layer pattern (make_qwen35_decode_gk).

Inputs:
  x [N, H] bf16: the residual stream after the embedding;
  the GK stacks (Qwen3_5MoeModel.gk_decode_inputs: in_g3, post_g3, router_w, wg, sg, wd, sd, sh_gu, sh_d, sh_g over all
  layers; dn_w_in, dn_conv_w, dn_gate_params, dn_norm_w, dn_w_out over the DeltaNet layers; at_qkv, at_gate, at_o,
  at_qn1, at_kn1, at_kn over the attention layers);
  per step: local_ids [1, E_L] fp32, dn_slots [N, 1] int32 (the DeltaNet state slots, out of range for pad rows), and
  for the attention layers cos_hf / sin_hf [N, RD], cos_k / sin_k / bt_g / mask (the row group's), kv_slots [N, 1]
  int32, g [1, 1] int32 (the row group), as qwen35_attn_layer_kernel takes them;
  conv_<i> / rec_<i> (DeltaNet layer i), k_<j> / v_<j> (attention layer j): the caches.
Outputs: y [N, H] bf16 (the last layer's output, before the final norm), then every cache in slot order.
"""

import contextlib
import linecache

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from .attn_layer_kernel import attn_layer_rows
from .deltanet_decode import DGE
from .dn_layer_kernel import dn_layer_rows, mxfp4_moe_fn

ALL_KEYS = ("in_g3", "post_g3", "router_w", "wg", "sg", "wd", "sd", "sh_gu", "sh_d", "sh_g")
DN_KEYS = ("dn_w_in", "dn_conv_w", "dn_gate_params", "dn_norm_w", "dn_w_out")
AT_KEYS = ("at_qkv", "at_gate", "at_o", "at_qn1", "at_kn1", "at_kn")
STEP_KEYS = ("local_ids", "dn_slots", "cos_hf", "sin_hf", "cos_k", "sin_k", "bt_g", "mask", "kv_slots", "g")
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


def _gk_body(layer_types, x, w, step, conv, rec, kc, vc, dv_full, tp_mesh, v_mesh, softmax_scale, top_k, ar_bf16):
    N, H = x.shape
    assert nl.num_programs(0) == 1 and N <= 128 and N % 4 == 0, "LNC1: one program, rows on the partitions"
    ar_dtype = nl.bfloat16 if ar_bf16 else nl.float32
    rg_tp = ncc.ReplicaGroup([list(cell) for cell in tp_mesh])
    rg_v = ncc.ReplicaGroup([list(cell) for cell in v_mesh]) if v_mesh is not None else None
    n_local = w["wg"].shape[1]
    xb = nl.ndarray((N, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xb, src=x, dge_mode=DGE)
    slot_sb = nl.ndarray((N, 1), dtype=nl.int32, buffer=nl.sbuf)
    if conv:
        nisa.dma_copy(dst=slot_sb, src=step["dn_slots"], dge_mode=DGE)
    i_dn = i_at = 0
    for li, typ in enumerate(layer_types):
        moe_fn = mxfp4_moe_fn(*(w[k][li] for k in ("post_g3", "router_w")), step["local_ids"],
                              *(w[k][li] for k in ("wg", "sg", "wd", "sd", "sh_gu", "sh_d", "sh_g")), top_k)
        with _op_name_scope(f"L{li}_"):  # unique op names per layer
            if typ == "dn":
                t = i_dn
                xb = dn_layer_rows(xb, w["in_g3"][li], w["dn_w_in"][t], conv[t], rec[t], slot_sb,
                                   w["dn_conv_w"][t], w["dn_gate_params"][t], w["dn_norm_w"][t], w["dn_w_out"][t],
                                   moe_fn, n_local, dv_full, rg_tp, rg_v, ar_dtype)
                i_dn += 1
            else:
                t = i_at
                kcache, vcache = kc[t], vc[t]
                if len(kcache.shape) == 4:  # [nb, 1, blk, D] as the model holds them: kernel-side 3-D views
                    nb, _, blk, D = kcache.shape
                    kcache, vcache = kcache.reshape((nb, blk, D)), vcache.reshape((nb, blk, D))
                xb = attn_layer_rows(xb, w["in_g3"][li], w["at_qkv"][t], w["at_gate"][t], w["at_o"][t],
                                     w["at_qn1"][t], w["at_kn1"][t], w["at_kn"][t], step["cos_hf"], step["sin_hf"],
                                     step["cos_k"], step["sin_k"], step["bt_g"], step["mask"], kcache, vcache,
                                     step["kv_slots"], step["g"], moe_fn, n_local, rg_tp, softmax_scale, ar_dtype)
                i_at += 1
    y = nl.ndarray((N, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=y, src=xb, dge_mode=DGE)
    return (y, *conv, *rec, *kc, *vc)


def make_qwen35_decode_gk(layer_types):
    """The @nki.jit giga kernel for a layer pattern (a tuple of "dn" / "attn", one per decoder layer), with one keyword
    slot per cache (cached per pattern). Call it as qwen35_decode_gk(x, **gk_stacks, **step, **caches, dv_full=...,
    tp_mesh=..., v_mesh=..., softmax_scale=..., top_k=..., ar_bf16=...)."""
    layer_types = tuple(layer_types)
    if layer_types in _KERNELS:
        return _KERNELS[layer_types]
    n_dn, n_at = layer_types.count("dn"), layer_types.count("attn")
    assert n_dn + n_at == len(layer_types)
    conv = [f"conv_{i}" for i in range(n_dn)]
    rec = [f"rec_{i}" for i in range(n_dn)]
    kk = [f"k_{j}" for j in range(n_at)]
    vv = [f"v_{j}" for j in range(n_at)]
    wkeys = ALL_KEYS + (DN_KEYS if n_dn else ()) + (AT_KEYS if n_at else ())
    params = ["x", *wkeys, *STEP_KEYS, *conv, *rec, *kk, *vv]
    src = (
        f"def qwen35_decode_gk({', '.join(params)}, dv_full=None, tp_mesh=None, v_mesh=None, softmax_scale=1.0, "
        f"top_k=10, ar_bf16=False):\n"
        f"    return _gk_body(LAYER_TYPES, x, dict({', '.join(f'{k}={k}' for k in wkeys)}), "
        f"dict({', '.join(f'{k}={k}' for k in STEP_KEYS)}), [{', '.join(conv)}], [{', '.join(rec)}], "
        f"[{', '.join(kk)}], [{', '.join(vv)}], dv_full, tp_mesh, v_mesh, softmax_scale, top_k, ar_bf16)\n"
    )
    fname = f"<qwen35_decode_gk {len(layer_types)}L {abs(hash(layer_types)):x}>"
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)  # source for tracebacks / inspect
    ns = {"_gk_body": _gk_body, "LAYER_TYPES": layer_types}
    exec(compile(src, fname, "exec"), ns)
    kernel = nki.jit(ns["qwen35_decode_gk"])
    _KERNELS[layer_types] = kernel
    return kernel
