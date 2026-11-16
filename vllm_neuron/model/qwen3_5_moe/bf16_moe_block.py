# SPDX-License-Identifier: Apache-2.0
"""bf16 MoE block for Qwen3.5 decode at LNC-1 as one NKI kernel (one program): the routed experts and the gated
shared expert of one rank, with the activations kept in SBUF. "Prequant" form: the caller gives the normed rows and
this rank's local affinities (the post-attention RMSNorm and the router stay outside).

It computes the HF expert math in the HF dtypes:
  routed  = sum over local experts e of bf16(bf16(down_e) * aff[:, e]), summed in fp32, with
            down_e = bf16(h_e) @ wd[e], h_e = bf16(silu(bf16(gate_e))) * bf16(up_e), [gate_e | up_e] = x @ wgu[e]
  shared  = sigmoid(bf16(x @ sh_g)) * (silu(fp32 gate) * fp32 up) @ sh_d             (fp32, _shared_expert_forward)
  out     = routed + shared                                                         (fp32 partial, then all-reduce)
The expert weights stream through two rings (one static DMA queue) in the order the matmuls consume them: gate_up in
128-row K tiles [128, 2I], down in 512-column chunks [128, I/128, 512]. All ring loads are issued first, and each slot
is refilled right after its last use. Expert e+1's gate_up is issued before expert e's down, so the Tensor Engine
streams it while Scalar/Vector turn expert e's gate_up into the down's input.

Inputs:
  x [T, H] bf16 (T <= 128, T % 4 == 0): the normed rows (post_attention_layernorm output)
  aff [T, E_L] fp32: this rank's local affinities (bf16 values, 0 for an expert that a token did not select)
  wgu [E_L, H, 2I] bf16 (gate columns, then up columns), wd [E_L, I, H] bf16: the local experts' weights
  sh_gu [H, 2 Is] bf16, sh_d [Is, H] bf16, sh_g [H, 1] bf16: the shared expert's per-rank slices (Is <= 32)
Output: [T, H] fp32, this rank's routed + gated shared partial.

bf16_moe_block_kernel is the full form for the decode layer kernels: it takes the post-attention residual stream h and
also runs the post-attention RMSNorm and the router in-kernel (moe_block_common), and with a mesh it all-reduces its
partial in-kernel. _bf16_moe_block is the body that both entry points and the layer kernels call.
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from .moe_block_common import DGE, NCOL, _router_local, load_router_w, rms_norm_rows

ACT = nisa.engine.scalar
GU_RING = 8  # gate_up K tiles in flight (4 KiB per partition each at 2I = 2048)
D_RING = 4  # down 512-column chunks in flight (8 KiB per partition each at I = 1024)


def _transpose_rows(src, T, n_tiles, dst):
    """dst[p, j, t] = src[t, j * 128 + p] for j < n_tiles (PE transposes, exact): 8 transposes per bf16 PSUM bank,
    one contiguous evacuation per bank."""
    TB = 8
    for j0 in range(0, n_tiles, TB):
        nb = min(TB, n_tiles - j0)
        pt = nl.ndarray((128, TB, T), dtype=nl.bfloat16, buffer=nl.psum)
        for k in range(nb):
            nisa.nc_transpose(dst=pt[:, k, :], data=src[:, (j0 + k) * 128:(j0 + k + 1) * 128],
                              engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=dst[:, j0:j0 + nb, :], src=pt[:, 0:nb, :], engine=ACT)


@nki.jit
def bf16_moe_block_prequant_kernel(x, aff, wgu, wd, sh_gu, sh_d, sh_g):
    return _bf16_moe_block(x, wgu, wd, sh_gu, sh_d, sh_g, aff=aff)


@nki.jit
def bf16_moe_block_kernel(h, gamma3, router_w, local_ids, wgu, wd, sh_gu, sh_d, sh_g, top_k=10, mesh=None, lid_offset=0):
    """The full form: h [T, H] bf16 is the post-attention residual stream; gamma3 [3, H] bf16 (split_gamma_bf16x3 of
    1 + w of post_attention_layernorm), router_w [H, E] bf16, local_ids [1, E_L] fp32 (global ids of this rank's
    experts; or a per-layer table read from lid_offset). mesh (optional): the replica groups (rank tuples) of the
    in-kernel MoE all-reduce. Returns the fp32
    [T, H] partial (or its all-reduced sum with a mesh) and the [T, E_L] fp32 local affinities (for tests)."""
    T = h.shape[0]
    E_L = wgu.shape[0]
    aff_out = nl.ndarray((T, E_L), dtype=nl.float32, buffer=nl.shared_hbm)
    out = _bf16_moe_block(h, wgu, wd, sh_gu, sh_d, sh_g, gamma3=gamma3, router_w=router_w, local_ids=local_ids,
                          top_k=top_k, mesh=mesh, aff_out=aff_out, lid_offset=lid_offset)
    return out, aff_out


def bf16_moe_fn(post_gamma3, router_w, local_ids, wgu, wd, sh_gu, sh_d, sh_g, top_k, lid_offset=0):
    """decode_layer_tail's MoE step for the bf16 block (dn_layer_kernel.py): moe_fn(h1_hbm, out, aff_out, mesh) runs
    _bf16_moe_block (post-attention norm, router, routed + gated shared experts, in-kernel all-reduce over mesh) into
    out. normed=True (the giga kernel's sequence-parallel path): h1_hbm is the normed rows, no norm in the block (the
    router stays); mesh None leaves the partial in out. lid_offset: where this layer's E_L ids start in local_ids (a
    per-layer table, see qwen35_gk._layer_moe_fn)."""
    def moe_fn(h1_hbm, out, aff_out, mesh, normed=False, router_after=None):
        _bf16_moe_block(h1_hbm, wgu, wd, sh_gu, sh_d, sh_g, gamma3=None if normed else post_gamma3, router_w=router_w,
                        local_ids=local_ids, top_k=top_k, mesh=mesh, out=out, aff_out=aff_out,
                        router_after=router_after, lid_offset=lid_offset)
    return moe_fn


def _bf16_moe_block(x, wgu, wd, sh_gu, sh_d, sh_g, aff=None, gamma3=None, router_w=None, local_ids=None, top_k=10,
                    mesh=None, out=None, aff_out=None, router_after=None, lid_offset=0):
    """x: the normed rows (prequant, with aff; or with router_w and local_ids: router in-kernel) or the residual stream
    (with gamma3, router_w and local_ids: norm and router in-kernel). mesh: replica groups (rank tuples) or a ncc.ReplicaGroup for the in-kernel all-reduce.
    out [T, H] fp32 / aff_out [T, E_L] fp32: the caller's buffers (a layer kernel passes private_hbm scratch); by
    default out is a new kernel output. A bf16 out (the layer kernels' ar_bf16) rounds the partial to bf16 and makes
    the all-reduce bf16. router_after (an HBM tensor, e.g. the mixer collective's source): the router weight load waits
    until it is written (moe_block_common.order_after)."""
    full = router_w is not None  # the router in-kernel (and the norm with gamma3)
    assert full != (aff is not None), "give either aff (prequant) or router_w + local_ids (+ gamma3)"
    assert gamma3 is None or full, "the in-kernel norm comes with the in-kernel router"
    T, H = x.shape
    E_L, _, I2 = wgu.shape
    I = I2 // 2
    Is = sh_d.shape[0]
    HT, KI = H // 128, I // 128
    NH = H // NCOL
    f32, bf16 = nl.float32, nl.bfloat16
    assert nl.num_programs(0) == 1, "LNC-1 kernel: launch with grid 1"
    assert T <= 128 and T % 4 == 0
    assert H % NCOL == 0 and I % NCOL == 0
    assert E_L >= 2, "the shared down is issued after expert 0's down and added in the last expert's loop"
    assert Is <= 32
    if out is None:
        out = nl.ndarray((T, H), dtype=f32, buffer=nl.shared_hbm)
    odt = out.dtype  # fp32, or bf16 for a bf16 all-reduce
    # the partial goes to private HBM when it is all-reduced in-kernel (LNC-1: collective buffers must be private_hbm)
    part = nl.ndarray((T, H), dtype=odt, buffer=nl.private_hbm) if mesh is not None else out

    # ---- expert weight streams, in the order the matmul loops consume them ----
    gu_seq = [(e, kt) for e in range(E_L) for kt in range(HT)]
    d_seq = [(e, n) for e in range(E_L) for n in range(NH)]
    GU_R, D_R = min(GU_RING, len(gu_seq)), min(D_RING, len(d_seq))
    gu_slots = [nl.ndarray((128, I2), dtype=bf16, buffer=nl.sbuf) for _ in range(GU_R)]
    d_slots = [nl.ndarray((128, KI, NCOL), dtype=bf16, buffer=nl.sbuf) for _ in range(D_R)]

    def load_gu(i):
        e, kt = gu_seq[i]
        nisa.dma_copy(dst=gu_slots[i % GU_R], src=wgu[e, kt * 128:(kt + 1) * 128, :], dge_mode=DGE)

    def load_d(i):
        # slot[p, k, c] = wd[e, k * 128 + p, n * 512 + c]
        e, n = d_seq[i]
        nisa.dma_copy(dst=d_slots[i % D_R], src=wd.ap(pattern=[[H, 128], [128 * H, KI], [1, NCOL]],
                                                       offset=e * I * H + n * NCOL), dge_mode=DGE)

    for i in range(GU_R):
        load_gu(i)
    for i in range(D_R):
        load_d(i)

    # ---- activations: normed rows, the K-on-partition layout xT[p, j, t] = normed[t, j * 128 + p] ----
    xb = nl.ndarray((T, H), dtype=bf16, buffer=nl.sbuf)
    if gamma3 is not None:
        hb = nl.ndarray((T, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=hb, src=x, dge_mode=DGE)
        rms_norm_rows(hb, gamma3, xb)
    else:
        nisa.dma_copy(dst=xb, src=x, dge_mode=DGE)
    xT = nl.ndarray((128, HT, T), dtype=bf16, buffer=nl.sbuf)
    _transpose_rows(xb, T, HT, xT)
    aff_sb = nl.ndarray((T, E_L), dtype=f32, buffer=nl.sbuf)
    if not full:
        nisa.dma_copy(dst=aff_sb, src=aff, dge_mode=DGE)

    # ---- shared expert weights: gate | up | gate scalar in one zero-padded stationary [128, HT, 65] (columns 0..Is-1
    # gate, 32..32+Is-1 up, 64 shared_expert_gate), so each output block starts at a partition multiple of 32 ----
    wcat = nl.ndarray((128, HT, 65), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=wcat, value=0.0, engine=nisa.engine.gpsimd)
    nisa.dma_copy(dst=wcat[:, :, 0:Is], src=sh_gu.ap(pattern=[[2 * Is, 128], [128 * 2 * Is, HT], [1, Is]], offset=0),
                  dge_mode=DGE)
    nisa.dma_copy(dst=wcat[:, :, 32:32 + Is], src=sh_gu.ap(pattern=[[2 * Is, 128], [128 * 2 * Is, HT], [1, Is]],
                                                           offset=Is), dge_mode=DGE)
    nisa.dma_copy(dst=wcat[:, :, 64:65], src=sh_g.ap(pattern=[[1, 128], [128, HT], [1, 1]], offset=0), dge_mode=DGE)
    d_b = nl.ndarray((Is, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=d_b, src=sh_d, dge_mode=DGE)
    acc = nl.ndarray((T, H), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0, engine=nisa.engine.gpsimd)

    def gate_up(e):
        # [gate | up] = x @ wgu[e] in fp32 PSUM (4 banks per 2048 columns), then bf16 (the HF Linear output)
        pss = [nl.ndarray((T, NCOL), dtype=f32, buffer=nl.psum) for _ in range(I2 // NCOL)]
        for kt in range(HT):
            i = e * HT + kt
            w = gu_slots[i % GU_R]
            for c, ps in enumerate(pss):
                nisa.nc_matmul(dst=ps, stationary=xT[:, kt, :], moving=w[:, c * NCOL:(c + 1) * NCOL],
                               accumulate=kt > 0)
            if i + GU_R < len(gu_seq):
                load_gu(i + GU_R)
        gub = []
        for ps in pss:
            hb = nl.ndarray((T, NCOL), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=hb, src=ps, engine=ACT)
            gub.append(hb)
        return gub

    def gate_up_to_hT(gub):
        # h = bf16(silu(gate)) * up (bf16), then hT[p, k, t] = h[t, k * 128 + p]
        h = nl.ndarray((T, I), dtype=bf16, buffer=nl.sbuf)
        n_half = I // NCOL
        for c in range(n_half):
            g_act = nl.ndarray((T, NCOL), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=g_act, op=nl.silu, data=gub[c])
            nisa.tensor_tensor(dst=h[:, c * NCOL:(c + 1) * NCOL], data1=g_act, data2=gub[n_half + c], op=nl.multiply)
        hT = nl.ndarray((128, KI, T), dtype=bf16, buffer=nl.sbuf)
        _transpose_rows(h, T, KI, hT)
        return hT

    gubs = {0: gate_up(0)}
    if full:  # the router fills Tensor Engine gaps while Scalar/Vector turn expert 0's gate_up into hT
        rw = load_router_w(router_w, after=router_after) if router_after is not None else router_w
        _router_local(xT, rw, local_ids, aff_sb, T, E_L, top_k, lid_offset=lid_offset)
    if aff_out is not None:
        nisa.dma_copy(dst=aff_out, src=aff_sb, dge_mode=DGE)

    # ---- shared gate/up (fp32 PSUM of bf16 products = the model's fp32 matmul of bf16 values): Tensor Engine work
    # while Scalar/Vector turn expert 0's gate_up into hT ----
    ps_cat = nl.ndarray((65, T), dtype=f32, buffer=nl.psum)
    for j in range(HT):
        nisa.nc_matmul(dst=ps_cat, stationary=wcat[:, j, :], moving=xT[:, j, :], accumulate=j > 0)
    up = nl.ndarray((Is, T), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=up, src=ps_cat[32:32 + Is, :], engine=ACT)
    act = nl.ndarray((Is, T), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=act, op=nl.silu, data=ps_cat[0:Is, :])
    nisa.tensor_tensor(dst=act, data1=act, data2=up, op=nl.multiply)
    # fp32 act as hi + mid + lo bf16 (exact), so the fp32 down matmul runs as three bf16 passes into fp32 PSUM
    a3 = []
    rem = act
    for _ in range(3):
        a_ = nl.ndarray((Is, T), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=a_, src=rem)
        a3.append(a_)
        if len(a3) < 3:
            r_ = nl.ndarray((Is, T), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=r_, data1=rem, data2=a_, op=nl.subtract)
            rem = r_
    # gate scalar: bf16(x @ sh_g) [1, T] -> sigmoid (bf16) -> per-token column [T, 1] (PE transpose)
    g_row = nl.ndarray((1, T), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=g_row, src=ps_cat[64:65, :])
    sg_row = nl.ndarray((1, T), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=sg_row, op=nl.sigmoid, data=g_row)
    sg_rowf = nl.ndarray((1, T), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sg_rowf, src=sg_row)
    pgt = nl.ndarray((T, 1), dtype=f32, buffer=nl.psum)
    nisa.nc_transpose(dst=pgt, data=sg_rowf, engine=nisa.engine.tensor)
    sgate = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sgate, src=pgt)

    sh_out = None  # the shared expert's output: built at e == 0, added at e == E_L - 1 (E_L >= 2, asserted above)
    for e in range(E_L):
        if e + 1 < E_L:
            gubs[e + 1] = gate_up(e + 1)
        hT = gate_up_to_hT(gubs.pop(e))
        # down, then acc += bf16(bf16(down) * affinity)
        for n in range(NH):
            j = e * NH + n
            w = d_slots[j % D_R]
            pd = nl.ndarray((T, NCOL), dtype=f32, buffer=nl.psum)
            for kt in range(KI):
                nisa.nc_matmul(dst=pd, stationary=hT[:, kt, :], moving=w[:, kt, :], accumulate=kt > 0)
            if j + D_R < len(d_seq):
                load_d(j + D_R)
            db = nl.ndarray((T, NCOL), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=db, src=pd, engine=ACT)
            prod = nl.ndarray((T, NCOL), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=prod, op=nl.copy, data=db, scale=aff_sb[:, e:e + 1])  # fp32 product -> bf16
            a_n = acc[:, n * NCOL:(n + 1) * NCOL]
            if e < E_L - 1:  # GpSimd (slower than Vector here, but idle)
                nisa.tensor_tensor(dst=a_n, data1=a_n, data2=prod, op=nl.add, engine=nisa.engine.gpsimd)
            else:  # last expert on Vector (it is the tail): + prod, + shared (the model's order), store
                nisa.tensor_tensor(dst=a_n, data1=a_n, data2=prod, op=nl.add)
                nisa.tensor_tensor(dst=a_n, data1=a_n, data2=sh_out[:, n * NCOL:(n + 1) * NCOL], op=nl.add)
                if odt == f32:
                    nisa.dma_copy(dst=part[:, n * NCOL:(n + 1) * NCOL], src=a_n, dge_mode=DGE)
                else:  # round the fp32 partial to bf16 for the bf16 all-reduce
                    a_b = nl.ndarray((T, NCOL), dtype=odt, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=a_b, src=a_n)
                    nisa.dma_copy(dst=part[:, n * NCOL:(n + 1) * NCOL], src=a_b, dge_mode=DGE)
        if e == 0:  # shared down after expert 0's down in program order (its buffers must not be reused by hT(0))
            sh_out = nl.ndarray((T, H), dtype=f32, buffer=nl.sbuf)  # added after the routed sum (the model's order)
            for n in range(NH):
                pd = nl.ndarray((T, NCOL), dtype=f32, buffer=nl.psum)
                for i3, a_ in enumerate(a3):
                    nisa.nc_matmul(dst=pd, stationary=a_, moving=d_b[:, n * NCOL:(n + 1) * NCOL], accumulate=i3 > 0)
                nisa.tensor_scalar(dst=sh_out[:, n * NCOL:(n + 1) * NCOL], data=pd, op0=nl.multiply, operand0=sgate)
    if mesh is not None:
        rg = mesh if isinstance(mesh, ncc.ReplicaGroup) else ncc.ReplicaGroup([list(cell) for cell in mesh])
        red = nl.ndarray((T, H), dtype=odt, buffer=nl.private_hbm)
        ncc.all_reduce(srcs=[part], dsts=[red], replica_group=rg, op=nl.add)
        nisa.dma_copy(dst=out, src=red, dge_mode=DGE)
    return out
