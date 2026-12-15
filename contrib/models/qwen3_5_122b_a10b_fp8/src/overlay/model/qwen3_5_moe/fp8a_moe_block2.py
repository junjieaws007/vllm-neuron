# SPDX-License-Identifier: Apache-2.0
"""W8A8 form of fp8_moe_block (scene 1): FP8 experts with per-output-channel fp32 scales sgu [E, 1, 2I] / sd [E, 1, H]
AND per-token dynamic FP8 activations, so both matmul operands are FP8 and the routed-expert matmuls run in the
Tensor Engine double-row mode (K = 256 per instruction, 2x the bf16 rate). Per token t: x_q = fp8(x * 240 / amax_t),
the gate_up output is x_q @ wgu * (amax_t / 240) * sgu; the down input h is quantized the same way per (token,
expert). The shared expert and the router stay bf16. Below: the original W8A16 description.
bf16 MoE block for Qwen3.5 decode at LNC-1 as one NKI kernel (one program): the routed experts and the gated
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
BF16_SCALE = __import__("os").environ.get("QWEN35_FP8A_BF16_SCALE", "0") == "1"
GU_RING = 4  # gate_up K-tile PAIRS in flight (4 KiB per partition each at 2I = 2048, fp8)
FP8_MAX = 240.0  # trn2 float8_e4m3 (the checkpoint's e4m3fn values stay <= 240)
DR = nisa.matmul_perf_mode.double_row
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
def fp8a_moe_block_prequant_kernel(x, aff, wgu, sgu, wd, sd, sh_gu, sh_d, sh_g):
    return _fp8a_moe_block(x, wgu, sgu, wd, sd, sh_gu, sh_d, sh_g, aff=aff)


def fp8a_moe_fn(post_gamma3, router_w, local_ids, wgu, sgu, wd, sd, sh_gu, sh_d, sh_g, top_k, lid_offset=0):
    """decode_layer_tail's MoE step for the bf16 block (dn_layer_kernel.py): moe_fn(h1_hbm, out, aff_out, mesh) runs
    _bf16_moe_block (post-attention norm, router, routed + gated shared experts, in-kernel all-reduce over mesh) into
    out. normed=True (the giga kernel's sequence-parallel path): h1_hbm is the normed rows, no norm in the block (the
    router stays); mesh None leaves the partial in out. lid_offset: where this layer's E_L ids start in local_ids (a
    per-layer table, see qwen35_gk._layer_moe_fn)."""
    def moe_fn(h1_hbm, out, aff_out, mesh, normed=False, router_after=None):
        _fp8a_moe_block(h1_hbm, wgu, sgu, wd, sd, sh_gu, sh_d, sh_g, gamma3=None if normed else post_gamma3, router_w=router_w,
                        local_ids=local_ids, top_k=top_k, mesh=mesh, out=out, aff_out=aff_out,
                        router_after=router_after, lid_offset=lid_offset)
    return moe_fn


def _fp8a_moe_block(x, wgu, sgu, wd, sd, sh_gu, sh_d, sh_g, aff=None, gamma3=None, router_w=None, local_ids=None, top_k=10,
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
    assert HT % 2 == 0 and KI % 2 == 0, "double-row matmuls take K-tile pairs"
    qdt = wgu.dtype
    if out is None:
        out = nl.ndarray((T, H), dtype=f32, buffer=nl.shared_hbm)
    odt = out.dtype  # fp32, or bf16 for a bf16 all-reduce
    # the partial goes to private HBM when it is all-reduced in-kernel (LNC-1: collective buffers must be private_hbm)
    part = nl.ndarray((T, H), dtype=odt, buffer=nl.private_hbm) if mesh is not None else out

    # ---- expert weight streams, in the order the matmul loops consume them ----
    HT2, KI2 = HT // 2, KI // 2
    gu_seq = [(e, k2) for e in range(E_L) for k2 in range(HT2)]
    d_seq = [(e, n) for e in range(E_L) for n in range(NH)]
    GU_R, D_R = min(GU_RING, len(gu_seq)), min(D_RING, len(d_seq))
    gu_slots = [nl.ndarray((128, 2, I2), dtype=wgu.dtype, buffer=nl.sbuf) for _ in range(GU_R)]
    d_slots = [nl.ndarray((128, KI, NCOL), dtype=wd.dtype, buffer=nl.sbuf) for _ in range(D_R)]
    # per-channel scales of expert e on every row partition: sgu_b[e % 2] [T, 2I], sd_b[e % 2] [T, H] (fp32)
    ones_r = nl.ndarray((1, T), dtype=bf16 if BF16_SCALE else f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_r, value=1.0)
    sgu_b = [nl.ndarray((T, I2), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
    sd_b = [nl.ndarray((T, H), dtype=f32, buffer=nl.sbuf) for _ in range(2)]

    rows = [(nl.ndarray((1, I2), dtype=f32, buffer=nl.sbuf), nl.ndarray((1, H), dtype=f32, buffer=nl.sbuf))
            for _ in range(2)]

    def load_scale_rows(e):
        if e < E_L:
            nisa.dma_copy(dst=rows[e % 2][0], src=sgu[e], dge_mode=DGE)
            nisa.dma_copy(dst=rows[e % 2][1], src=sd[e], dge_mode=DGE)

    def load_scales(e):
        # K=1 PE broadcast of the fp32 scale rows: ones[1, T]^T @ row[1, 512] -> [T, 512] (x 1.0, exact)
        for row, n_col, dst in ((rows[e % 2][0], I2, sgu_b[e % 2]), (rows[e % 2][1], H, sd_b[e % 2])):
            if BF16_SCALE:
                rb = nl.ndarray((1, n_col), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=rb, src=row, engine=ACT)
                row = rb
            for c in range(n_col // NCOL):
                ps = nl.ndarray((T, NCOL), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps, stationary=ones_r, moving=row[:, c * NCOL:(c + 1) * NCOL],
                               is_stationary_onezero=True)
                nisa.tensor_copy(dst=dst[:, c * NCOL:(c + 1) * NCOL], src=ps, engine=ACT)
        load_scale_rows(e + 2)

    # per-token FP8 quantization: deq [T, 1] = max(amax / 240, 1e-6) and the quant multiplier 1 / deq laid along the
    # free axis of every partition, qb [128, T] (PE transpose of the per-partition column), for the K-on-partition
    # layouts xT / hT
    ones_tc = nl.ndarray((T, 128), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_tc, value=1.0)

    def row_scales(src):
        # src [T, n] bf16 (dead after this: overwritten with |src|)
        amax = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar_reduce(dst=src, data=src, op0=nl.abs, operand0=0.0, reduce_op=nl.maximum, reduce_res=amax)
        deq = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=deq, data=amax, op0=nl.multiply, operand0=1.0 / FP8_MAX, op1=nl.maximum, operand1=1e-6)
        qs = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
        nisa.reciprocal(dst=qs, data=deq)
        qbc = nl.ndarray((T, 128), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=qbc, data=ones_tc, op0=nl.multiply, operand0=qs)
        pq = nl.ndarray((128, T), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pq, data=qbc, engine=nisa.engine.tensor)
        qb = nl.ndarray((128, T), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qb, src=pq, engine=ACT)
        return deq, qb

    def quant_t(srcT, n_tiles, qb):
        # dst[p, j, t] = fp8(srcT[p, j, t] * qb[p, t])
        dst = nl.ndarray((128, n_tiles, T), dtype=qdt, buffer=nl.sbuf)
        for j in range(n_tiles):
            nisa.tensor_tensor(dst=dst[:, j, :], data1=srcT[:, j, :], data2=qb, op=nl.multiply)
        return dst

    def load_gu(i):
        # slot[p, g, c] = wgu[e, (2 * k2 + g) * 128 + p, c]
        e, k2 = gu_seq[i]
        nisa.dma_copy(dst=gu_slots[i % GU_R], src=wgu.ap(pattern=[[I2, 128], [128 * I2, 2], [1, I2]],
                                                          offset=e * H * I2 + k2 * 256 * I2), dge_mode=DGE)

    def load_d(i):
        # slot[p, k, c] = wd[e, k * 128 + p, n * 512 + c]
        e, n = d_seq[i]
        nisa.dma_copy(dst=d_slots[i % D_R], src=wd.ap(pattern=[[H, 128], [128 * H, KI], [1, NCOL]],
                                                       offset=e * I * H + n * NCOL), dge_mode=DGE)

    load_scale_rows(0)
    load_scale_rows(1)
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
    dx, qbx = row_scales(xb)
    xq = quant_t(xT, HT, qbx)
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
        if not BF16_SCALE:
            load_scales(e)
        pss = [nl.ndarray((T, NCOL), dtype=f32, buffer=nl.psum) for _ in range(I2 // NCOL)]
        for k2 in range(HT2):
            i = e * HT2 + k2
            w = gu_slots[i % GU_R]
            for c, ps in enumerate(pss):
                nisa.nc_matmul(dst=ps, stationary=xq[:, 2 * k2:2 * k2 + 2, :], moving=w[:, :, c * NCOL:(c + 1) * NCOL],
                               accumulate=k2 > 0, perf_mode=DR)
            if i + GU_R < len(gu_seq):
                load_gu(i + GU_R)
        if BF16_SCALE:
            load_scales(e)
        gub = []
        for c, ps in enumerate(pss):
            hb = nl.ndarray((T, NCOL), dtype=bf16, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=hb, data=ps, op0=nl.multiply, operand0=dx, op1=nl.multiply,
                                      operand1=sgu_b[e % 2][:, c * NCOL:(c + 1) * NCOL])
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
        dh, qbh = row_scales(h)
        return quant_t(hT, KI, qbh), dh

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
        hT, dh = gate_up_to_hT(gubs.pop(e))
        a_e = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)  # affinity x the down input's dequant scale
        nisa.tensor_tensor(dst=a_e, data1=aff_sb[:, e:e + 1], data2=dh, op=nl.multiply)
        # down, then acc += bf16(bf16(down) * affinity)
        for n in range(NH):
            j = e * NH + n
            w = d_slots[j % D_R]
            pd = nl.ndarray((T, NCOL), dtype=f32, buffer=nl.psum)
            for k2 in range(KI2):
                nisa.nc_matmul(dst=pd, stationary=hT[:, 2 * k2:2 * k2 + 2, :], moving=w[:, 2 * k2:2 * k2 + 2, :],
                               accumulate=k2 > 0, perf_mode=DR)
            if j + D_R < len(d_seq):
                load_d(j + D_R)
            db = nl.ndarray((T, NCOL), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=db, data1=pd, data2=sd_b[e % 2][:, n * NCOL:(n + 1) * NCOL], op=nl.multiply)
            prod = nl.ndarray((T, NCOL), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=prod, op=nl.copy, data=db, scale=a_e)  # fp32 product -> bf16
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
