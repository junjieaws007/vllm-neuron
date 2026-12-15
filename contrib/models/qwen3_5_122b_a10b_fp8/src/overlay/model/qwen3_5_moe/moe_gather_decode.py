# SPDX-License-Identifier: Apache-2.0
"""Gathered streaming MoE decode kernel for Qwen3.5-122B-A10B at EP16 (16 local experts, H 3072, I 1024), FP8
per-channel weights, bf16 activations (W8A16), 129 to 256 decode rows in one call.

moe_stream_decode_kernel computes every local expert on all R rows: at R = 256 the gate/up matmuls run on 2 row tiles
and the down matmuls move 256 columns, and the PE sets the pace (0.67 ms a layer). An expert gets about
R * top_k / E = 8 of the 256 rows. This kernel computes each expert on a capacity tile of C = 128 gathered rows only:

    slot[r, e] = (number of routed rows r' <= r of expert e) - 1, or -1 if row r does not route to e
                 (an upper-triangular matmul of the routing mask on the PE)
    Q[r, c]    = (slot[r, e] == c)                     one-hot gather, built in SBUF (no HBM routing tensors)
    xg         = Q^T x                                 the expert's rows, in the K layout of the gate/up matmuls
    h          = silu(xg Wg * Sg) * (xg Wu * Su) * a   a = the affinity of each slot (Q^T aff, fp32)
    yg         = (h Wd) * Sd                           down on the C slots (rows on the partitions)
    y         += Q yg                                  combine back to the dense rows (one-hot matmul)

An expert with more than C rows runs a second capacity tile (slots C .. 2C - 1) in a dynamic loop whose trip count is
1 if the expert has more than C rows, else 0. No row is dropped.

LNC2: program p computes the experts [p E / 2, (p + 1) E / 2); the programs exchange halves of their partials.

Inputs (as moe_stream_decode_kernel):
    x    [R, H]               bf16 rows (post-norm), 128 < R <= 256
    aff  [R, E]               fp32 dense routing weights of the local experts (renormalized top-k, 0 elsewhere)
    Wgu  [E, H, 2I]           fp8 gate/up weights (gate columns, then up columns)
    Wd   [E, I, H]            fp8 down weights
    Sgu  [E, 1, 2I]           fp32 gate/up scales
    Sd   [E, 1, H]            fp32 down scales (per output channel)
Output:
    y    [R, H]               fp32 partial sum of this rank (the caller all-reduces it)
"""

import nki.isa as nisa
import nki.language as nl

F32, BF, I32 = nl.float32, nl.bfloat16, nl.int32
_P = 128
_C = 128  # rows of one capacity tile
_K_GROUP = 8
_GU_BUFFERS = 5
_D_BUFFERS = 2
_IC = 512  # gate/up output columns of one PSUM bank (fp32)
_NO = 512  # down output columns of one PSUM bank (fp32)
_STATIC = dict(dge_mode=nisa.dge_mode.none)


def _sb(shape, dt=F32):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def moe_gather_decode_kernel(x, aff, Wgu, Wd, Sgu, Sd):
    R, H = x.shape
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    E = aff.shape[1]
    I2 = Wgu.shape[2]
    I = I2 // 2
    IC = min(_IC, I)
    NCH = I // IC
    KT = H // _P
    G = KT // _K_GROUP
    EL = E // NC
    e0 = pid * EL
    ROW_TILES = [(r0, min(_P, R - r0)) for r0 in range(0, R, _P)]
    I_TILES = I // _P
    J = IC // _P
    NOB = H // _NO
    WDT = Wgu.dtype
    assert _C < R <= 2 * _C, (R, _C)
    assert H % (_P * _K_GROUP) == 0 and H % _NO == 0 and I % IC == 0 and IC % _P == 0, (H, I, IC)
    assert E % NC == 0, (E, NC)

    ident = _sb((_P, _P), BF)
    io_p = _sb((_P, 1))
    nisa.iota(io_p, [[0, 1]], offset=0, channel_multiplier=1)
    io_f = _sb((_P, _P))
    nisa.iota(io_f, [[1, _P]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=ident, data=io_f, op0=nl.equal, operand0=io_p)
    # upper[r', r] = 1 if r' <= r: as the stationary of a matmul over r' it gives inclusive prefix sums over the rows
    upper = _sb((_P, _P))
    nisa.tensor_scalar(dst=upper, data=io_f, op0=nl.greater_equal, operand0=io_p)
    ones_pp = _sb((_P, _P))
    nisa.memset(ones_pp, 1.0)
    ones_p = _sb((1, _P))
    nisa.memset(ones_p, 1.0)
    ones_c = _sb((_P, 1))
    nisa.memset(ones_c, 1.0)

    # dense rows (row tiles on the partitions), affinities, routing mask, slots
    xs_t, a_t, m_t, slot_t = [], [], [], []
    for r0, rt in ROW_TILES:
        xs = _sb((rt, H), BF)
        nisa.dma_copy(dst=xs, src=x[r0:r0 + rt, :])
        xs_t.append(xs)
        a = _sb((rt, E))
        nisa.dma_copy(dst=a, src=aff[r0:r0 + rt, :])
        a_t.append(a)
        m = _sb((rt, E))
        nisa.tensor_scalar(dst=m, data=a, op0=nl.greater, operand0=0.0)
        m_t.append(m)
    for ri, (r0, rt) in enumerate(ROW_TILES):
        pp = nl.ndarray((rt, E), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(pp, upper[0:rt, 0:rt], m_t[ri])
        for rj in range(ri):  # all rows of the earlier row tiles come first
            nisa.nc_matmul(pp, ones_pp[0:ROW_TILES[rj][1], 0:rt], m_t[rj])
        sm = _sb((rt, E))
        nisa.tensor_tensor(dst=sm, data1=pp, data2=m_t[ri], op=nl.multiply)
        slot = _sb((rt, E))
        nisa.tensor_scalar(dst=slot, data=sm, op0=nl.subtract, operand0=1.0)
        slot_t.append(slot)
    # n2[e] = 1 if expert e has more than C rows (the trip count of its second capacity tile)
    pc = nl.ndarray((1, E), dtype=F32, buffer=nl.psum)
    for ri, (r0, rt) in enumerate(ROW_TILES):
        nisa.nc_matmul(pc, ones_c[0:rt, 0:1], m_t[ri])
    n2f = _sb((1, E))
    nisa.tensor_scalar(dst=n2f, data=pc, op0=nl.greater, operand0=float(_C))
    n2 = _sb((1, E), I32)
    nisa.tensor_copy(dst=n2, src=n2f)

    gu_bufs = [_sb((_P, _K_GROUP * I2), WDT) for _ in range(_GU_BUFFERS)]
    d_bufs = [_sb((_P, I_TILES * H), WDT) for _ in range(_D_BUFFERS)]
    acc = []
    for r0, rt in ROW_TILES:
        t_ = _sb((rt, H))
        nisa.memset(t_, 0.0)
        acc.append(t_)

    def capacity_tile(e, wg, wd, srow, sdrow, ct):
        """Expert e on the slots [ct C, (ct + 1) C) of its rows: gather, gate/up, down, combine into acc."""
        # one-hot gather Q[r, c] = (slot[r, e] == ct C + c), and its transpose for the combine
        q_f, q_b = [], []
        for ri, (r0, rt) in enumerate(ROW_TILES):
            qf = _sb((rt, _C))
            if ct == 0:
                nisa.tensor_scalar(dst=qf, data=io_f[0:rt, 0:_C], op0=nl.equal, operand0=slot_t[ri][:, e:e + 1])
            else:
                sh = _sb((rt, 1))
                nisa.tensor_scalar(dst=sh, data=slot_t[ri][:, e:e + 1], op0=nl.subtract, operand0=float(ct * _C))
                nisa.tensor_scalar(dst=qf, data=io_f[0:rt, 0:_C], op0=nl.equal, operand0=sh)
            qb = _sb((rt, _C), BF)
            nisa.tensor_copy(dst=qb, src=qf)
            q_f.append(qf)
            q_b.append(qb)
        qt = _sb((_C, R), BF)  # qt[c, r] = Q[r, c]
        for ri, (r0, rt) in enumerate(ROW_TILES):
            pq = nl.ndarray((_C, rt), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(pq, q_b[ri], ident[0:rt, 0:rt])
            nisa.tensor_copy(dst=qt[:, r0:r0 + rt], src=pq, engine=nisa.engine.scalar)
        # slot affinities (fp32): a_c[c] = sum_r Q[r, c] aff[r, e]
        pa = nl.ndarray((_C, 1), dtype=F32, buffer=nl.psum)
        for ri, (r0, rt) in enumerate(ROW_TILES):
            nisa.nc_matmul(pa, q_f[ri], a_t[ri][:, e:e + 1])
        a_c = _sb((_C, 1))
        nisa.tensor_copy(dst=a_c, src=pa)
        # gather in the K layout: xk[:, s C + c] = x[row of slot c, K slice s]
        xk = _sb((_P, KT * _C), BF)
        for s in range(KT):
            g, t = divmod(s, _K_GROUP)
            pk = nl.ndarray((_P, _C), dtype=F32, buffer=nl.psum)
            for ri, (r0, rt) in enumerate(ROW_TILES):
                nisa.nc_matmul(pk, xs_t[ri].ap(pattern=[[H, rt], [_K_GROUP, _P]], offset=g * _K_GROUP * _P + t), q_b[ri])
            nisa.tensor_copy(dst=xk[:, s * _C:(s + 1) * _C], src=pk)
        # gate/up on the C slots, h scaled by the slot affinities, h^T for the down matmul
        hsT = _sb((_P, I_TILES * _C), BF)
        for c in range(NCH):
            sgb = _sb((_P, 2 * IC))
            for half, col in ((0, c * IC), (1, I + c * IC)):
                ps = nl.ndarray((_P, IC), dtype=F32, buffer=nl.psum)
                nisa.nc_matmul(ps, ones_p, srow[:, col:col + IC])
                nisa.tensor_copy(dst=sgb[:, half * IC:(half + 1) * IC], src=ps, engine=nisa.engine.scalar)
            pg = nl.ndarray((_C, IC), dtype=F32, buffer=nl.psum)
            pu = nl.ndarray((_C, IC), dtype=F32, buffer=nl.psum)
            for s in range(KT):
                g, t = divmod(s, _K_GROUP)
                xs_ = xk[:, s * _C:(s + 1) * _C]
                nisa.nc_matmul(pg, xs_, wg[g][:, t * I2 + c * IC:t * I2 + (c + 1) * IC])
                nisa.nc_matmul(pu, xs_, wg[g][:, t * I2 + I + c * IC:t * I2 + I + (c + 1) * IC])
            gf = _sb((_C, IC))
            nisa.tensor_tensor(dst=gf, data1=pg, data2=sgb[:, 0:IC], op=nl.multiply)
            uf = _sb((_C, IC), BF)
            nisa.tensor_tensor(dst=uf, data1=pu, data2=sgb[:, IC:2 * IC], op=nl.multiply)
            sg = _sb((_C, IC), BF)
            nisa.activation(dst=sg, data=gf, op=nl.silu)
            hr = _sb((_C, IC), BF)
            nisa.tensor_tensor(dst=hr, data1=sg, data2=uf, op=nl.multiply, engine=nisa.engine.gpsimd)
            hw = _sb((_C, IC), BF)
            nisa.tensor_scalar(dst=hw, data=hr, op0=nl.multiply, operand0=a_c, engine=nisa.engine.gpsimd)
            for j in range(J):
                i = c * J + j
                ph = nl.ndarray((_P, _C), dtype=F32, buffer=nl.psum)
                nisa.nc_matmul(ph, hw[:, j * _P:(j + 1) * _P], ident)
                nisa.tensor_copy(dst=hsT[:, i * _C:(i + 1) * _C], src=ph, engine=nisa.engine.scalar)
        # down on the C slots (rows on the partitions), scaled per output channel, then combined into the dense rows
        for n in range(NOB):
            sdb = _sb((_P, _NO))
            psd = nl.ndarray((_P, _NO), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(psd, ones_p, sdrow[:, n * _NO:(n + 1) * _NO])
            nisa.tensor_copy(dst=sdb, src=psd, engine=nisa.engine.scalar)
            py = nl.ndarray((_C, _NO), dtype=F32, buffer=nl.psum)
            for i in range(I_TILES):
                nisa.nc_matmul(py, hsT[:, i * _C:(i + 1) * _C], wd[:, i * H + n * _NO:i * H + (n + 1) * _NO])
            yg = _sb((_C, _NO), BF)
            nisa.tensor_tensor(dst=yg, data1=py, data2=sdb, op=nl.multiply)
            for ri, (r0, rt) in enumerate(ROW_TILES):
                pcb = nl.ndarray((rt, _NO), dtype=F32, buffer=nl.psum)
                nisa.nc_matmul(pcb, qt[:, r0:r0 + rt], yg)
                nisa.tensor_tensor(dst=acc[ri][:, n * _NO:(n + 1) * _NO], data1=pcb,
                                   data2=acc[ri][:, n * _NO:(n + 1) * _NO], op=nl.add,
                                   engine=nisa.engine.vector)  # GpSimd cannot read PSUM

    chunk = 0
    for k in range(EL):
        e = e0 + k
        wd = d_bufs[k % _D_BUFFERS]
        for i in range(I_TILES):
            nisa.dma_copy(dst=wd[:, i * H:(i + 1) * H], src=Wd.ap(pattern=[[H, _P], [1, H]], offset=(e * I + i * _P) * H),
                          **_STATIC)
        wg = []
        for g in range(G):
            buf = gu_bufs[chunk % _GU_BUFFERS]
            chunk += 1
            nisa.dma_copy(dst=buf.reshape((_P, _K_GROUP, I2)),
                          src=Wgu.ap(pattern=[[_K_GROUP * I2, _P], [I2, _K_GROUP], [1, I2]],
                                     offset=(e * H + g * _K_GROUP * _P) * I2),
                          **_STATIC)
            wg.append(buf)
        srow = _sb((1, I2))
        nisa.dma_copy(dst=srow, src=Sgu.ap(pattern=[[I2, 1], [1, I2]], offset=e * I2), **_STATIC)
        sdrow = _sb((1, H))
        nisa.dma_copy(dst=sdrow, src=Sd.ap(pattern=[[H, 1], [1, H]], offset=e * H), **_STATIC)

        capacity_tile(e, wg, wd, srow, sdrow, 0)
        # load the trip count from its own [1, 1] tile (as nkilib bwmm_shard_on_I does). Both LNC2 programs run the
        # same trip count at position k (the max over their two experts): an asymmetric dynamic loop hangs. An expert
        # without more than C rows gets an empty second tile (zero contribution).
        n_e = _sb((1, 1), I32)
        if NC > 1:
            nisa.tensor_tensor(dst=n_e, data1=n2[0:1, k:k + 1], data2=n2[0:1, EL + k:EL + k + 1], op=nl.maximum)
        else:
            nisa.tensor_copy(dst=n_e, src=n2[0:1, e:e + 1])
        n_reg = nisa.register_alloc()
        nisa.register_load(n_reg, n_e)

        def _overflow_body(_i, e=e, wg=wg, wd=wd, srow=srow, sdrow=sdrow):
            capacity_tile(e, wg, wd, srow, sdrow, 1)

        nl.fori_loop(0, n_reg, _overflow_body)
        # The loop body adds into acc. Without a barrier, the next in-place update of acc after the loop is not
        # ordered after the loop (device repro: repro_fori_loop.py v1 wrong, v1b with this barrier correct).
        for t_ in acc + wg + [wd]:  # acc (written in the loop), the weight buffers (read in it, rewritten next)
            nisa.core_barrier(t_, (0, 1))

    # the two programs sum their halves of the output columns
    y = nl.ndarray((R, H), dtype=F32, buffer=nl.shared_hbm)
    HW = H // NC
    for ri, (r0, rt) in enumerate(ROW_TILES):
        ys = acc[ri]
        if NC > 1:
            other = 1 - pid
            peer = _sb((rt, HW))
            nisa.sendrecv(src=ys[:, nl.ds(other * HW, HW)], dst=peer, send_to_rank=other, recv_from_rank=other,
                          pipe_id=0)
            yh = _sb((rt, HW))
            nisa.tensor_tensor(dst=yh, data1=ys[:, nl.ds(pid * HW, HW)], data2=peer, op=nl.add)
            nisa.dma_copy(dst=y[r0:r0 + rt, nl.ds(pid * HW, HW)], src=yh)
        else:
            nisa.dma_copy(dst=y[r0:r0 + rt, :], src=ys)
    return y
