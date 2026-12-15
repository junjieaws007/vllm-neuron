# SPDX-License-Identifier: Apache-2.0
"""Gathered streaming MoE decode kernel, pipelined over the experts (Qwen3.5-122B-A10B at EP16, FP8 per-channel
weights, bf16 activations, 129 to 256 decode rows). Same math and inputs as moe_gather_decode_kernel.

Changes from moe_gather_decode.py (the PE activity limiter halves the PE rate after ~1.6 us of idle PE):
  - The one-hot gather and combine matrices and the slot affinities of all local experts are built before the expert
    loop, so no per-expert Vector work comes before the first matmul of an expert.
  - The PE stream is interleaved over the experts: gate/up(k), gather(k + 1), then h^T(k), down(k), combine(k). The
    PE gathers the next expert while Vector, ACT and POOL compute the activations of this expert.
  - The second capacity tiles (experts with more than C rows) run after the expert loop in one dynamic loop, with the
    same trip count (0 or 1) on both LNC2 programs, and a barrier on the accumulators after the loop (see
    host_tools/repro_fori_loop.py). The loop body loads the expert weights again.
  - v5: the routing of experts 0 and 1 is built before the expert loop, the routing of expert k + 2 during expert k
    (a shorter PE idle at the kernel start); h = silu(g) * u runs on Vector (GpSimd tensor_tensor is ~4x slower and
    was on the PE critical path). R=256 0.558 -> 0.502 ms a layer on trn2, same error.
"""

import nki.isa as nisa
import nki.language as nl

F32, BF, I32 = nl.float32, nl.bfloat16, nl.int32
_P = 128
_C = 128
_K_GROUP = 8
_GU_BUFFERS = 5
_D_BUFFERS = 2
_IC = 512
_NO = 512
_STATIC = dict(dge_mode=nisa.dge_mode.none)


def _sb(shape, dt=F32):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def moe_gather_decode2_kernel(x, aff, Wgu, Wd, Sgu, Sd):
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
    upper = _sb((_P, _P))
    nisa.tensor_scalar(dst=upper, data=io_f, op0=nl.greater_equal, operand0=io_p)
    ones_pp = _sb((_P, _P))
    nisa.memset(ones_pp, 1.0)
    ones_p = _sb((1, _P))
    nisa.memset(ones_p, 1.0)
    ones_c = _sb((_P, 1))
    nisa.memset(ones_c, 1.0)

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
        for rj in range(ri):
            nisa.nc_matmul(pp, ones_pp[0:ROW_TILES[rj][1], 0:rt], m_t[rj])
        sm = _sb((rt, E))
        nisa.tensor_tensor(dst=sm, data1=pp, data2=m_t[ri], op=nl.multiply)
        slot = _sb((rt, E))
        nisa.tensor_scalar(dst=slot, data=sm, op0=nl.subtract, operand0=1.0)
        slot_t.append(slot)
    pc = nl.ndarray((1, E), dtype=F32, buffer=nl.psum)
    for ri, (r0, rt) in enumerate(ROW_TILES):
        nisa.nc_matmul(pc, ones_c[0:rt, 0:1], m_t[ri])
    n2f = _sb((1, E))
    nisa.tensor_scalar(dst=n2f, data=pc, op0=nl.greater, operand0=float(_C))
    n2 = _sb((1, E), I32)
    nisa.tensor_copy(dst=n2, src=n2f)

    def build_routing(e, ct):
        """One-hot gather tiles q_b[ri] [rt, C] bf16, the combine qt [C, R] bf16, the slot affinities a_c [C, 1]."""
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
            nisa.tensor_copy(dst=qb, src=qf, engine=nisa.engine.gpsimd)
            q_f.append(qf)
            q_b.append(qb)
        qt = _sb((_C, R), BF)
        for ri, (r0, rt) in enumerate(ROW_TILES):
            pq = nl.ndarray((_C, rt), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(pq, q_b[ri], ident[0:rt, 0:rt])
            nisa.tensor_copy(dst=qt[:, r0:r0 + rt], src=pq, engine=nisa.engine.scalar)
        pa = nl.ndarray((_C, 1), dtype=F32, buffer=nl.psum)
        for ri, (r0, rt) in enumerate(ROW_TILES):
            nisa.nc_matmul(pa, q_f[ri], a_t[ri][:, e:e + 1])
        a_c = _sb((_C, 1))
        nisa.tensor_copy(dst=a_c, src=pa, engine=nisa.engine.scalar)
        return q_b, qt, a_c

    def gather(q_b):
        """xk[:, s C + c] = x[row of slot c, K slice s] (PE), the PSUM copies alternate between Vector and ACT."""
        xk = _sb((_P, KT * _C), BF)
        for s in range(KT):
            g, t = divmod(s, _K_GROUP)
            pk = nl.ndarray((_P, _C), dtype=F32, buffer=nl.psum)
            for ri, (r0, rt) in enumerate(ROW_TILES):
                nisa.nc_matmul(pk, xs_t[ri].ap(pattern=[[H, rt], [_K_GROUP, _P]], offset=g * _K_GROUP * _P + t), q_b[ri])
            nisa.tensor_copy(dst=xk[:, s * _C:(s + 1) * _C], src=pk,
                             engine=nisa.engine.vector if s % 2 == 0 else nisa.engine.scalar)
        return xk

    def load_weights(e, k, chunk, static=True):
        kw = _STATIC if static else {}
        wd = d_bufs[k % _D_BUFFERS]
        for i in range(I_TILES):
            nisa.dma_copy(dst=wd[:, i * H:(i + 1) * H], src=Wd.ap(pattern=[[H, _P], [1, H]], offset=(e * I + i * _P) * H),
                          **kw)
        wg = []
        for g in range(G):
            buf = gu_bufs[chunk % _GU_BUFFERS]
            chunk += 1
            nisa.dma_copy(dst=buf.reshape((_P, _K_GROUP, I2)),
                          src=Wgu.ap(pattern=[[_K_GROUP * I2, _P], [I2, _K_GROUP], [1, I2]],
                                     offset=(e * H + g * _K_GROUP * _P) * I2), **kw)
            wg.append(buf)
        srow = _sb((1, I2))
        nisa.dma_copy(dst=srow, src=Sgu.ap(pattern=[[I2, 1], [1, I2]], offset=e * I2), **kw)
        sdrow = _sb((1, H))
        nisa.dma_copy(dst=sdrow, src=Sd.ap(pattern=[[H, 1], [1, H]], offset=e * H), **kw)
        return wd, wg, srow, sdrow, chunk

    def gate_up(xk, wg, srow, a_c):
        """h (scaled by the slot affinities), as hw chunks [C, IC] bf16."""
        hws = []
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
            nisa.tensor_tensor(dst=hr, data1=sg, data2=uf, op=nl.multiply, engine=nisa.engine.vector)
            hws.append(hr)  # the slot affinities scale the down output (down_combine): one POOL op less a chunk
        return hws

    def down_combine(hws, wd, sdrow, qt, a_c):
        hsT = _sb((_P, I_TILES * _C), BF)
        for c in range(NCH):
            for j in range(J):
                i = c * J + j
                ph = nl.ndarray((_P, _C), dtype=F32, buffer=nl.psum)
                nisa.nc_matmul(ph, hws[c][:, j * _P:(j + 1) * _P], ident)
                nisa.tensor_copy(dst=hsT[:, i * _C:(i + 1) * _C], src=ph, engine=nisa.engine.scalar)
        for n in range(NOB):
            psd = nl.ndarray((_P, _NO), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(psd, ones_p, sdrow[:, n * _NO:(n + 1) * _NO])
            sdb = _sb((_P, _NO))
            nisa.tensor_copy(dst=sdb, src=psd, engine=nisa.engine.scalar)
            py = nl.ndarray((_C, _NO), dtype=F32, buffer=nl.psum)
            for i in range(I_TILES):
                nisa.nc_matmul(py, hsT[:, i * _C:(i + 1) * _C], wd[:, i * H + n * _NO:i * H + (n + 1) * _NO])
            # yg in fp32, combined as two bf16 terms (hi + lo: ~16 significant bits), so that the expert outputs add
            # up in fp32 PSUM without a bf16 rounding of each expert's output (as moe_stream_decode_kernel)
            ygf = _sb((_C, _NO))  # (down * slot affinity) * down scale, one DVE op
            nisa.scalar_tensor_tensor(dst=ygf, data=py, op0=nl.multiply, operand0=a_c, op1=nl.multiply, operand1=sdb)
            yg = _sb((_C, _NO), BF)
            nisa.tensor_copy(dst=yg, src=ygf, engine=nisa.engine.scalar)
            yl = _sb((_C, _NO), BF)  # bf16(ygf - yg): the fp32 difference is exact, then one rounding
            nisa.tensor_tensor(dst=yl, data1=ygf, data2=yg, op=nl.subtract, engine=nisa.engine.vector)
            for ri, (r0, rt) in enumerate(ROW_TILES):
                pcb = nl.ndarray((rt, _NO), dtype=F32, buffer=nl.psum)
                nisa.nc_matmul(pcb, qt[:, r0:r0 + rt], yg)
                nisa.nc_matmul(pcb, qt[:, r0:r0 + rt], yl)
                nisa.tensor_tensor(dst=acc[ri][:, n * _NO:(n + 1) * _NO], data1=pcb,
                                   data2=acc[ri][:, n * _NO:(n + 1) * _NO], op=nl.add, engine=nisa.engine.vector)

    gu_bufs = [_sb((_P, _K_GROUP * I2), WDT) for _ in range(_GU_BUFFERS)]
    d_bufs = [_sb((_P, I_TILES * H), WDT) for _ in range(_D_BUFFERS)]
    acc = []
    for r0, rt in ROW_TILES:
        t_ = _sb((rt, H))
        nisa.memset(t_, 0.0)
        acc.append(t_)

    # routing of the first capacity tile: experts 0 and 1 before the expert loop, expert k + 2 during expert k
    routing = [build_routing(e0 + k, 0) for k in range(min(2, EL))]

    chunk = 0
    xk_next = gather(routing[0][0])
    for k in range(EL):
        e = e0 + k
        wd, wg, srow, sdrow, chunk = load_weights(e, k, chunk)
        xk = xk_next
        hws = gate_up(xk, wg, srow, routing[k][2])
        if k + 1 < EL:
            xk_next = gather(routing[k + 1][0])  # the PE gathers the next expert during this expert's activations
        if k + 2 < EL:
            routing.append(build_routing(e0 + k + 2, 0))
        down_combine(hws, wd, sdrow, routing[k][1], routing[k][2])

    # second capacity tiles: ONE dynamic loop that runs 1 time if any local expert of either program has more than C
    # rows (the same trip count on both programs), and computes the second tile of every expert position (an expert
    # without more than C rows has an empty tile). The common case runs no body and pays one set of barriers.
    n_any = _sb((1, 1), I32)
    nisa.tensor_reduce(dst=n_any, data=n2, op=nl.maximum, axis=1)
    n_reg = nisa.register_alloc()
    nisa.register_load(n_reg, n_any)

    def _overflow_body(_i):
        for k in range(EL):
            e = e0 + k
            wd, wg, srow, sdrow, _ = load_weights(e, k, 0, static=False)
            q_b, qt, a_c = build_routing(e, 1)
            down_combine(gate_up(gather(q_b), wg, srow, a_c), wd, sdrow, qt, a_c)

    nl.fori_loop(0, n_reg, _overflow_body)
    for t_ in acc:
        nisa.core_barrier(t_, (0, 1))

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
