# SPDX-License-Identifier: Apache-2.0
"""Streaming MoE decode kernel with per-expert row compaction, for more than 128 decode rows (Qwen3.5-122B-A10B at
EP16: 16 local experts, H 3072, I 1024, FP8 per-channel weights, bf16 activations).

moe_stream_decode_kernel computes every local expert for all R rows (the rows with affinity 0 included). At R = 256 that
is 2 row tiles of gate/up matmuls for each expert, and the PE sets the pace (0.67 ms a layer against 0.38 ms of weight
stream). An expert gets about R * top_k / E = 8 of the 256 rows. This kernel gathers the rows of each expert into a
capacity tile of 128 rows on the PE (one-hot matmul), so gate/up runs on one row tile. The h rows go back to the dense
rows with a second one-hot matmul that also applies the affinities, and the down projection stays dense (as in
moe_stream_decode_kernel).

An expert can get more than 128 rows (for example many identical requests). Its rows 128 .. 255 go in a second capacity
tile, which a dynamic loop runs 0 or 1 times (trip count n2[e] = 1 if the expert has more than 128 rows). The loop body
has static addresses only. No row is dropped.

Inputs (moe_stream_compact_routing builds Q, P and n2 in the graph):
    x    [R, H]            bf16 rows (post-norm), 128 < R <= 256
    Q    [E, R, 2 C]       bf16 one-hot gather: Q[e, r, c] = 1 if row r is the c-th row (0-based) that routes to e
    P    [E, 2 C, R]       bf16 combine: P[e, c, r] = Q[e, r, c] * affinity[r, e]
    n2   [1, E]            int32: 1 if expert e has more than C rows, else 0
    Wgu  [E, H, 2I], Wd [E, I, H] fp8; Sgu [E, 1, 2I], Sd [E, 1, H] fp32 (as moe_stream_decode_kernel)
Output:
    y    [R, H]            fp32 partial sum of this rank
"""

import nki.isa as nisa
import nki.language as nl
import torch

F32, BF = nl.float32, nl.bfloat16
_P = 128
_C = 128  # rows of one capacity tile
_K_GROUP = 8
_GU_BUFFERS = 5
_D_BUFFERS = 2
_IC = 512
_STATIC = dict(dge_mode=nisa.dge_mode.none)


def _sb(shape, dt=F32):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def moe_stream_compact_kernel(x, Q, P, n2, Wgu, Wd, Sgu, Sd):
    R, H = x.shape
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    E = Q.shape[0]
    I2 = Wgu.shape[2]
    I = I2 // 2
    IC = min(_IC, I)
    NCH = I // IC
    KT = H // _P
    HT = KT
    G = KT // _K_GROUP
    EL = E // NC
    e0 = pid * EL
    ROW_TILES = [(r0, min(_P, R - r0)) for r0 in range(0, R, _P)]
    I_TILES = I // _P
    J = IC // _P
    WDT = Wgu.dtype
    assert Q.shape[2] == 2 * _C and _C < R <= 2 * _C, (Q.shape, R)
    assert H % (_P * _K_GROUP) == 0 and I % IC == 0 and IC % _P == 0, (H, I, IC)

    ident = _sb((_P, _P), BF)
    io_p = _sb((_P, 1))
    nisa.iota(io_p, [[0, 1]], offset=0, channel_multiplier=1)
    io_f = _sb((_P, _P))
    nisa.iota(io_f, [[1, _P]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=ident, data=io_f, op0=nl.equal, operand0=io_p)
    identf32 = _sb((_P, _P))
    nisa.tensor_copy(dst=identf32, src=ident)
    ones_p = _sb((1, _P))
    nisa.memset(ones_p, 1.0)

    # the dense rows, row tile by row tile (the gather reads them as stationary K-layout slices)
    xs_t = []
    for r0, rt in ROW_TILES:
        xs = _sb((rt, H), BF)
        nisa.dma_copy(dst=xs, src=x[r0:r0 + rt, :])
        xs_t.append(xs)
    n2_sb = _sb((1, E), nl.int32)
    nisa.dma_copy(dst=n2_sb, src=n2)

    sdn = _sb((EL, H))
    nisa.dma_copy(dst=sdn, src=Sd.ap(pattern=[[H, EL], [1, H]], offset=e0 * H), **_STATIC)
    sd_all = _sb((_P, EL * HT))
    for t in range(HT):
        pst = nl.ndarray((_P, EL), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(pst, sdn[:, t * _P:(t + 1) * _P], identf32[0:EL, 0:EL])
        nisa.tensor_copy(dst=sd_all.ap(pattern=[[EL * HT, _P], [HT, EL]], offset=t), src=pst)

    gu_bufs = [_sb((_P, _K_GROUP * I2), WDT) for _ in range(_GU_BUFFERS)]
    d_bufs = [_sb((_P, I_TILES * H), WDT) for _ in range(_D_BUFFERS)]
    accT = _sb((_P, HT * R))
    nisa.memset(accT, 0.0)
    hsT = _sb((_P, I_TILES * R), BF)  # dense h^T (affinity applied): I tile i in the columns [i R, (i + 1) R)
    HPB = max(1, 512 // R)

    def capacity_tile(e, wg, srow, q_t, p_t, ct, accumulate):
        """Gate/up of expert e on capacity tile ct (rows ct C .. ct C + C - 1 of the expert), then h scattered to the
        dense rows of hsT (written, or added to if accumulate)."""
        # gather: xc[:, s C + c] = x[row of slot c, K-layout slice s] = sum_r x[r, slice s] Q[e, r, ct C + c]
        xk = _sb((_P, KT * _C), BF)
        for s in range(KT):
            g, t = divmod(s, _K_GROUP)
            pk = nl.ndarray((_P, _C), dtype=F32, buffer=nl.psum)
            for ri, (r0, rt) in enumerate(ROW_TILES):
                nisa.nc_matmul(pk, xs_t[ri].ap(pattern=[[H, rt], [_K_GROUP, _P]], offset=g * _K_GROUP * _P + t),
                               q_t[ri][:, ct * _C:(ct + 1) * _C])
            nisa.tensor_copy(dst=xk[:, s * _C:(s + 1) * _C], src=pk)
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
            hc = _sb((_C, IC), BF)
            nisa.tensor_tensor(dst=hc, data1=sg, data2=uf, op=nl.multiply, engine=nisa.engine.gpsimd)
            # scatter: hsT[i-tile, r] (+)= sum_c h[c, i-tile] P[e, ct C + c, r] (the affinities are in P)
            for j in range(J):
                i = c * J + j
                ph = nl.ndarray((_P, R), dtype=F32, buffer=nl.psum)
                nisa.nc_matmul(ph, hc[:, j * _P:(j + 1) * _P], p_t[ct])
                if accumulate:
                    nisa.tensor_tensor(dst=hsT[:, i * R:(i + 1) * R], data1=hsT[:, i * R:(i + 1) * R], data2=ph,
                                       op=nl.add)
                else:
                    nisa.tensor_copy(dst=hsT[:, i * R:(i + 1) * R], src=ph, engine=nisa.engine.scalar)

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
        # this expert's one-hot gather (row tiles on the partitions) and combine (capacity tiles on the partitions)
        q_t = []
        for r0, rt in ROW_TILES:
            q = _sb((rt, 2 * _C), BF)
            nisa.dma_copy(dst=q, src=Q[e, r0:r0 + rt, :])
            q_t.append(q)
        p_t = []
        for ct in range(2):
            p = _sb((_C, R), BF)
            nisa.dma_copy(dst=p, src=P[e, ct * _C:(ct + 1) * _C, :])
            p_t.append(p)

        capacity_tile(e, wg, srow, q_t, p_t, 0, accumulate=False)
        # the second capacity tile only if the expert has more than C rows (trip count 0 or 1)
        n_reg = nisa.register_alloc()
        nisa.register_load(n_reg, n2_sb[0:1, e:e + 1])

        def _overflow_body(_i, e=e, wg=wg, srow=srow, q_t=q_t, p_t=p_t):
            capacity_tile(e, wg, srow, q_t, p_t, 1, accumulate=True)

        nl.fori_loop(0, n_reg, _overflow_body)

        # down (dense rows): y^T[t] += Sd[e, t] * sum_i Wd[e, i, t]^T @ h^T[i]
        for b0 in range(0, HT, HPB):
            nb = min(HPB, HT - b0)
            pyt = nl.ndarray((_P, nb * R), dtype=F32, buffer=nl.psum)
            for tt in range(nb):
                t = b0 + tt
                for i in range(I_TILES):
                    nisa.nc_matmul(pyt[:, tt * R:(tt + 1) * R], wd[:, i * H + t * _P:i * H + (t + 1) * _P],
                                   hsT[:, i * R:(i + 1) * R])
            scaled = _sb((_P, nb * R))
            nisa.tensor_tensor(dst=scaled, data1=pyt,
                               data2=sd_all.ap(pattern=[[EL * HT, _P], [1, nb], [0, R]], offset=k * HT + b0),
                               op=nl.multiply)
            nisa.tensor_tensor(dst=accT[:, b0 * R:(b0 + nb) * R], data1=accT[:, b0 * R:(b0 + nb) * R], data2=scaled,
                               op=nl.add, engine=nisa.engine.gpsimd)

    y = nl.ndarray((R, H), dtype=F32, buffer=nl.shared_hbm)
    HW = H // NC
    for r0, rt in ROW_TILES:
        ys = _sb((rt, H))
        for t in range(HT):
            pt2 = nl.ndarray((rt, _P), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(pt2, accT[:, t * R + r0:t * R + r0 + rt], identf32)
            nisa.tensor_copy(dst=ys[:, t * _P:(t + 1) * _P], src=pt2)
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


def moe_stream_compact_routing(aff: torch.Tensor):
    """Q [E, R, 2C] bf16, P [E, 2C, R] bf16 and n2 [1, E] int32 of moe_stream_compact_kernel from the dense local
    affinities aff [R, E] (0 for the experts a row does not route to)."""
    R, E = aff.shape
    m = aff > 0
    pos = torch.cumsum(m.to(torch.int32), dim=0) - 1  # [R, E]: the slot of each routed row
    slots = torch.arange(2 * _C, device=aff.device, dtype=torch.int32)
    q = ((pos.unsqueeze(-1) == slots) & m.unsqueeze(-1)).to(torch.bfloat16)  # [R, E, 2C]
    Q = q.permute(1, 0, 2).contiguous()
    P = (q * aff.to(torch.bfloat16).unsqueeze(-1)).permute(1, 2, 0).contiguous()  # [E, 2C, R]
    n2 = (m.to(torch.int32).sum(dim=0) > _C).to(torch.int32).reshape(1, E)
    return Q, P, n2
