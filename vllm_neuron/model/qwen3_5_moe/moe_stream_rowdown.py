# SPDX-License-Identifier: Apache-2.0
"""Streaming MoE decode kernel with the down projection in the row layout, for Qwen3.5-122B-A10B at EP16 (16 local experts, H 3072, I 1024), FP8 per-channel
weights, bf16 activations (W8A16), up to 256 decode rows in one call.

Design (after the weight-streaming expert kernels d2l_expert.py of GLM-5.2 and moe_stream_fp8_kernel_v15.py of
Qwen3-Omni): the kernel streams the weights of every local expert in a fixed order. A row that does not route to an
expert has affinity 0 for it. Every weight address is static, so each weight DMA runs on descriptors that the runtime
builds before the run (dge_mode none). At 64 or more decode rows every local expert gets rows, so the stream reads no
extra bytes.

Changes from v15:
  - Gate/up weights stream in their checkpoint layout [E, H, 2I] (the prefill moe_cte reads the same tensor), one K
    group (1024 rows of H) at a time: a partition reads 8 consecutive rows, one 16 KiB run (2I = 2048 bytes a row). A
    ring of _GU_BUFFERS K-group buffers (16 KiB a partition each) holds the 3 groups of one expert and the first groups
    of the next. A whole expert (72 KiB a partition with its down weights) does not fit twice in SBUF.
  - Rows go in tiles of up to 128 (the PSUM partitions). All row tiles use the same weight chunk in SBUF, so the weights
    stream once for up to 256 rows.
  - The scales stay fp32. The gate/up scales are broadcast over the partitions on the PE, once per expert chunk.

LNC2: program p streams the experts [p E / 2, (p + 1) E / 2). The two programs exchange halves of their partial outputs
at the end.

Row-layout down (this file; moe_stream_decode.py has the H-major down): h^T row tile i (I on the partitions, at most
128 rows) is the stationary and the fp8 down weights move 512 output columns at a time, so the down takes
I / 128 * H / 512 matmuls for each row tile (96 for 256 rows) in place of H / 128 * I / 128 (192) that move R columns.
The output is in the row layout, so the final transposes go away. The down scales multiply each output column.

Per expert e (rows r, local affinity a[r, e]):
    g, u = (x @ Wg_fp8) * Sg, (x @ Wu_fp8) * Su        bf16 stationary rows, fp8 moving weights, scaled out of PSUM
    h    = silu(g) * u * a[:, e]
    y^T += Sd * (Wd_fp8^T @ h^T)                        fp8 stationary down weights, H on the partitions, so the
                                                        per-output-channel scale is a per-partition scalar
Inputs:
    x    [R, H]               bf16 rows (post-norm), R <= 256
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

F32, BF = nl.float32, nl.bfloat16
_P = 128
_K_GROUP = 8  # rows a partition holds per K group (d2l_expert.py's r)
_GU_BUFFERS = 5  # gate/up K groups in flight (an expert has H / 1024 = 3)
_IC = 512  # gate/up output columns of one PSUM bank (fp32)
_D_BUFFERS = 2  # down weights of experts in flight
_STATIC = dict(dge_mode=nisa.dge_mode.none)


def _sb(shape, dt=F32):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def moe_stream_rowdown_kernel(x, aff, Wgu, Wd, Sgu, Sd):
    R, H = x.shape
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    E = aff.shape[1]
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
    I_TILES = I // _P  # 128-row tiles of the intermediate (down contraction)
    J = IC // _P  # 128-column tiles of one gate/up chunk
    WDT = Wgu.dtype
    assert H % (_P * _K_GROUP) == 0 and I % IC == 0 and IC % _P == 0, (H, I, IC)
    assert R <= 512 and E % NC == 0, (R, E, NC)

    ident = _sb((_P, _P), BF)
    io_p = _sb((_P, 1))
    nisa.iota(io_p, [[0, 1]], offset=0, channel_multiplier=1)
    io_f = _sb((_P, _P))
    nisa.iota(io_f, [[1, _P]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=ident, data=io_f, op0=nl.equal, operand0=io_p)
    ones_p = _sb((1, _P))
    nisa.memset(ones_p, 1.0)

    # rows in the K layout, row tile by row tile: xk[:, s R + r] = x[r, g 1024 + p 8 + t], s = g 8 + t
    xk = _sb((_P, KT * R), BF)
    a_t = []
    for r0, rt in ROW_TILES:
        xs = _sb((rt, H), BF)
        nisa.dma_copy(dst=xs, src=x[r0:r0 + rt, :])
        for s in range(KT):
            g, t = divmod(s, _K_GROUP)
            pt = nl.ndarray((_P, rt), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(pt, xs.ap(pattern=[[H, rt], [_K_GROUP, _P]], offset=g * _K_GROUP * _P + t),
                           ident[0:rt, 0:rt])
            nisa.tensor_copy(dst=xk[:, s * R + r0:s * R + r0 + rt], src=pt)
        a = _sb((rt, E))
        nisa.dma_copy(dst=a, src=aff[r0:r0 + rt, :])
        a_t.append(a)

    gu_bufs = [_sb((_P, _K_GROUP * I2), WDT) for _ in range(_GU_BUFFERS)]
    d_bufs = [_sb((_P, I_TILES * H), WDT) for _ in range(_D_BUFFERS)]
    acc = []  # y in the row layout, row tile by row tile
    for r0, rt in ROW_TILES:
        t_ = _sb((rt, H))
        nisa.memset(t_, 0.0)
        acc.append(t_)
    hsT = _sb((_P, I_TILES * R), BF)  # h^T of one expert: I tile i in the columns [i R, (i + 1) R)
    NO = 512  # down output columns of one PSUM bank (fp32)
    NOB = H // NO

    chunk = 0
    for k in range(EL):
        e = e0 + k
        # down weights of this expert: I tile i on the partitions, one 3 KiB row a partition
        wd = d_bufs[k % _D_BUFFERS]
        for i in range(I_TILES):
            nisa.dma_copy(dst=wd[:, i * H:(i + 1) * H], src=Wd.ap(pattern=[[H, _P], [1, H]], offset=(e * I + i * _P) * H),
                          **_STATIC)
        # gate/up weights of this expert, K group by K group: a partition reads 8 consecutive rows (one 8 x 2I run)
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
        for c in range(NCH):
            # the chunk's gate and up scales broadcast over the partitions: ones^T @ s (fp32 on the PE)
            sgb = _sb((_P, 2 * IC))
            for half, col in ((0, c * IC), (1, I + c * IC)):
                ps = nl.ndarray((_P, IC), dtype=F32, buffer=nl.psum)
                nisa.nc_matmul(ps, ones_p, srow[:, col:col + IC])
                nisa.tensor_copy(dst=sgb[:, half * IC:(half + 1) * IC], src=ps, engine=nisa.engine.scalar)
            for ri, (r0, rt) in enumerate(ROW_TILES):
                pg = nl.ndarray((rt, IC), dtype=F32, buffer=nl.psum)
                pu = nl.ndarray((rt, IC), dtype=F32, buffer=nl.psum)
                for s in range(KT):
                    g, t = divmod(s, _K_GROUP)
                    xs_ = xk[:, s * R + r0:s * R + r0 + rt]
                    nisa.nc_matmul(pg, xs_, wg[g][:, t * I2 + c * IC:t * I2 + (c + 1) * IC])
                    nisa.nc_matmul(pu, xs_, wg[g][:, t * I2 + I + c * IC:t * I2 + I + (c + 1) * IC])
                gf = _sb((rt, IC))
                nisa.tensor_tensor(dst=gf, data1=pg, data2=sgb[0:rt, 0:IC], op=nl.multiply)
                uf = _sb((rt, IC), BF)
                nisa.tensor_tensor(dst=uf, data1=pu, data2=sgb[0:rt, IC:2 * IC], op=nl.multiply)
                sg = _sb((rt, IC), BF)
                nisa.activation(dst=sg, data=gf, op=nl.silu)
                hr = _sb((rt, IC), BF)
                nisa.tensor_tensor(dst=hr, data1=sg, data2=uf, op=nl.multiply, engine=nisa.engine.gpsimd)
                hw = _sb((rt, IC), BF)
                nisa.tensor_scalar(dst=hw, data=hr, op0=nl.multiply, operand0=a_t[ri][:, e:e + 1],
                                   engine=nisa.engine.gpsimd)
                for j in range(J):
                    i = c * J + j
                    ph = nl.ndarray((_P, rt), dtype=F32, buffer=nl.psum)
                    nisa.nc_matmul(ph, hw[:, j * _P:(j + 1) * _P], ident[0:rt, 0:rt])
                    nisa.tensor_copy(dst=hsT[:, i * R + r0:i * R + r0 + rt], src=ph, engine=nisa.engine.scalar)

        # down in the row layout: y[r, n] += Sd[e, n] * sum_i h^T[i, r]^T Wd[e, i, n], 512 output columns a bank
        for n in range(NOB):
            psd = nl.ndarray((_P, NO), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(psd, ones_p, sdrow[:, n * NO:(n + 1) * NO])
            sdb = _sb((_P, NO))
            nisa.tensor_copy(dst=sdb, src=psd, engine=nisa.engine.scalar)
            for ri, (r0, rt) in enumerate(ROW_TILES):
                py = nl.ndarray((rt, NO), dtype=F32, buffer=nl.psum)
                for i in range(I_TILES):
                    nisa.nc_matmul(py, hsT[:, i * R + r0:i * R + r0 + rt], wd[:, i * H + n * NO:i * H + (n + 1) * NO])
                scaled = _sb((rt, NO))
                nisa.tensor_tensor(dst=scaled, data1=py, data2=sdb[0:rt, :], op=nl.multiply, engine=nisa.engine.vector)
                nisa.tensor_tensor(dst=acc[ri][:, n * NO:(n + 1) * NO], data1=acc[ri][:, n * NO:(n + 1) * NO],
                                   data2=scaled, op=nl.add, engine=nisa.engine.gpsimd)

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
