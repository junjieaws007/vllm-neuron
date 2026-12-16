# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 gated full-attention decode step for one TP rank (NKI, LNC 1 or 2), paged FP8 KV with K stored transposed.

Ported from sglang-neuron (Apache-2.0), sglang_neuron/models/qwen35/kernels/giga/attn_decode.py, attn_decode_tkg on
its paged path with the "pd" K page layout. Changes for vLLM-Neuron on trn2:
  - The rows of the decode batch are split over the LNC programs, and each program runs chunks of at most
    128 // nq rows (the scores of all (row, head) pairs of a chunk share one PSUM tile).
  - FP8 KV cache (e4m3, static scale 1.0): the K and V pages stay fp8 in SBUF and are the moving operands of the
    score and P.V matmuls (the stationary operands are bf16). The new token's K and V are rounded to fp8 before they
    take part, as the cache read of a write-then-read step would give them.
  - The kernel does not write the cache: it returns the new token's K (normed, roped) and V, token-major bf16, and the
    caller writes them (the history read never depends on this step's write).
  - The gate weight is read in its natural [H, nq * d] layout.
  - No split-K (spans up to _SPLIT_MAX positions only) and no slot-pool path.

  out = o_proj( attention(q, K, V) * sigmoid(x W_gate) )   (this rank's heads: a partial sum over TP)

Inputs:
  x [N, H] bf16 (after the input RMSNorm); w_qkv [H, (nq + 2) d] bf16 (q heads | k | v); q_norm_w, k_norm_w [1, d]
  fp32 (raw zero-centred weights: the kernel uses 1 + w); w_gate [H, nq d] bf16; cos, sin [N, ROT / 2] fp32
  (cos / sin of position * inv_freq); k_cache [NPAGE, 128, DH * PG] fp8 ("pd": partition p of a page holds dims
  j * 128 + p, j < DH, each a run of PG positions); v_cache [NPAGE, PG, d] fp8 (token-major pages); pos [N, 1] int32
  (position of the new token = history length); w_o [nq d, H] bf16; block_table [N, MP] int32 (page ids; entries past
  a row's length must name a page with finite data).
Outputs: out [N, H] bf16 (o_proj partial), k_new [N, d] bf16, v_new [N, d] bf16 (the new token's K and V).
"""

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
ROT = 64  # rotary dims (partial_rotary_factor 0.25 of head_dim 256)
SCH = 2048  # score columns per PSUM pass (fp32: 4 banks)
MCH = 512  # fp32 columns per PSUM bank
NEG = 30000.0
FP8_MAX = 240.0  # largest finite e4m3 value on trn2
_SPLIT_MAX = 16384
HW = nisa.dge_mode.hwdge
# the K column write: "row" = one hardware-DGE DMA a row (register offset), "vector" = one vector-offset DMA for all rows
import os as _os
_K_WRITE = _os.environ.get("VLLM_NEURON_BACKEND_QWEN35_ATTN_Q35_KWRITE", "row")
_QI = [0]


def _dma_q(dst, src):
    """A paged history DMA on the hardware DGE, alternating the SP and ACT queues."""
    eng = nisa.engine.sync if _QI[0] % 2 == 0 else nisa.engine.scalar
    _QI[0] += 1
    nisa.dma_copy(dst=dst, src=src, dge_mode=HW, engine=eng)


def _page_segs(s0, sw, PG):
    """Split logical positions [s0, s0 + sw) at page boundaries: [(page j, offset in page, width, offset in chunk)]."""
    segs = []
    s = s0
    while s < s0 + sw:
        jp = s // PG
        o = s - jp * PG
        w = min(PG - o, s0 + sw - s)
        segs.append((jp, o, w, s - s0))
        s += w
    return segs


def _fp8_round(dst, src, shape, fp8):
    """dst (bf16) = bf16(fp8(clamp(src))): the value a fp8 cache write then read gives (fp8: the cache dtype)."""
    t = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=t, data=src, op0=nl.minimum, operand0=FP8_MAX, op1=nl.maximum, operand1=-FP8_MAX)
    q8 = nl.ndarray(shape, dtype=fp8, buffer=nl.sbuf)
    nisa.tensor_copy(dst=q8, src=t)
    nisa.tensor_copy(dst=dst, src=q8)


def _cache_views(k_cache, v_cache):
    """K [NPAGE, 128, DH PG] ("pd") and V [NPAGE, PG, d] views of the caches, given either as those 3-D views or as the
    [NPAGE, 1, PG, d] cache tensors."""
    if len(v_cache.shape) == 4:
        npg, _, pg, d = v_cache.shape
        return k_cache.reshape((npg, P, (d // P) * pg)), v_cache.reshape((npg, pg, d))
    return k_cache, v_cache


def _log2(n):
    assert n > 0 and n & (n - 1) == 0, n
    return n.bit_length() - 1


def _page_loc(block_table, pos, r0, np_, nb, MP, PG, shift):
    """Write location (page << shift) | (pos & (PG - 1)) of the new token of rows r0 .. r0 + np_ * nb, with
    page = bt[b, pos >> log2 PG] (a one-hot over the row's MP entries and a sum: exact in fp32 for ids < 2^24).
    Tile [np_, nb]: (1, B) = all rows on one partition (per-row scalar offsets), (B, 1) = one row a partition (vector
    offsets). From sglang-neuron attn_decode.py (_page_loc), with the row offset r0."""
    bt_i = nl.ndarray((np_, nb, MP), dtype=nl.int32, buffer=nl.sbuf)
    pos_rep = nl.ndarray((np_, nb, MP), dtype=nl.int32, buffer=nl.sbuf)
    pos_i = nl.ndarray((np_, nb), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bt_i, src=block_table.ap(pattern=[[nb * MP, np_], [MP, nb], [1, MP]], offset=r0 * MP))
    nisa.dma_copy(dst=pos_rep, src=pos.ap(pattern=[[nb, np_], [1, nb], [0, MP]], offset=r0))
    nisa.dma_copy(dst=pos_i, src=pos.ap(pattern=[[nb, np_], [1, nb]], offset=r0))
    lo = nl.ndarray((np_, nb, MP), dtype=nl.int32, buffer=nl.sbuf)  # j * PG
    nisa.iota(lo, pattern=[[0, nb], [PG, MP]], offset=0, channel_multiplier=0)
    dif = nl.ndarray((np_, nb, MP), dtype=nl.float32, buffer=nl.sbuf)  # pos - j * PG
    nisa.tensor_tensor(dst=dif, data1=pos_rep, data2=lo, op=nl.subtract)
    ge = nl.ndarray((np_, nb, MP), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ge, data=dif, op0=nl.greater_equal, operand0=0.0)
    oh = nl.ndarray((np_, nb, MP), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=oh, data=dif, op0=nl.less, operand0=float(PG))
    nisa.tensor_tensor(dst=oh, data1=oh, data2=ge, op=nl.multiply)
    btf = nl.ndarray((np_, nb, MP), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=btf, src=bt_i)
    nisa.tensor_tensor(dst=oh, data1=oh, data2=btf, op=nl.multiply)
    pgf = nl.ndarray((np_, nb), dtype=nl.float32, buffer=nl.sbuf)
    for i in range(nb):
        nisa.tensor_reduce(dst=pgf[:, i:i + 1], op=nl.add, data=oh[:, i, :], axis=1)
    loc = nl.ndarray((np_, nb), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=loc, src=pgf)
    nisa.tensor_scalar(dst=loc, data=loc, op0=nl.left_shift, operand0=shift)
    off = nl.ndarray((np_, nb), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=off, data=pos_i, op0=nl.bitwise_and, operand0=PG - 1)
    nisa.tensor_tensor(dst=loc, data1=loc, data2=off, op=nl.bitwise_or)
    return loc


def _write_kv(k_cache, v_cache, kT8, k8row, v8, pos, block_table, r0, B, d, PG, MP):
    """The new token's K^T column ("pd": dim j * 128 + p at page row p, run j) and V row at (page, pos & (PG - 1)).
    K: one DMA a row, the flat element offset (page << log2(d PG)) | off as its register scalar offset. V: one
    vector-offset DMA for all rows over the [NPAGE PG, d] view. From sglang-neuron attn_decode.py (_write_kv_paged)."""
    NPAGE = v_cache.shape[0]
    DH = d // P
    if _K_WRITE == "vector":  # one vector-offset DMA: row b on partition b, its 256 elements at (p, j) offsets
        xk = _page_loc(block_table, pos, r0, B, 1, MP, PG, _log2(d * PG))
        k_flat = k_cache.reshape((NPAGE * d * PG, 1))
        nisa.dma_copy(dst=k_flat.ap(pattern=[[1, B], [PG, DH], [DH * PG, P]], offset=0, vector_offset=xk,
                                    indirect_dim=0), src=k8row, dge_mode=nisa.dge_mode.swdge)
    else:
        xk = _page_loc(block_table, pos, r0, 1, B, MP, PG, _log2(d * PG))
        k_flat = k_cache.reshape((NPAGE * d * PG, 1))
        for b in range(B):
            xr = nisa.register_alloc()
            nisa.register_load(xr, xk[0:1, b:b + 1])
            eng = nisa.engine.sync if b % 2 == 0 else nisa.engine.scalar
            nisa.dma_copy(dst=k_flat.ap(pattern=[[DH * PG, P], [PG, DH], [1, 1]], offset=0, scalar_offset=xr,
                                        indirect_dim=0),
                          src=kT8.ap(pattern=[[DH * B, P], [B, DH], [1, 1]], offset=b), dge_mode=HW, engine=eng)
    v_off = _page_loc(block_table, pos, r0, B, 1, MP, PG, _log2(PG))
    v_flat = v_cache.reshape((NPAGE * PG, d))
    nisa.dma_copy(dst=v_flat.ap(pattern=[[d, B], [1, d]], offset=0, vector_offset=v_off, indirect_dim=0), src=v8,
                  dge_mode=nisa.dge_mode.swdge)


def _attn_rows(x, w_qkv, q_norm_w, k_norm_w, w_gate, cos, sin, k_cache, v_cache, pos, w_o, block_table, out, k_out,
               v_out, r0, B, write):
    """Rows [r0, r0 + B) of the batch (B * nq <= 128)."""
    N, H = x.shape
    d = v_cache.shape[2]
    PG = v_cache.shape[1]
    MP = block_table.shape[1]
    S = MP * PG
    nd = w_gate.shape[1]
    nq = nd // d
    H1 = H // P
    DH = d // P
    R = B * nq
    NQKV = (nq + 2) * d
    n_ot = nd // P
    half = ROT // 2

    # block table rows of this chunk on one partition: bt_row[0, b * MP + j] = page id of row b's logical page j
    bt_row = nl.ndarray((1, B * MP), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bt_row, src=block_table.ap(pattern=[[B * MP, 1], [1, B * MP]], offset=r0 * MP))

    # ---------------- x^T [128, H1, B] ----------------
    x_sb = nl.ndarray((B, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x[r0:r0 + B, :])
    xT = nl.ndarray((P, H1, B), dtype=nl.bfloat16, buffer=nl.sbuf)
    for h1 in range(H1):
        tp = nl.ndarray((P, B), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=x_sb[:, h1 * P:(h1 + 1) * P])
        nisa.tensor_copy(dst=xT[:, h1, :], src=tp)

    # ---------------- QKV projection (tokens stationary) -> token-major bf16 [B, NQKV] ----------------
    qkv = nl.ndarray((B, NQKV), dtype=nl.bfloat16, buffer=nl.sbuf)
    for c0 in range(0, NQKV, MCH):
        cn = min(MCH, NQKV - c0)
        wq = nl.ndarray((P, H1, MCH), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wq[:, :, 0:cn], src=w_qkv.ap(pattern=[[NQKV, P], [P * NQKV, H1], [1, cn]], offset=c0))
        ps = nl.ndarray((B, MCH), dtype=nl.float32, buffer=nl.psum)
        for h1 in range(H1):
            nisa.nc_matmul(ps[:, 0:cn], xT[:, h1, :], wq[:, h1, 0:cn])
        nisa.tensor_copy(dst=qkv[:, c0:c0 + cn], src=ps[:, 0:cn])

    # ---------------- Q/K zero-centred RMSNorm per head (fp32 math, bf16 out) ----------------
    NH = nq + 1  # q heads + the k head, contiguous in qkv
    wn = nl.ndarray((B, NH, d), dtype=nl.float32, buffer=nl.sbuf)
    for hh in range(NH):
        src = q_norm_w if hh < nq else k_norm_w
        nisa.dma_copy(dst=wn[:, hh, :], src=src.ap(pattern=[[0, B], [1, d]], offset=0))
    nisa.tensor_scalar(dst=wn, data=wn, op0=nl.add, operand0=1.0)
    ss = nl.ndarray((B, NH), dtype=nl.float32, buffer=nl.sbuf)
    for hh in range(NH):
        sq = nl.ndarray((B, d), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq, op=nl.square, data=qkv[:, hh * d:(hh + 1) * d], reduce_op=nl.add,
                               reduce_res=ss[:, hh:hh + 1])
    rs = nl.ndarray((B, NH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=rs, op=nl.rsqrt, data=ss, scale=1.0 / d, bias=1e-6)
    qk = nl.ndarray((B, NH, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    for hh in range(NH):
        nisa.scalar_tensor_tensor(dst=qk[:, hh, :], data=qkv[:, hh * d:(hh + 1) * d], op0=nl.multiply,
                                  operand0=rs[:, hh:hh + 1], op1=nl.multiply, operand1=wn[:, hh, :])

    # ---------------- partial RoPE on dims [0, ROT): rotate-half over those ROT dims ----------------
    cs = nl.ndarray((B, 2, NH, half), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs[:, 0, :, :], src=cos.ap(pattern=[[half, B], [0, NH], [1, half]], offset=r0 * half))
    nisa.dma_copy(dst=cs[:, 1, :, :], src=sin.ap(pattern=[[half, B], [0, NH], [1, half]], offset=r0 * half))
    x1 = qk[:, :, 0:half]
    x2 = qk[:, :, half:ROT]
    t1 = nl.ndarray((B, NH, half), dtype=nl.float32, buffer=nl.sbuf)
    t2 = nl.ndarray((B, NH, half), dtype=nl.float32, buffer=nl.sbuf)
    r1 = nl.ndarray((B, NH, half), dtype=nl.float32, buffer=nl.sbuf)
    r2 = nl.ndarray((B, NH, half), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t1, data1=x1, data2=cs[:, 0, :, :], op=nl.multiply)
    nisa.tensor_tensor(dst=t2, data1=x2, data2=cs[:, 1, :, :], op=nl.multiply)
    nisa.tensor_tensor(dst=r1, data1=t1, data2=t2, op=nl.subtract)  # x1 cos - x2 sin
    nisa.tensor_tensor(dst=t1, data1=x2, data2=cs[:, 0, :, :], op=nl.multiply)
    nisa.tensor_tensor(dst=t2, data1=x1, data2=cs[:, 1, :, :], op=nl.multiply)
    nisa.tensor_tensor(dst=r2, data1=t1, data2=t2, op=nl.add)  # x2 cos + x1 sin
    nisa.tensor_copy(dst=qk[:, :, 0:half], src=r1)
    nisa.tensor_copy(dst=qk[:, :, half:ROT], src=r2)

    # the new token's K and V (bf16, for the caller's cache write), and their fp8-rounded values for this step
    nisa.dma_copy(dst=k_out[r0:r0 + B, :], src=qk[:, nq, :])
    nisa.dma_copy(dst=v_out[r0:r0 + B, :], src=qkv[:, nd + d:nd + 2 * d])
    k8 = nl.ndarray((B, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    _fp8_round(k8, qk[:, nq, :], (B, d), k_cache.dtype)
    v_new = nl.ndarray((B, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    _fp8_round(v_new, qkv[:, nd + d:nd + 2 * d], (B, d), v_cache.dtype)

    # ---------------- query / new-key transposes ----------------
    # Qz[:, b, j, :] = q^T of row b (half j of d), scaled by d^-0.5, zero outside columns b*nq..b*nq+nq-1:
    # accumulating Qz_b . K_b^T over b gives every (row, head) pair its own row's scores.
    scale = float(d) ** -0.5
    qT = nl.ndarray((P, DH, B, nq), dtype=nl.bfloat16, buffer=nl.sbuf)
    for h in range(nq):
        for j in range(DH):
            tp = nl.ndarray((P, B), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=qk[:, h, j * P:(j + 1) * P])
            nisa.tensor_scalar(dst=qT[:, j, :, h], data=tp, op0=nl.multiply, operand0=scale)
    Qz = nl.ndarray((P, B, DH, R), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(Qz, 0.0)
    for b in range(B):
        nisa.tensor_copy(dst=Qz[:, b, :, b * nq:(b + 1) * nq], src=qT[:, :, b, :])
    kT_new = nl.ndarray((P, DH, B), dtype=nl.bfloat16, buffer=nl.sbuf)
    for j in range(DH):
        tp = nl.ndarray((P, B), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=k8[:, j * P:(j + 1) * P])
        nisa.tensor_copy(dst=kT_new[:, j, :], src=tp)

    # ---------------- history mask: column s valid iff s < pos[b] ----------------
    pos_r = nl.ndarray((R, 1), dtype=nl.int32, buffer=nl.sbuf)
    for b in range(B):
        nisa.dma_copy(dst=pos_r[b * nq:(b + 1) * nq, :], src=pos.ap(pattern=[[0, nq], [1, 1]], offset=r0 + b))
    pos_rf = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pos_rf, src=pos_r)
    iota_s = nl.ndarray((R, S), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(iota_s, pattern=[[1, S]], offset=0, channel_multiplier=0)
    bias = nl.ndarray((R, S), dtype=nl.float32, buffer=nl.sbuf)  # 0 (valid) or -NEG
    nisa.tensor_scalar(dst=bias, data=iota_s, op0=nl.less, operand0=pos_rf)
    nisa.tensor_scalar(dst=bias, data=bias, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=NEG)

    # ---------------- scores [R, S + 1]: history from the cache, last column = the new token ----------------
    sc = nl.ndarray((R, S + 1), dtype=nl.float32, buffer=nl.sbuf)
    for s0 in range(0, S, SCH):
        sw = min(SCH, S - s0)
        ps_s = nl.ndarray((R, SCH), dtype=nl.float32, buffer=nl.psum)
        npc = sw // PG
        for b in range(B):
            kTp = nl.ndarray((P, SCH // PG, DH * PG), dtype=k_cache.dtype, buffer=nl.sbuf)
            for c in range(npc):
                jp = s0 // PG + c
                _dma_q(kTp[:, c, :], k_cache.ap(pattern=[[DH * PG, P], [1, DH * PG]], offset=0,
                                                scalar_offset=bt_row[0:1, b * MP + jp:b * MP + jp + 1],
                                                indirect_dim=0))
            for j in range(DH):  # d-tile outer: consecutive matmuls share the stationary Qz[:, b, j]
                for c in range(npc):
                    for c0 in range(0, PG, MCH):
                        cn = min(MCH, PG - c0)
                        nisa.nc_matmul(ps_s[:, c * PG + c0:c * PG + c0 + cn], Qz[:, b, j, :],
                                       kTp[:, c, j * PG + c0:j * PG + c0 + cn])
        nisa.tensor_tensor(dst=sc[:, s0:s0 + sw], data1=ps_s[:, 0:sw], data2=bias[:, s0:s0 + sw], op=nl.add)
    ps_n = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.psum)
    for b in range(B):
        for j in range(DH):
            nisa.nc_matmul(ps_n, Qz[:, b, j, :], kT_new[:, j, b:b + 1])
    nisa.tensor_copy(dst=sc[:, S:S + 1], src=ps_n)

    # ---------------- softmax over the row (fp32), normalized P in bf16 ----------------
    mx = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=mx, op=nl.max, data=sc, axis=1)
    nisa.tensor_scalar(dst=mx, data=mx, op0=nl.multiply, operand0=-1.0)
    ex = nl.ndarray((R, S + 1), dtype=nl.float32, buffer=nl.sbuf)
    ssum = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=ex, op=nl.exp, data=sc, reduce_op=nl.add, reduce_res=ssum, bias=mx)
    rsum = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rsum, data=ssum)
    pb = nl.ndarray((R, S + 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pb, data=ex, op0=nl.multiply, operand0=rsum)

    # P^T chunks [128 positions, R] (+ the new-token column as a 1-row tile)
    NC = S // P
    PT = nl.ndarray((P, NC, R), dtype=nl.bfloat16, buffer=nl.sbuf)
    for c in range(NC):
        tp = nl.ndarray((P, R), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=pb[:, c * P:(c + 1) * P])
        nisa.tensor_copy(dst=PT[:, c, :], src=tp)
    PTn = nl.ndarray((1, R), dtype=nl.bfloat16, buffer=nl.sbuf)
    tpn = nl.ndarray((1, R), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=tpn, data=pb[:, S:S + 1])
    nisa.tensor_copy(dst=PTn, src=tpn)
    v_hbm = nl.ndarray((B, d), dtype=nl.bfloat16, buffer=nl.private_hbm)
    nisa.dma_copy(dst=v_hbm, src=v_new)
    v_row = nl.ndarray((1, B, d), dtype=nl.bfloat16, buffer=nl.sbuf)  # new V rows on one partition
    nisa.dma_copy(dst=v_row.reshape((1, B * d)), src=v_hbm.reshape((1, B * d)))

    # ---------------- P.V per row -> attn [B, nq*d] (via a small HBM hop to token-major) ----------------
    attn_hbm = nl.ndarray((B, nq, d), dtype=nl.bfloat16, buffer=nl.private_hbm)
    VCH = SCH // P
    for b in range(B):
        ps_o = nl.ndarray((nq, d), dtype=nl.float32, buffer=nl.psum)
        for c0 in range(0, NC, VCH):
            cn = min(VCH, NC - c0)
            vb = nl.ndarray((P, VCH, d), dtype=v_cache.dtype, buffer=nl.sbuf)
            for jp, o, w, dc in _page_segs(c0 * P, cn * P, PG):
                _dma_q(vb[:, dc // P:(dc + w) // P, :],
                       v_cache.ap(pattern=[[d, P], [P * d, w // P], [1, d]], offset=o * d,
                                  scalar_offset=bt_row[0:1, b * MP + jp:b * MP + jp + 1], indirect_dim=0))
            for c in range(cn):
                nisa.nc_matmul(ps_o, PT[:, c0 + c, b * nq:(b + 1) * nq], vb[:, c, :])
        nisa.nc_matmul(ps_o, PTn[:, b * nq:(b + 1) * nq], v_row[:, b, :])
        o_b = nl.ndarray((nq, d), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o_b, src=ps_o)
        nisa.dma_copy(dst=attn_hbm[b], src=o_b)

    if write:  # after this chunk's history reads (the new positions are past every row's history)
        kT8 = nl.ndarray((P, DH, B), dtype=k_cache.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=kT8, src=kT_new)  # exact: kT_new holds fp8-rounded values
        v8 = nl.ndarray((B, d), dtype=v_cache.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=v8, src=v_new)
        k8row = nl.ndarray((B, d), dtype=k_cache.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=k8row, src=k8)
        _write_kv(k_cache, v_cache, kT8, k8row, v8, pos, block_table, r0, B, d, PG, MP)

    # ---------------- gate = sigmoid(x W_gate): x^T stationary, gate weights moving ----------------
    a_sb = nl.ndarray((B, nd), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_sb, src=attn_hbm.reshape((B, nd)))
    og = nl.ndarray((B, nd), dtype=nl.bfloat16, buffer=nl.sbuf)
    for c0 in range(0, nd, MCH):
        cn = min(MCH, nd - c0)
        wg = nl.ndarray((P, H1, MCH), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wg[:, :, 0:cn], src=w_gate.ap(pattern=[[nd, P], [P * nd, H1], [1, cn]], offset=c0))
        ps_g = nl.ndarray((B, MCH), dtype=nl.float32, buffer=nl.psum)
        for h1 in range(H1):
            nisa.nc_matmul(ps_g[:, 0:cn], xT[:, h1, :], wg[:, h1, 0:cn])
        g_bf = nl.ndarray((B, MCH), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=g_bf[:, 0:cn], src=ps_g[:, 0:cn])  # gate leaves q_proj in bf16
        sg = nl.ndarray((B, MCH), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sg[:, 0:cn], op=nl.sigmoid, data=g_bf[:, 0:cn])
        nisa.tensor_tensor(dst=og[:, c0:c0 + cn], data1=a_sb[:, c0:c0 + cn], data2=sg[:, 0:cn], op=nl.multiply)

    # ---------------- o_proj: [B, nd] @ [nd, H] -> token-major partial ----------------
    oT = nl.ndarray((P, n_ot, B), dtype=nl.bfloat16, buffer=nl.sbuf)
    for t in range(n_ot):
        tpo = nl.ndarray((P, B), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=tpo, data=og[:, t * P:(t + 1) * P])
        nisa.tensor_copy(dst=oT[:, t, :], src=tpo)
    o_sb = nl.ndarray((B, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    for c0 in range(0, H, MCH):
        cn = min(MCH, H - c0)
        wo = nl.ndarray((P, n_ot, MCH), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wo[:, :, 0:cn], src=w_o.ap(pattern=[[H, P], [P * H, n_ot], [1, cn]], offset=c0))
        ps_o2 = nl.ndarray((B, MCH), dtype=nl.float32, buffer=nl.psum)
        for t in range(n_ot):
            nisa.nc_matmul(ps_o2[:, 0:cn], oT[:, t, :], wo[:, t, 0:cn])
        nisa.tensor_copy(dst=o_sb[:, c0:c0 + cn], src=ps_o2[:, 0:cn])
    nisa.dma_copy(dst=out[r0:r0 + B, :], src=o_sb)


def qwen35_attn_decode_kernel(x, w_qkv, q_norm_w, k_norm_w, w_gate, cos, sin, k_cache, v_cache, pos, w_o, block_table,
                              write_cache=False):
    """See the module docstring. Grid: the LNC programs; program p runs rows [p N / n, (p + 1) N / n).
    write_cache=True: the kernel also writes the new token's K and V to the caches (returned as the last 2 outputs)."""
    k_in, v_in = k_cache, v_cache
    k_cache, v_cache = _cache_views(k_cache, v_cache)
    N, H = x.shape
    d = v_cache.shape[2]
    PG = v_cache.shape[1]
    MP = block_table.shape[1]
    nq = w_gate.shape[1] // d
    DH = d // P
    assert d % P == 0 and PG % P == 0 and PG & (PG - 1) == 0, (d, PG)
    assert SCH % PG == 0, f"page size {PG} must divide {SCH}"
    assert tuple(k_cache.shape) == (v_cache.shape[0], P, DH * PG), (tuple(k_cache.shape), v_cache.shape)
    assert MP * PG <= _SPLIT_MAX, (MP, PG)
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    assert N % NC == 0, (N, NC)
    Np = N // NC
    out = nl.ndarray((N, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    k_out = nl.ndarray((N, d), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    v_out = nl.ndarray((N, d), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    BC = P // nq
    _QI[0] = 0
    for c0 in range(0, Np, BC):
        _attn_rows(x, w_qkv, q_norm_w, k_norm_w, w_gate, cos, sin, k_cache, v_cache, pos, w_o, block_table, out,
                   k_out, v_out, pid * Np + c0, min(BC, Np - c0), write_cache)
    if write_cache:
        return out, k_out, v_out, k_in, v_in
    return out, k_out, v_out


def qwen35_kv_write_pages_kernel(k, v, page_ids, k_cache, v_cache):
    """Prefill KV write: T tokens that fill whole pages (T = n PG, token c PG + t of chunk c at position t of page
    page_ids[0, c]). K goes to the "pd" K^T page order, V to the token-major page, both fp8 (clamped). Pad tokens
    past a prompt's end land in its last page past its length (masked, then overwritten by decode), or in the
    null page.
    Inputs: k, v [T, d] bf16; page_ids [1, n] int32; k_cache, v_cache fp8 ([NPAGE, 1, PG, d] cache tensors, or the
    views of _cache_views).
    Outputs: k_cache, v_cache (written in place). Grid: the LNC programs. Every program writes every page (the
    same bytes: the writes do not conflict; a prefill writes few pages)."""
    k_in, v_in = k_cache, v_cache
    k_cache, v_cache = _cache_views(k_cache, v_cache)
    T, d = k.shape
    PG = v_cache.shape[1]
    DH = d // P
    NT = PG // P
    n = T // PG
    assert T % PG == 0 and PG % P == 0 and d % P == 0, (T, PG, d)
    ids = nl.ndarray((1, n), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids, src=page_ids)
    for c in range(n):
        kt = nl.ndarray((P, NT, d), dtype=nl.bfloat16, buffer=nl.sbuf)  # token i * 128 + p on partition p
        nisa.dma_copy(dst=kt, src=k.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=c * PG * d))
        vt = nl.ndarray((P, NT, d), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=vt, src=v.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=c * PG * d))
        pg = nl.ndarray((P, DH, PG), dtype=k_cache.dtype, buffer=nl.sbuf)
        for i in range(NT):
            for j in range(DH):
                tp = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)  # transpose: dst dtype = input dtype
                nisa.nc_transpose(dst=tp, data=kt[:, i, j * P:(j + 1) * P])
                nisa.tensor_scalar(dst=pg[:, j, i * P:(i + 1) * P], data=tp, op0=nl.minimum, operand0=FP8_MAX,
                                   op1=nl.maximum, operand1=-FP8_MAX)
        v8 = nl.ndarray((P, NT, d), dtype=v_cache.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=v8, data=vt, op0=nl.minimum, operand0=FP8_MAX, op1=nl.maximum, operand1=-FP8_MAX)
        nisa.dma_copy(dst=k_cache.ap(pattern=[[DH * PG, P], [1, DH * PG]], offset=0, scalar_offset=ids[0:1, c:c + 1],
                                     indirect_dim=0), src=pg.reshape((P, DH * PG)), dge_mode=HW)
        nisa.dma_copy(dst=v_cache.ap(pattern=[[d, P], [P * d, NT], [1, d]], offset=0, scalar_offset=ids[0:1, c:c + 1],
                                     indirect_dim=0), src=v8, dge_mode=HW)
    return k_in, v_in
