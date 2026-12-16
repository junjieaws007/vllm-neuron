# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaNet chunked prefill as one NKI kernel (Qwen3.5 prefill; LNC 1, or LNC 2 with the heads split over the 2 programs).

Ported from the Qwen3.6-35B-A3B branch gdn-solve-kernel-local (vllm_neuron/functional/gated_delta_rule_full.py,
gdn_full_prefill_kernel): the per-chunk math of torch_chunk_gated_delta_rule_masked (decay, M = kb@k^T, (I - M)^-1,
u, w, A, Y, P, KU, G) and the cross-chunk recurrence, for every head and chunk in one call. Changes: grid 1, batch
folded into the head axis (the recurrent state is per head), no initial state (Qwen3.5 prefill starts from zero),
no debug outputs, chunk 128 only, and a stable (I - M)^-1 (_stable_inverse: 8 x 8 diagonal blocks by doubling, then
block forward substitution to 32 x 32 blocks and to the full chunk). The source branch's 32 x 32 doubling loses the
result on runs of repeated tokens (identical keys, beta near 1, decay near 0): 20x off at a 32-token run, 3e13x at 128,
against 1e-6 at 8. Equal to HF's row-by-row forward substitution up to fp32 association.

Inputs (head-major fp32, prepared by chunk_gated_delta_rule_nki as the torch path's prologue):
  q_h, k_h, kb_h : [H, Tp, D]  (q, k l2-normed; q scaled by 1/sqrt(D); kb = k * beta; Tp = N * C, zero padded)
  vb_h           : [H, Tp, Dv] (v * beta)
  g_h            : [H, Tp]     log-decay (the chunk cumsum and exp run in the kernel)
  eye, tril_incl, strict_lower : [C, C] fp32 masks; eye_d : [D, D] identity; inv_bd8, inv_bd32, inv_r8T, inv_r32T : the inverse's masks
Outputs: out [H, Tp, Dv] fp32, final state [H, D, Dv] fp32.

nc_matmul: dst[M, N] = stationary[K, M]^T @ moving[K, N], K on the partitions of both operands.
"""
import nki
import nki.isa as nisa
import nki.language as nl
import torch
import torch.nn.functional as F

from vllm_neuron.utils.hardware_config import get_logical_nc_config


def kernel_assert(condition, message=""):
    assert condition, message


_PARTITION_MAX = 128


# The engine of _mm's and _transpose's PSUM -> SBUF copies (an exact fp32 copy on either), set per gdn_prefill_kernel trace
# from its copy_engine argument: Scalar on trn2 (the kernel is Vector-bound there), Vector elsewhere until measured.
_COPY_ENGINE = {"engine": None}
_PSUM_DIRECT = {"on": False}  # gdn_prefill_kernel(psum_direct=): consumers read matmul results from PSUM, set per trace


def _copy_engine():
    return nisa.engine.scalar if _COPY_ENGINE["engine"] == "scalar" else nisa.engine.vector


def _mm(stationary, moving, M, N):
    """stationary[K,M] -> stationary^T @ moving[K,N] -> SBUF [M,N]."""
    ps = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=stationary, moving=moving)
    sb = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sb, src=ps, engine=_copy_engine())  # copy_engine, as _transpose's (exact fp32 copy)
    return sb


def _mm_ps(stationary, moving, M, N):
    """psum_direct: stationary^T @ moving left in PSUM [M,N] for a consumer that reads PSUM directly (a Vector / Scalar op
    right after it), instead of a PSUM -> SBUF copy (the values are the same fp32 bits the copy would hold); else _mm."""
    if not _PSUM_DIRECT["on"]:
        return _mm(stationary, moving, M, N)
    ps = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=stationary, moving=moving)
    return ps


def _transpose(src, P, F):
    """src[P,F] -> SBUF [F,P] via Tensor-engine transpose (P,F <= 128).

    Tensor-engine nc_transpose is a matmul with an identity moving tensor; it
    reads SBUF and writes PSUM. Copy to SBUF for downstream ops.
    """
    ps = nl.ndarray((F, P), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps, data=src, engine=nisa.engine.tensor)
    dst = nl.ndarray((F, P), dtype=nl.float32, buffer=nl.sbuf)
    # on gdn_prefill_kernel's copy_engine (also _mm's). Scalar on trn2: the kernel is Vector-bound there (Vector ~9.1 vs
    # Scalar ~1.9 ms per 12L prefill step, ~4 ms of it these PSUM -> SBUF copies), and an fp32 -> fp32 copy is exact on either
    # engine. trn2 1-core bench (H 4, N 16): 835 -> 727 us with the transposes' copies, -> 652 us with _mm's too (alternating
    # _mm's: 698 us)
    nisa.tensor_copy(dst=dst, src=ps, engine=_copy_engine())
    return dst


def _substitute(X, d, dT, AT, masksT, C):
    """Block forward substitution, one block row per mask: X += d @ ((A * R) @ X) for each R (masksT[k] = R^T, AT =
    A^T, dT = d^T: the stationary operands are transposed). X starts as d, the inverse of the diagonal blocks.
    A generator: yields after each step (see _interleave)."""
    f32 = nl.float32
    for rT in masksT:
        aT = nl.ndarray((C, C), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=aT, data1=AT, data2=rT, op=nl.multiply)
        t = _mm(aT, X, C, C)                                # (A * R) @ X: this block row's sum over earlier blocks
        yield
        u = _mm_ps(dT, t, C, C)                             # d @ t (psum_direct: read from PSUM)
        nisa.tensor_tensor(dst=X, data1=X, data2=u, op=nl.add)
        yield


def _stable_inverse(M, eye_sb, bd8_sb, bd32_sb, r8T_sb, r32T_sb, C, ndb):
    """(I - M)^-1 for strictly lower triangular M [C, C] (fp32, SBUF), stable for near-singular chunks (runs of repeated
    tokens: identical keys, beta near 1, decay near 0, where (I - M)^-1 stays bounded but the powers of M grow like
    binomial coefficients). Three levels, all full-tile ops (no partition-offset slices):
      1. the 8 x 8 diagonal blocks by doubling, prod (I + D8^(2^k)) with D8 = M * bd8: powers of an 8-block are at most
         C(7, 3) = 35, harmless in fp32 (a 32-block doubling reaches ~3e8 and lost the result);
      2. the 32 x 32 diagonal blocks from them, by block forward substitution over the 4 sub-block rows of every
         32-block at once (D32 = M * bd32, masks r8T);
      3. the full inverse from those, by block forward substitution over the 4 block rows of 32 (masks r32T).
    Each substitution step is X += d @ ((A * R) @ X), as HF's row-by-row substitution but a block row at a time.
    bd8_sb / bd32_sb [C, C] are the block-diagonal masks; r8T_sb, r32T_sb lists of [C, C] masks R^T.
    A generator: yields after each step and returns the inverse (Y = yield from _stable_inverse(...))."""
    f32 = nl.float32
    # d | mp side by side, so mp @ d and mp @ mp are one matmul on the same stationary (bit-identical columns)
    dm = nl.ndarray((C, 2 * C), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=dm[:, 0:C], src=eye_sb)
    nisa.tensor_tensor(dst=dm[:, C:2 * C], data1=M, data2=bd8_sb, op=nl.multiply)
    for _ in range(ndb):
        mpT = _transpose(dm[:, C:2 * C], C, C)
        t = _mm_ps(mpT, dm, C, 2 * C)                       # [mp @ d | mp @ mp] (psum_direct: read from PSUM)
        nisa.tensor_tensor(dst=dm[:, 0:C], data1=dm[:, 0:C], data2=t[:, 0:C], op=nl.add)
        nisa.tensor_copy(dst=dm[:, C:2 * C], src=t[:, C:2 * C])
        yield
    d = dm[:, 0:C]
    MT = _transpose(M, C, C)
    # level 2: 32 x 32 diagonal blocks (D32 = M * bd32; bd32 is symmetric, so D32^T = M^T * bd32)
    d32T = nl.ndarray((C, C), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=d32T, data1=MT, data2=bd32_sb, op=nl.multiply)
    X = nl.ndarray((C, C), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=X, src=d)
    yield
    yield from _substitute(X, d, _transpose(d, C, C), d32T, r8T_sb, C)
    # level 3: the full inverse
    Y = nl.ndarray((C, C), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=Y, src=X)
    yield from _substitute(Y, X, _transpose(X, C, C), MT, r32T_sb, C)
    return Y


def _interleave(bodies, width):
    """Run the generators of `bodies` (an iterable) `width` at a time, one step of each in turn, so the instructions of
    independent chunk bodies interleave in program order: one body's matmul fills the Tensor engine while another waits
    on the Vector engine (one body alone keeps each engine about half idle). At most one body starts per round, so the
    active bodies stay at different stages. Bodies of the same code yield the same number of times, so they end in
    start order: the scans of one head's chunks stay in chunk order."""
    active, it, more = [], iter(bodies), True
    while active or more:
        if more and len(active) < width:
            nxt = next(it, None)
            if nxt is None:
                more = False
            else:
                active.append(nxt)
        for g in list(active):
            if next(g, StopIteration) is StopIteration:
                active.remove(g)


@nki.jit
def gdn_prefill_kernel(
    q_h, k_h, kb_h, vb_h, g_h, eye, tril_incl, strict_lower, eye_d, inv_bd8, inv_bd32, inv_r8T, inv_r32T, s0_h=None,
    seg_sel=None, H=1, N=1, C=1, D=1, Dv=1, inv_ndb=3, gbatch=1, interleave=1, state_vk=False, copy_engine="vector",
    psum_direct=False, pack=1,
):
    """Per-chunk GDN math + cross-chunk scan for H heads x N chunks. Compile-time ints: H, N, C (128), D, Dv (<= 128),
    inv_ndb = 3 (doubling steps of the stable inverse's 8 x 8 blocks). inv_bd8, inv_bd32 [C, C], inv_r8T, inv_r32T
    [3, C, C]: the inverse's masks (_stable_inverse). gbatch: the source branch's g-chain batching. interleave: chunk
    bodies in flight at once (_interleave; 1 = one after another). state_vk: the final state stored transposed,
    [H, Dv, D] (VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK's cache layout; one PE transpose per head).
    s0_h: the initial state of each head (a continued prefill chunk, VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE),
    [H, D, Dv] fp32, or [H, Dv, D] with state_vk (the cache layout; one PE transpose per head); None: zero.
    copy_engine: "vector" or "scalar", the engine of the PSUM -> SBUF copies after its matmuls and PE transposes (exact
    either way; gdn_copy_engine() picks Scalar).
    psum_direct: the Vector / Scalar consumers right after 9 of the matmuls read the result from PSUM instead of a PSUM -> SBUF
    copy (bit-identical; gdn_psum_direct() picks it on trn3). 1-core trn3 (H 4 x N 16 / H 64 x N 1), Vector copies ~708 / ~748 us,
    Scalar ~668 / ~697, psum_direct ~684 / ~724, both ~648 / ~683.
    pack (VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK, gdn_prefill_inputs(pack=True)): every chunk holds `pack` independent
    sequences of C / pack tokens each (segment s = rows s C / pack ..), each starting from a zero state, instead of one
    sequence padded to C (b128S: 32-token sequences, 75% of every chunk was padding). The host passes block-diagonal
    tril_incl / strict_lower (one block per segment; gdn_prefill_consts(seg=)) and seg_sel [pack, C] (seg_sel[s, c] = 1 iff
    row c is in segment s). Then decay, M, the inverse and A are block diagonal, so the segments do not mix; g_last is each
    segment's own sum (the same tensor_reduce over its C / pack values). With a zero initial state a chunk's output is Y
    (P @ S = 0) and its final state KU = k_decay^T @ u (G @ S = 0), so w, P, G and the scan are skipped. Outputs: out
    [H, N C, Dv] packed as the inputs; state [H N pack, D, Dv] ([.., Dv, D] with state_vk), segment (h N + i) pack + s.
    Needs s0_h None and gbatch."""
    kernel_assert(copy_engine in ("vector", "scalar"), "copy_engine must be 'vector' or 'scalar'")
    _COPY_ENGINE["engine"] = copy_engine
    _PSUM_DIRECT["on"] = bool(psum_direct)
    Tp = N * C
    # C = 64 (HF's chunk size; VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_C64): the same partition-axis kernel on 64 partitions, the
    # inverse's level 3 over 2 blocks of 32 (C // 32 - 1 substitution steps). (The source branch's free-axis C < 128 inverse did
    # not compile on trn3; this is not that.)
    kernel_assert(C in (64, _PARTITION_MAX), "C (chunk) must be 64 or 128")
    kernel_assert(D <= _PARTITION_MAX and Dv <= _PARTITION_MAX, "head dims must be <= 128")
    # NOTE: D<=C is NO LONGER required — G's [D,D] identity comes from the dedicated eye_d tile
    # (not sliced from eye[C,C]) and g_last is broadcast to [D,1] independently, so any chunk
    # size C (incl. C<D, e.g. C=32/64 with head_dim 128) is supported.

    kernel_assert(pack >= 1 and C % pack == 0, "pack must divide C")
    kernel_assert(pack == 1 or (s0_h is None and gbatch and seg_sel is not None), "pack needs s0_h None, gbatch and seg_sel")
    NS = H * N * pack if pack > 1 else H  # final states: one per segment when packed
    # LNC 2 (grid 2): the heads are split over the programs of the logical core. Each program loads the constants and
    # computes the chains of its own heads. If H does not divide, program 0 computes all heads.
    n_prog, pid = nl.num_programs(0), nl.program_id(0)
    if H % n_prog == 0:
        h_lo, h_hi = pid * (H // n_prog), (pid + 1) * (H // n_prog)
    else:
        h_lo, h_hi = (0, H) if pid == 0 else (0, 0)

    out_hbm = nl.ndarray((H, Tp, Dv), dtype=nl.float32, buffer=nl.shared_hbm)
    state_hbm = nl.ndarray((NS, Dv, D) if state_vk else (NS, D, Dv), dtype=nl.float32, buffer=nl.shared_hbm)

    # ---- constant tiles (once) ----
    eye_sb = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
    tril_sb = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
    slow_sb = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=eye_sb, src=eye[0:C, 0:C])
    nisa.dma_copy(dst=tril_sb, src=tril_incl[0:C, 0:C])
    nisa.dma_copy(dst=slow_sb, src=strict_lower[0:C, 0:C])
    # masks of the stable inverse (Stage 5), loaded once
    bd8_sb = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bd8_sb, src=inv_bd8[0:C, 0:C])
    bd32_sb = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bd32_sb, src=inv_bd32[0:C, 0:C])
    r8T_sb, r32T_sb = [], []
    for s in range(3):
        for src, dst in ((inv_r8T, r8T_sb), (inv_r32T, r32T_sb)):
            if dst is r32T_sb and s >= C // 32 - 1:  # C = 64: one block row of 32 after the first
                continue
            t = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=src[s, 0:C, 0:C])
            dst.append(t)
    # [D,D] identity for G (Stage 10) — decoupled from C so C<D is legal.
    eyeD_sb = nl.ndarray((D, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=eyeD_sb, src=eye_d[0:D, 0:D])
    # triu_incl = tril_incl^T : triu[k,m] = 1 iff k <= m  (cumsum matmul stationary)
    triu_sb = _transpose(tril_sb, C, C)
    # ones row [1,C] for [1,1]->[*,1] partition broadcasts via matmul.
    ones_1C = nl.ndarray((1, C), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_1C, value=1.0)
    # ones row [1,D] for the [D,1] g_last broadcast in Stage 10 (decoupled from C so C<D is legal).
    ones_1D = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_1D, value=1.0)
    if pack > 1:
        TS = C // pack                                      # segment length
        sel_sb = nl.ndarray((pack, C), dtype=nl.float32, buffer=nl.sbuf)  # [pack, C]: row c in segment s
        nisa.dma_copy(dst=sel_sb, src=seg_sel[0:pack, 0:C])
        segmask = _transpose(sel_sb, pack, C)               # [C, pack] (exact 0 / 1)

    # ===== gbatch: hoisted per-head g-chain (Stages 1-2 for ALL chunks at once) =====
    # Stages 1/2 issue three matmuls per (head, chunk) whose moving free-dim is 1: gcum
    # (triu^T @ gcol -> [C,1]), glast_col (ones_1C^T @ gsum -> [C,1]) and glast_col_D
    # (ones_1D^T @ gsum -> [D,1]). A matmul's cost is its moving free-dim, but each instruction
    # also pays a fixed ~150 ns TensorE write-drain, so an N=1 matmul is ~99.7% overhead. Over
    # H*N chunks that is 3*H*N issues spent moving one column each.
    #
    # Every chunk's g-chain is INDEPENDENT, so batch them on the free axis: load the head's whole
    # g row as [C, N] (chunk i in column i — a strided DMA of g_h[h]), then ONE matmul per head
    # computes every chunk's gcum, and one more computes the g_last broadcasts. 3*H*N issues -> 3*H.
    # Numerics are unchanged: nc_matmul evaluates each output column as an independent dot product
    # over the same triu stationary, in the same fp32 order as the per-chunk call.
    if gbatch:
        gcum_all = [None] * H            # per head: [C, N] gcum, chunk i in column i
        gexp_all = [None] * H            # per head: [C, N] exp(gcum)
        glast_all = [None] * H           # per head: [C, N] g_last broadcast down partitions
        glastD_all = [None] * H          # per head: [D, N] g_last broadcast (Stage 10, C-independent)
        for h in range(h_lo, h_hi):
            # g_h[h] is [Tp] = N chunks of C contiguous: one DMA loads it as [N, C] (chunk i on partition i, its C values
            # contiguous), and a PE transpose gives [C, N] with chunk i in column i. (N single-column [C, 1] DMAs per head
            # serialized on the queue: ~250 us of start-up per call on trn2 at H = 4, N = 16; the values are the same.)
            gmatT = nl.ndarray((N, C), dtype=nl.float32, buffer=nl.sbuf)  # [N,C] chunk i on partition i
            nisa.dma_copy(dst=gmatT, src=g_h[h, 0:Tp].reshape((N, C)))
            gmat = _transpose(gmatT, N, C)                       # [C,N] chunk i in column i
            gcum_all[h] = _mm(triu_sb, gmat, C, N)              # triu^T @ gmat -> [C,N] all cumsums (per segment if packed)
            if pack > 1:
                # each segment's g_last: the same sequential tensor_reduce over its TS values, then [N, pack] -> [pack, N]
                # and seg_sel^T @ it broadcasts segment s's sum to its rows (one nonzero term per output: exact). gexp is
                # only read by w and qg, which a zero initial state does not need.
                gsum = nl.ndarray((N, pack), dtype=nl.float32, buffer=nl.sbuf)
                for s in range(pack):
                    nisa.tensor_reduce(dst=gsum[:, s:s + 1], op=nl.add, data=gmatT[:, s * TS:(s + 1) * TS], axis=(1,))
                glast_all[h] = _mm(sel_sb, _transpose(gsum, N, pack), C, N)  # [C,N] row c = its segment's g_last
                continue
            gexp_all[h] = nl.ndarray((C, N), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=gexp_all[h], op=nl.exp, data=gcum_all[h])
            # g_last per chunk. NOTE: must reproduce the per-chunk path's tensor_reduce EXACTLY,
            # not read gcum[C-1]. Both are valid fp32 sums of the same C values but they associate
            # differently (measured ~1e-7 apart), and that difference propagates through
            # k_decay/G into every output element. So transpose to [N,C] (chunk per partition) and
            # reduce along the free axis — the same sequential order over the same C values as the
            # per-chunk tensor_reduce(grow) — then broadcast back.
            gsum_col = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gsum_col, op=nl.add, data=gmatT, axis=(1,))
            gsum_row = _transpose(gsum_col, N, 1)                # [1,N] g_last per chunk
            glast_all[h] = _mm(ones_1C, gsum_row, C, N)         # [C,N] every row = g_last_i
            glastD_all[h] = _mm(ones_1D, gsum_row, D, N)        # [D,N] every row = g_last_i

    # cross-chunk recurrent state S[D, Dv] per head, zero (or s0_h) at the head's first chunk (each head of each
    # sequence is its own chain). Stages 3-10 of a chunk do not depend on S, so chunk bodies interleave (_interleave);
    # only Stage 11 (the scan, after the body's last yield) reads and writes S, in chunk order.
    S_all = [None] * H

    def _body(h, i):
        if i == 0:
            if s0_h is None:
                S_all[h] = nl.zeros((D, Dv), dtype=nl.float32, buffer=nl.sbuf)
            elif state_vk:
                s0 = nl.ndarray((Dv, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=s0, src=s0_h[h, 0:Dv, 0:D])
                S_all[h] = _transpose(s0, Dv, D)
            else:
                S_all[h] = nl.ndarray((D, Dv), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=S_all[h], src=s0_h[h, 0:D, 0:Dv])
        S_sb = S_all[h]
        c0 = i * C

        # ---- load chunk tiles [C,D] natural (partition = seq position) ----
        q = nl.ndarray((C, D), dtype=nl.float32, buffer=nl.sbuf)
        k = nl.ndarray((C, D), dtype=nl.float32, buffer=nl.sbuf)
        vk = nl.ndarray((C, Dv + D), dtype=nl.float32, buffer=nl.sbuf)  # vb | kb * gexp: one moving operand
        kb = nl.ndarray((C, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=q, src=q_h[h, c0:c0 + C, 0:D])
        nisa.dma_copy(dst=k, src=k_h[h, c0:c0 + C, 0:D])
        nisa.dma_copy(dst=vk[:, 0:Dv], src=vb_h[h, c0:c0 + C, 0:Dv])
        nisa.dma_copy(dst=kb, src=kb_h[h, c0:c0 + C, 0:D])
        if not gbatch:
            # gbatch loads the whole head's g once, outside the loop -> no per-chunk g DMA.
            grow = nl.ndarray((1, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=grow, src=g_h[h:h + 1, c0:c0 + C])

        if gbatch:
            # Stages 1-2 already computed for every chunk above; take column i. These are
            # free-axis slices of resident SBUF tiles — no matmul, no transpose, no reduce.
            gcum = gcum_all[h][0:C, i:i + 1]                # [C,1]
            gexp = gexp_all[h][0:C, i:i + 1]                # [C,1]
            glast_col = glast_all[h][0:C, i:i + 1]          # [C,1]
            glast_col_D = glastD_all[h][0:D, i:i + 1]       # [D,1]
        else:
            # ===== Stage 1: gcum[c] = sum_{j<=c} g[j]   ([C,1] column) =====
            gcol = _transpose(grow, 1, C)                       # [C,1]  g as column
            gcum = _mm(triu_sb, gcol, C, 1)                     # triu^T @ gcol -> [C,1]

            # ===== Stage 2: gexp = exp(gcum) [C,1]; g_last = gcum[C-1] =====
            gexp = nl.ndarray((C, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=gexp, op=nl.exp, data=gcum)
            # g_last (= sum of all g) broadcast to a [C,1] column across partitions.
            gsum = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gsum, op=nl.add, data=grow, axis=(1,))
            glast_col = _mm(ones_1C, gsum, C, 1)                # [C,1] every row = g_last
            glast_col_D = _mm(ones_1D, gsum, D, 1)              # [D,1] every row = g_last (for Stage 10, C-independent)

        yield

        # ===== Stage 3: decay[c,j] = exp(gcum[c]-gcum[j]) * (j<=c) [C,C] =====
        gcum_row = _transpose(gcum, C, 1)                   # [1,C]  gcum as row (index j)
        gcum_row_bc = _mm_ps(ones_1C, gcum_row, C, C)       # [C,C] every row = gcum_row (psum_direct: from PSUM)
        diff = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=diff, data=gcum_row_bc, op0=nl.subtract,
                           operand0=gcum, reverse0=True)     # gcum[c] - gcum[j]
        # Zero the strict-upper (j>c) BEFORE exp (matches torch .tril().exp()):
        # those diffs are large positive for steep decay and would exp->inf, then
        # 0*inf -> NaN. Masking to 0 first gives exp(0)=1, killed by the final tril.
        nisa.tensor_tensor(dst=diff, data1=diff, data2=tril_sb, op=nl.multiply)
        decay = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=decay, op=nl.exp, data=diff)
        nisa.tensor_tensor(dst=decay, data1=decay, data2=tril_sb, op=nl.multiply)

        yield

        # ===== Stage 4: M = -(kb@k^T) * decay * strict_lower  [C,C] =====
        kbT = _transpose(kb, C, D)                          # [D,C]
        kT = _transpose(k, C, D)                            # [D,C]
        if _PSUM_DIRECT["on"]:
            M_ps = _mm_ps(kbT, kT, C, C)                    # kb @ k^T  [C,C], read from PSUM
            M = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=M, data1=M_ps, data2=decay, op=nl.multiply)
        else:
            M = _mm(kbT, kT, C, C)                          # kb @ k^T  [C,C]
            nisa.tensor_tensor(dst=M, data1=M, data2=decay, op=nl.multiply)
        nisa.tensor_tensor(dst=M, data1=M, data2=slow_sb, op=nl.multiply)
        nisa.tensor_scalar(dst=M, data=M, op0=nl.multiply, operand0=-1.0)

        yield

        # ===== Stage 5: attn = (I - M)^-1 =====
        attn = yield from _stable_inverse(M, eye_sb, bd8_sb, bd32_sb, r8T_sb, r32T_sb, C, inv_ndb)

        yield

        # ===== Stage 6: u = attn @ vb [C,Dv]; w = attn @ (kb*gexp) [C,D] =====
        attnT = _transpose(attn, C, C)                      # [C,C]  (attn^T)
        nisa.tensor_scalar(dst=vk[:, Dv:Dv + D], data=kb, op0=nl.multiply, operand0=gexp)
        uw = _mm(attnT, vk, C, Dv + D)                      # [attn @ vb | attn @ (kb*gexp)] (u | w), one matmul
        u, w = uw[:, 0:Dv], uw[:, Dv:Dv + D]

        yield

        # ===== Stage 7: A = (q@k^T) * decay  [C,C]  (keeps j<=c via decay) =====
        qT = _transpose(q, C, D)                            # [D,C]
        if _PSUM_DIRECT["on"]:
            A_ps = _mm_ps(qT, kT, C, C)                     # q @ k^T, read from PSUM
            A = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=A, data1=A_ps, data2=decay, op=nl.multiply)
        else:
            A = _mm(qT, kT, C, C)                           # q @ k^T
            nisa.tensor_tensor(dst=A, data1=A, data2=decay, op=nl.multiply)

        yield

        # ===== Stage 8: qg = q*gexp [C,D]; k_decay = k*exp(g_last-gcum) [C,D] =====
        qg = nl.ndarray((C, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=qg, data=q, op0=nl.multiply, operand0=gexp)
        kdec_scale = nl.ndarray((C, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=kdec_scale, data1=glast_col, data2=gcum, op=nl.subtract)
        nisa.activation(dst=kdec_scale, op=nl.exp, data=kdec_scale)
        k_decay = nl.ndarray((C, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=k_decay, data=k, op0=nl.multiply, operand0=kdec_scale)

        yield

        # ===== Stage 9: Y = A @ u [C,Dv]; P = qg - A @ w [C,D] =====
        AT = _transpose(A, C, C)                            # [C,C]  (A^T)
        if _PSUM_DIRECT["on"]:
            Yaw = _mm_ps(AT, uw, C, Dv + D)                 # [A @ u | A @ w], one matmul, read from PSUM
            Y = nl.ndarray((C, Dv), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=Y, src=Yaw[:, 0:Dv])       # Y is read after a yield (Stage 11): keep it in SBUF
            Aw = Yaw[:, Dv:Dv + D]
        else:
            Yaw = _mm(AT, uw, C, Dv + D)                    # [A @ u | A @ w], one matmul
            Y, Aw = Yaw[:, 0:Dv], Yaw[:, Dv:Dv + D]
        P = nl.ndarray((C, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=P, data1=qg, data2=Aw, op=nl.subtract)

        yield

        # ===== Stage 10: KU = k_decay^T @ u [D,Dv]; G^T = e^{g_last}*I_D - (k_decay^T@w)^T =====
        # OPT#3 (2026-07-19): compute G^T DIRECTLY instead of G-then-transpose. The scan uses
        # ONLY G^T (GS = G@S = _mm(GT, S)); G itself is never needed in production. Since
        # e^{g_last}*I_D is DIAGONAL (hence symmetric), G^T = e^{g_last}*I_D - (k_decay^T@w)^T
        #  = e^{g_last}*I_D - w^T@k_decay. And w^T@k_decay is the SAME matmul as the old
        # Gkw=k_decay^T@w with the two operands SWAPPED (nc_matmul already transposes its
        # stationary), so GkwT costs an identical matmul — but the separate _transpose(G,D,D)
        # in Stage 11 (one [D,D] tensor-engine transpose + its PSUM/SBUF tiles, PER CHUNK) is
        # ELIMINATED. Bit-exact: identical accumulation order (sum over the same partition K),
        # identical subtraction order; the operand-swap yields the exact transpose.
        KU = _mm(k_decay, u, D, Dv)                         # k_decay^T @ u  [D,Dv]
        GkwT = _mm_ps(w, k_decay, D, D)                     # w^T @ k_decay = (k_decay^T@w)^T  [D,D] (psum_direct: PSUM)
        glast_exp_D = nl.ndarray((D, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=glast_exp_D, op=nl.exp, data=glast_col_D)  # [D,1], C-independent
        GT = nl.ndarray((D, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=GT, data=eyeD_sb, op0=nl.multiply,
                           operand0=glast_exp_D)             # e^{g_last} * I_D  (diagonal = symmetric)
        nisa.tensor_tensor(dst=GT, data1=GT, data2=GkwT, op=nl.subtract)  # GT = e^{g_last}I_D - (k_decay^T@w)^T

        yield

        # ===== Stage 11: scan  out_i = Y + P@S ;  S = KU + G@S =====
        PT = _transpose(P, C, D)                            # [D,C]  (P^T)
        PS = _mm_ps(PT, S_sb, C, Dv)                        # P @ S  [C,Dv] (psum_direct: read from PSUM)
        out_cd = nl.ndarray((C, Dv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=out_cd, data1=Y, data2=PS, op=nl.add)
        GS = _mm_ps(GT, S_sb, D, Dv)                        # G @ S  [D,Dv] (psum_direct: read from PSUM)
        S_new = nl.ndarray((D, Dv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=S_new, data1=KU, data2=GS, op=nl.add)
        nisa.tensor_copy(dst=S_sb, src=S_new)               # carry forward

        # ===== Stage 12: write out_i (static offset) =====
        nisa.dma_copy(dst=out_hbm[h, c0:c0 + C, 0:Dv], src=out_cd)
        if i == N - 1:
            if state_vk:
                nisa.dma_copy(dst=state_hbm[h, 0:Dv, 0:D], src=_transpose(S_sb, D, Dv))
            else:
                nisa.dma_copy(dst=state_hbm[h, 0:D, 0:Dv], src=S_sb)

    def _body_packed(h, i):
        """pack > 1: chunk i of head h, `pack` independent segments from zero states. Stages 3-5 and 7 as _body (block
        diagonal masks); u = attn @ vb; out = Y = A @ u; per-segment states KU_s = k_decay_s^T @ u (rows of other
        segments masked to zero) in one matmul."""
        c0 = i * C
        q = nl.ndarray((C, D), dtype=nl.float32, buffer=nl.sbuf)
        k = nl.ndarray((C, D), dtype=nl.float32, buffer=nl.sbuf)
        vb = nl.ndarray((C, Dv), dtype=nl.float32, buffer=nl.sbuf)
        kb = nl.ndarray((C, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=q, src=q_h[h, c0:c0 + C, 0:D])
        nisa.dma_copy(dst=k, src=k_h[h, c0:c0 + C, 0:D])
        nisa.dma_copy(dst=vb, src=vb_h[h, c0:c0 + C, 0:Dv])
        nisa.dma_copy(dst=kb, src=kb_h[h, c0:c0 + C, 0:D])
        gcum = gcum_all[h][0:C, i:i + 1]                    # [C,1] per-segment cumsum
        glast_col = glast_all[h][0:C, i:i + 1]              # [C,1] its segment's g_last

        yield

        # Stage 3: decay (block-diagonal tril: cross-segment entries exp(0) * 0 = 0)
        gcum_row = _transpose(gcum, C, 1)
        gcum_row_bc = _mm_ps(ones_1C, gcum_row, C, C)
        diff = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=diff, data=gcum_row_bc, op0=nl.subtract, operand0=gcum, reverse0=True)
        nisa.tensor_tensor(dst=diff, data1=diff, data2=tril_sb, op=nl.multiply)
        decay = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=decay, op=nl.exp, data=diff)
        nisa.tensor_tensor(dst=decay, data1=decay, data2=tril_sb, op=nl.multiply)

        yield

        # Stage 4: M = -(kb@k^T) * decay * strict_lower (block diagonal)
        kbT = _transpose(kb, C, D)
        kT = _transpose(k, C, D)
        if _PSUM_DIRECT["on"]:
            M_ps = _mm_ps(kbT, kT, C, C)
            M = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=M, data1=M_ps, data2=decay, op=nl.multiply)
        else:
            M = _mm(kbT, kT, C, C)
            nisa.tensor_tensor(dst=M, data1=M, data2=decay, op=nl.multiply)
        nisa.tensor_tensor(dst=M, data1=M, data2=slow_sb, op=nl.multiply)
        nisa.tensor_scalar(dst=M, data=M, op0=nl.multiply, operand0=-1.0)

        yield

        # Stage 5: attn = (I - M)^-1 (block diagonal: the cross-block substitution terms are exact zeros)
        attn = yield from _stable_inverse(M, eye_sb, bd8_sb, bd32_sb, r8T_sb, r32T_sb, C, inv_ndb)

        yield

        # Stage 6: u = attn @ vb (w = attn @ (kb gexp) only feeds P and G: not needed from a zero state)
        attnT = _transpose(attn, C, C)
        u = _mm(attnT, vb, C, Dv)

        yield

        # Stage 7: A = (q@k^T) * decay
        qT = _transpose(q, C, D)
        if _PSUM_DIRECT["on"]:
            A_ps = _mm_ps(qT, kT, C, C)
            A = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=A, data1=A_ps, data2=decay, op=nl.multiply)
        else:
            A = _mm(qT, kT, C, C)
            nisa.tensor_tensor(dst=A, data1=A, data2=decay, op=nl.multiply)

        yield

        # Stage 8: k_decay = k * exp(g_last - gcum), per segment (other segments' rows zero) for the state matmul
        kdec_scale = nl.ndarray((C, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=kdec_scale, data1=glast_col, data2=gcum, op=nl.subtract)
        nisa.activation(dst=kdec_scale, op=nl.exp, data=kdec_scale)
        if state_vk:  # the state's moving operand: k_decay masked per segment, [C, pack D]
            kdec_sel = nl.ndarray((C, pack), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=kdec_sel, data=segmask, op0=nl.multiply, operand0=kdec_scale)
            kd_blk = nl.ndarray((C, pack * D), dtype=nl.float32, buffer=nl.sbuf)
            for s in range(pack):
                nisa.tensor_scalar(dst=kd_blk[:, s * D:(s + 1) * D], data=k, op0=nl.multiply, operand0=kdec_sel[:, s:s + 1])
        else:  # the state's moving operand: u masked per segment, [C, pack Dv]
            k_decay = nl.ndarray((C, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=k_decay, data=k, op0=nl.multiply, operand0=kdec_scale)
            u_blk = nl.ndarray((C, pack * Dv), dtype=nl.float32, buffer=nl.sbuf)
            for s in range(pack):
                nisa.tensor_scalar(dst=u_blk[:, s * Dv:(s + 1) * Dv], data=u, op0=nl.multiply, operand0=segmask[:, s:s + 1])

        yield

        # Stage 9: out = Y = A @ u (P @ S = 0)
        AT = _transpose(A, C, C)
        Y = _mm(AT, u, C, Dv)
        nisa.dma_copy(dst=out_hbm[h, c0:c0 + C, 0:Dv], src=Y)

        yield

        # Stage 10: segment states KU_s (G @ S = 0), at most 512 fp32 moving columns (one PSUM bank) per matmul
        base = (h * N + i) * pack
        W = Dv if not state_vk else D
        per = max(1, 512 // W)
        for s0 in range(0, pack, per):
            n = min(per, pack - s0)
            if state_vk:  # u^T @ (k_decay * mask_s) = KU_s^T [Dv, D], the cache layout
                blk = _mm(u, kd_blk[:, s0 * D:(s0 + n) * D], Dv, n * D)
            else:  # k_decay^T @ (u * mask_s) = KU_s [D, Dv]
                blk = _mm(k_decay, u_blk[:, s0 * Dv:(s0 + n) * Dv], D, n * Dv)
            for s in range(n):
                if state_vk:
                    nisa.dma_copy(dst=state_hbm[base + s0 + s, 0:Dv, 0:D], src=blk[:, s * D:(s + 1) * D])
                else:
                    nisa.dma_copy(dst=state_hbm[base + s0 + s, 0:D, 0:Dv], src=blk[:, s * Dv:(s + 1) * Dv])

    body = _body_packed if pack > 1 else _body
    _interleave((body(h, i) for h in range(h_lo, h_hi) for i in range(N)), interleave)

    return out_hbm, state_hbm




def gdn_copy_engine():
    """gdn_prefill_kernel's copy_engine for this host: VLLM_NEURON_BACKEND_QWEN35_GDN_COPY_ENGINE ("scalar" / "vector") if set,
    else Scalar: it pays on both chips (1-core H 4 x N 16: trn2 835 -> 652 us, Vector-bound there; trn3 ~708 -> ~668 us)."""
    import os

    return os.getenv("VLLM_NEURON_BACKEND_QWEN35_GDN_COPY_ENGINE") or "scalar"


_NRT_TARGET = []  # the Neuron runtime's platform target, once a call outside a trace has asked it (gdn_platform_target)


def gdn_platform_target():
    """The platform target for the GDN kernel selectors: NEURON_PLATFORM_TARGET_OVERRIDE if set, else the Neuron runtime's
    answer (libtorch_neuronx_lite get_platform_target), asked once and cached. The selectors run inside the traced prefill,
    and Dynamo can't trace the runtime query (torch.classes.neuron.Runtime(): "Unsupported ... ScriptClass"), so inside a
    trace this returns the cached answer, or "" (the kernel defaults) if nothing outside a trace has cached one yet.
    "" also when there's no runtime (CPU tests)."""
    import os

    t = os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE")
    if t:
        return t
    if _NRT_TARGET:
        return _NRT_TARGET[0]
    import torch

    if torch.compiler.is_compiling():
        return ""
    try:
        from libtorch_neuronx_lite.compile.platform import get_platform_target

        t = str(get_platform_target())
    except Exception:  # no Neuron runtime (CPU tests)
        return ""
    _NRT_TARGET.append(t)
    return t


def gdn_psum_direct():
    """gdn_prefill_kernel's psum_direct for this host: VLLM_NEURON_BACKEND_QWEN35_GDN_PSUM_DIRECT ("1" / "0") if set, else on
    trn3 (1-core, with Scalar copies: H 4 x N 16 ~668 -> ~648 us, H 64 x N 1 ~697 -> ~683) and off elsewhere (trn2: pending
    its 1-core bench of the merged file). The platform comes from gdn_platform_target(): inside a trace without
    NEURON_PLATFORM_TARGET_OVERRIDE or a cached runtime answer it is off (the kernel default, correct on every chip)."""
    import os

    e = os.getenv("VLLM_NEURON_BACKEND_QWEN35_GDN_PSUM_DIRECT")
    if e:
        return e.strip().lower() in ("1", "true", "yes", "on")
    return gdn_platform_target().startswith("trn3")


def gdn_pack_seg(T, chunk_size=128):
    """The segment length a packed call uses for T-token sequences (gdn_prefill_kernel pack = chunk_size // it): the
    smallest power of two >= max(T, 16) below chunk_size, or None (no packing: a sequence fills half a chunk or more)."""
    seg = 16
    while seg < T:
        seg *= 2
    return seg if seg < chunk_size else None


def gdn_prefill_inputs(query, key, value, g, beta, chunk_size=128, pack=False):
    """The torch path's prologue (torch_chunk_gated_delta_rule_masked with use_qk_l2norm_in_kernel=True: l2norm in the
    input dtype, fp32, zero padding to a multiple of chunk_size, q / sqrt(D), k * beta, v * beta), then batch folded
    into heads. query, key [B, T, H, D], value [B, T, H, Dv], g, beta [B, T, H]. Returns the kernel's tensor inputs
    and compile-time ints.
    pack (VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK; zero initial states only): if gdn_pack_seg(T) gives a segment
    length S, pad T to S instead of chunk_size and pack chunk_size // S (batch, head) chains per chunk: the [B H, S, D]
    rows reshaped to [B H / pack, chunk_size, D] (a view; B H zero-padded to a multiple of pack), with block-diagonal
    masks and consts["seg_sel"] (a tensor kwarg). gdn_prefill_unpack undoes it."""
    from .delta_rule_chunked import _l2norm

    query = _l2norm(query, dim=-1)
    key = _l2norm(key, dim=-1)
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]
    B, H, T, D = key.shape
    Dv = value.shape[-1]
    C = chunk_size
    seg = gdn_pack_seg(T, C) if pack else None
    pad = ((seg or C) - T % (seg or C)) % (seg or C)
    query = F.pad(query, (0, 0, 0, pad))
    key = F.pad(key, (0, 0, 0, pad))
    value = F.pad(value, (0, 0, 0, pad))
    beta = F.pad(beta, (0, pad))
    g = F.pad(g, (0, pad))
    Tp = T + pad
    query = query * (1 / (D ** 0.5))
    kb = key * beta.unsqueeze(-1)
    vb = value * beta.unsqueeze(-1)
    tensors = (query.reshape(B * H, Tp, D), key.reshape(B * H, Tp, D), kb.reshape(B * H, Tp, D),
               vb.reshape(B * H, Tp, Dv), g.reshape(B * H, Tp))
    # interleave 8: trn3 LNC1 kernel time 1834 -> 697 us at 4 x 2048 (a b128 step), 508 -> 208 us at 1 x 2176 (b1);
    # 6 is 718 / 201 us, 4 is 771 / 236 us
    if seg is None:
        consts = dict(H=B * H, N=Tp // C, C=C, D=D, Dv=Dv, inv_ndb=3, gbatch=1, interleave=8)
        return tensors + gdn_prefill_consts(C, D, query.device), consts
    P = C // seg
    G = -(-(B * H) // P) * P  # chains, padded to whole chunks with zero chains (zero outputs and states, dropped)
    tensors = tuple((F.pad(t, (0, 0) * (t.dim() - 1) + (0, G - B * H)) if G > B * H else t).reshape(G // P, C, *t.shape[2:])
                    for t in tensors)
    consts = dict(H=G // P, N=1, C=C, D=D, Dv=Dv, inv_ndb=3, gbatch=1, interleave=8, pack=P,
                  seg_sel=gdn_prefill_seg_sel(C, seg, query.device))
    return tensors + gdn_prefill_consts(C, D, query.device, seg=seg), consts


def gdn_prefill_unpack(out, state, B, H, T, consts, state_vk=False):
    """gdn_prefill_kernel's outputs -> (out [B, T, H, Dv] fp32, final state [B, H, D, Dv] fp32, or [B, H, Dv, D] with
    state_vk), packed (consts["pack"] > 1: segments of C / pack rows, chains (b, h) in order) or not."""
    C, D, Dv, P = consts["C"], consts["D"], consts["Dv"], consts.get("pack", 1)
    # slices only where there is padding (no no-op slices in the graph: they may change the layout the compiler gives the
    # kernel's outputs and their consumers, e.g. the DeltaNet state handoff)
    if P > 1:
        out = out.reshape(-1, C // P, Dv)
        if out.shape[0] != B * H:
            out, state = out[:B * H], state[:B * H]
        out = out.reshape(B, H, C // P, Dv)
    else:
        out = out.reshape(B, H, consts["N"] * C, Dv)
    if out.shape[2] != T:
        out = out[:, :, :T]
    return out.transpose(1, 2), state.reshape((B, H, Dv, D) if state_vk else (B, H, D, Dv))


def gdn_prefill_seg_sel(C, seg, dev):
    """A packed call's seg_sel [C // seg, C]: seg_sel[s, c] = 1 iff row c is in segment s (rows s seg .. (s + 1) seg - 1)."""
    return (torch.arange(C, device=dev)[None, :] // seg == torch.arange(C // seg, device=dev)[:, None]).to(torch.float32)


def gdn_prefill_consts(C, D, dev, seg=None):
    """The kernel's constant inputs: eye, tril_incl, strict_lower [C, C], eye_d [D, D] and the stable inverse's masks.
    seg (a packed call): tril_incl and strict_lower block diagonal, one block per seg-row segment."""
    eye = torch.eye(C, dtype=torch.float32, device=dev)
    tril_incl = torch.tril(torch.ones(C, C, dtype=torch.float32, device=dev))
    strict_lower = torch.tril(torch.ones(C, C, dtype=torch.float32, device=dev), diagonal=-1)
    if seg is not None:
        r = torch.arange(C, device=dev) // seg
        same = (r[:, None] == r[None, :]).to(torch.float32)
        tril_incl, strict_lower = tril_incl * same, strict_lower * same
    eye_d = torch.eye(D, dtype=torch.float32, device=dev)
    # masks of the stable inverse: 8 x 8 and 32 x 32 block diagonals, and per substitution step R^T (rows of one block
    # row, columns of the earlier blocks): within each 32-block for its 4 sub-blocks of 8, then over the 4 blocks of 32
    i = torch.arange(C, device=dev)
    b8, b32, s8 = i // 8, i // 32, (i % 32) // 8
    inv_bd8 = (b8[:, None] == b8[None, :]).to(torch.float32)
    inv_bd32 = (b32[:, None] == b32[None, :]).to(torch.float32)
    t = torch.arange(1, 4, device=dev)[:, None, None]
    # R[i, j] = (row block == t) & (column block < t); the kernel takes R^T: [t, j, i]
    inv_r8T = ((s8[None, None, :] == t) & (s8[None, :, None] < t)).to(torch.float32)
    inv_r32T = ((b32[None, None, :] == t) & (b32[None, :, None] < t)).to(torch.float32)
    return eye, tril_incl, strict_lower, eye_d, inv_bd8, inv_bd32, inv_r8T, inv_r32T


L2_EPS = 1e-6  # _l2norm eps


@nki.jit
def gdn_prefill_prologue_kernel(p, conv_w, mask, gate_params, conv0=None, Dk=128, Dv=64, HV=1, C=128):
    """The DeltaNet prefill between in_proj and this kernel (VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE), for one
    key head and HV value heads (or a split of one) per rank, any T (VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE_ANY_T for T
    not a multiple of 128: the outputs are zero-padded to Tp = ceil(T / 128) * 128 rows, the zeros gdn_prefill_inputs pads with,
    so the GDN kernel runs on them as on the torch path's padded inputs), C the GDN chunk (128, or 64 under
    VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_C64: 64-token tiles on 64 partitions, padded to whole 64 chunks), the conv state conv0 [B, K - 1, 2Dk +
    HV Dv] bf16 (token-major: the K - 1 positions before the sequence; a continued prefill chunk) or zero. Same op order as
    Qwen3_5MoeGatedDeltaNet._forward_prefill + gdn_prefill_inputs:
      conv:  bf16(sum_j fp32(x[t - 3 + j]) * w[:, j]) (conv0's rows, or zero, before the sequence), then silu (bf16),
             times the mask
      q, k:  bf16(l2norm_fp32(.)); q *= Dk^-0.5 (fp32); kb = fp32(k) * beta; vb = fp32(v) * beta
      gates: g = A * softplus(a + dt_bias) * mask (fp32); beta = fp32(bf16(sigmoid(b))) * mask
    Inputs: p [B, T, 2Dk + HV Dv + HV Dv + 2 HV] bf16 (in_proj output: q | k | v_0 .. v_HV-1 | z | b_0 .. | a_0 ..),
    conv_w [2Dk + HV Dv, K] bf16, mask [B, T] fp32 (1 real, 0 padding), gate_params [HV, 2] fp32 (A = -exp(A_log),
    dt_bias per value head).
    Outputs (gdn_prefill_kernel's inputs, (batch, value head) as the head axis, index b HV + h): q, k, kb [B HV, Tp, Dk],
    vb [B HV, Tp, Dv], g [B HV, Tp], fp32. q and k are the same for the HV heads of a sequence (one key head).
    Tokens on partitions, one 128-token chunk at a time; the 4 conv taps are 4 row-shifted loads of the chunk. Rows at or past
    T load as zeros with mask 0, so they come out as exact zeros (silu(0) = 0, l2norm(0) = 0, gates times 0), and the causal
    conv of a real row never reads them."""
    B, T, NC = p.shape
    CD, KS = conv_w.shape
    kernel_assert(C in (64, _PARTITION_MAX), "C (chunk) must be 64 or 128")
    N = -(-T // C)
    Tp = N * C  # outputs zero-padded to whole chunks
    kernel_assert(CD == 2 * Dk + HV * Dv and NC == CD + HV * Dv + 2 * HV, "p columns must be q | k | v | z | b | a")
    f32, bf16 = nl.float32, nl.bfloat16
    DGE = nisa.dge_mode.none
    q_h = nl.ndarray((B * HV, Tp, Dk), dtype=f32, buffer=nl.shared_hbm)
    k_h = nl.ndarray((B * HV, Tp, Dk), dtype=f32, buffer=nl.shared_hbm)
    kb_h = nl.ndarray((B * HV, Tp, Dk), dtype=f32, buffer=nl.shared_hbm)
    vb_h = nl.ndarray((B * HV, Tp, Dv), dtype=f32, buffer=nl.shared_hbm)
    g_h = nl.ndarray((B * HV, Tp), dtype=f32, buffer=nl.shared_hbm)

    def rows(i, s=0):  # the real rows of chunk i's tile shifted by s: (tile row range, source row range), clipped to [0, T)
        lo, hi = max(i * C + s, 0), min(i * C + s + C, T)
        return (lo - (i * C + s), hi - (i * C + s)), (lo, hi)
    B_COL = CD + HV * Dv  # b_0 .. b_HV-1, then a_0 .. a_HV-1
    # LNC 2 (grid 2): program p writes the chunks i with i % 2 == p (the gates of all chunks are computed by both, cheap)
    n_prog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0

    # conv weights broadcast to every partition, one contiguous fp32 [C, CD] tile per tap
    w_sb = nl.ndarray((C, CD * KS), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=conv_w.reshape((1, CD * KS)).ap(pattern=[[0, C], [1, CD * KS]], offset=0), dge_mode=DGE)
    w_tap = []
    for j in range(KS):
        wj = nl.ndarray((C, CD), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=wj, src=w_sb.ap(pattern=[[CD * KS, C], [KS, CD]], offset=j))
        w_tap.append(wj)
    gp_sb = []
    for h in range(HV):
        gph = nl.ndarray((C, 2), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gph, src=gate_params.ap(pattern=[[0, C], [1, 2]], offset=2 * h), dge_mode=DGE)
        gp_sb.append(gph)

    for b in range(B):
        m_sb = nl.ndarray((C, N), dtype=f32, buffer=nl.sbuf)
        if Tp > T:  # rows past T: mask 0
            nisa.memset(dst=m_sb, value=0.0)
        for i in range(N):
            (r0, r1), (s0, s1) = rows(i)
            nisa.dma_copy(dst=m_sb[r0:r1, i:i + 1], src=mask[b, s0:s1].reshape((s1 - s0, 1)), dge_mode=DGE)
        betas = []
        for h in range(HV):
            # gates of every chunk at once: [C, N] tiles, chunk i in column i
            ab_sb = nl.ndarray((C, 2 * N), dtype=bf16, buffer=nl.sbuf)   # chunk i: columns 2i (b), 2i + 1 (a)
            if Tp > T:  # rows past T: finite (zero) gates, then times mask 0
                nisa.memset(dst=ab_sb, value=0.0)
            for i in range(N):
                (r0, r1), (s0, s1) = rows(i)
                if HV == 1:  # b, a adjacent
                    nisa.dma_copy(dst=ab_sb[r0:r1, 2 * i:2 * i + 2], src=p[b, s0:s1, NC - 2:NC], dge_mode=DGE)
                else:
                    nisa.dma_copy(dst=ab_sb[r0:r1, 2 * i:2 * i + 1], src=p[b, s0:s1, B_COL + h:B_COL + h + 1],
                                  dge_mode=DGE)
                    nisa.dma_copy(dst=ab_sb[r0:r1, 2 * i + 1:2 * i + 2],
                                  src=p[b, s0:s1, B_COL + HV + h:B_COL + HV + h + 1], dge_mode=DGE)
            af = nl.ndarray((C, N), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=af, data=ab_sb.ap(pattern=[[2 * N, C], [2, N]], offset=1), op0=nl.add,
                               operand0=gp_sb[h][:, 1:2])                               # a + dt_bias
            sp = nl.ndarray((C, N), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=sp, op=nl.softplus, data=af)
            g = nl.ndarray((C, N), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=g, data=sp, op0=nl.multiply, operand0=gp_sb[h][:, 0:1])  # A * softplus
            nisa.tensor_tensor(dst=g, data1=g, data2=m_sb, op=nl.multiply)
            beta_b = nl.ndarray((C, N), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=beta_b, op=nl.sigmoid, data=ab_sb.ap(pattern=[[2 * N, C], [2, N]], offset=0))
            beta = nl.ndarray((C, N), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=beta, data1=beta_b, data2=m_sb, op=nl.multiply)
            betas.append(beta)
            for i in range(pid, N, n_prog):
                nisa.dma_copy(dst=g_h[b * HV + h, i * C:(i + 1) * C].reshape((C, 1)), src=g[:, i:i + 1], dge_mode=DGE)

        for i in range(pid, N, n_prog):
            t0 = i * C
            # tap j: rows t0 - (KS - 1) + j .. + C - 1 (before the sequence: the conv state conv0, or zero)
            acc = nl.ndarray((C, CD), dtype=f32, buffer=nl.sbuf)
            conv_b = nl.ndarray((C, CD), dtype=bf16, buffer=nl.sbuf)
            for j in range(KS):
                xj = nl.ndarray((C, CD), dtype=bf16, buffer=nl.sbuf)
                s = t0 - (KS - 1) + j
                (r0, r1), (s0, s1) = rows(i, j - (KS - 1))
                if (r0 > 0 and conv0 is None) or r1 < C:  # zero rows before the sequence (zero conv state) and past T
                    nisa.memset(dst=xj, value=0.0)
                if r0 > 0 and conv0 is not None:  # before the sequence: the conv state's last -s rows
                    nisa.dma_copy(dst=xj[0:-s, :], src=conv0[b, KS - 1 + s:KS - 1, 0:CD], dge_mode=DGE)
                nisa.dma_copy(dst=xj[r0:r1, :], src=p[b, s0:s1, 0:CD], dge_mode=DGE)
                if j == 0:
                    nisa.tensor_tensor(dst=acc, data1=xj, data2=w_tap[j], op=nl.multiply)
                else:
                    pj = nl.ndarray((C, CD), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=pj, data1=xj, data2=w_tap[j], op=nl.multiply)
                    nisa.tensor_tensor(dst=conv_b if j == KS - 1 else acc, data1=acc, data2=pj, op=nl.add)
            conv = nl.ndarray((C, CD), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=conv, op=nl.silu, data=conv_b, scale=m_sb[:, i:i + 1])  # silu(x * m) = silu(x) * m

            def l2norm_bf16(src):
                sq = nl.ndarray((C, Dk), dtype=f32, buffer=nl.sbuf)
                ss = nl.ndarray((C, 1), dtype=f32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=sq, op=nl.square, data=src, reduce_op=nl.add, reduce_res=ss)
                r = nl.ndarray((C, 1), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=r, op=nl.rsqrt, data=ss, bias=L2_EPS)
                out = nl.ndarray((C, Dk), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=out, data=src, op0=nl.multiply, operand0=r)
                return out

            qn = l2norm_bf16(conv[:, 0:Dk])
            kn = l2norm_bf16(conv[:, Dk:2 * Dk])
            qs = nl.ndarray((C, Dk), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=qs, data=qn, op0=nl.multiply, operand0=float(Dk) ** -0.5)
            kf = nl.ndarray((C, Dk), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kf, src=kn)
            for h in range(HV):
                bh = b * HV + h
                kb = nl.ndarray((C, Dk), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=kb, data=kn, op0=nl.multiply, operand0=betas[h][:, i:i + 1])
                vb = nl.ndarray((C, Dv), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=vb, data=conv[:, 2 * Dk + h * Dv:2 * Dk + (h + 1) * Dv], op0=nl.multiply,
                                   operand0=betas[h][:, i:i + 1])
                nisa.dma_copy(dst=q_h[bh, t0:t0 + C, :], src=qs, dge_mode=DGE)
                nisa.dma_copy(dst=k_h[bh, t0:t0 + C, :], src=kf, dge_mode=DGE)
                nisa.dma_copy(dst=kb_h[bh, t0:t0 + C, :], src=kb, dge_mode=DGE)
                nisa.dma_copy(dst=vb_h[bh, t0:t0 + C, :], src=vb, dge_mode=DGE)

    return q_h, k_h, kb_h, vb_h, g_h


def chunk_gated_delta_rule_nki_from_proj(p, conv_w, mask, gate_params, Dk, Dv, chunk_size=128, state_vk=False, HV=1,
                                         conv_state=None, initial_state=None, pack=False):
    """VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE: from the in_proj output p [B, T, NC] (gdn_prefill_prologue_kernel,
    HV value heads per key head) through gdn_prefill_kernel. Returns (out [B, T, HV, Dv] bf16, final state [B, HV, Dk, Dv]
    fp32, or [B, HV, Dv, Dk] with state_vk), as chunk_gated_delta_rule_nki on the torch path's conv and gates.
    A continued prefill chunk (VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE) passes the sequence's states: conv_state
    [B, 2Dk + HV Dv, K - 1] (the conv cache layout) and initial_state [B, HV, Dk, Dv] fp32 ([B, HV, Dv, Dk] with
    state_vk); both or neither.
    pack (VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK; zero initial states, T below half a chunk): the prologue's
    [B HV, Tp, .] rows cut to gdn_pack_seg(T) and C / seg (batch, head) chains packed per chunk, as gdn_prefill_inputs(pack=True)
    lays out the torch path's tensors; gdn_prefill_unpack undoes it. The packed kernel equals the unpacked one bit for bit."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    B, T, _ = p.shape
    C = chunk_size
    Tp = -(-T // C) * C  # the prologue's outputs are zero-padded to whole chunks (T not a multiple of 128: PREFILL_DN_PROLOGUE_ANY_T)
    assert (conv_state is None) == (initial_state is None), "a continued chunk passes both states"
    if conv_state is None:
        q, k, kb, vb, g = wrap_nki(gdn_prefill_prologue_kernel)[get_logical_nc_config()](p, conv_w, mask, gate_params, Dk=Dk, Dv=Dv, HV=HV, C=C)
        s0 = ()
    else:
        conv0 = conv_state.transpose(1, 2).contiguous().to(p.dtype)  # [B, K - 1, conv_dim], token-major
        q, k, kb, vb, g = wrap_nki(gdn_prefill_prologue_kernel)[get_logical_nc_config()](p, conv_w, mask, gate_params, conv0, Dk=Dk, Dv=Dv,
                                                                    HV=HV, C=C)
        s0 = (initial_state.to(torch.float32).reshape(B * HV, *initial_state.shape[2:]).contiguous(),)
    seg = gdn_pack_seg(T, C) if pack and conv_state is None else None
    if seg is not None:
        P = C // seg
        G = -(-(B * HV) // P) * P  # chains, padded to whole chunks with zero chains (zero outputs and states, dropped)

        def packed(t):  # [B HV, Tp, ...] -> [G / P, C, ...]: each chain's first seg rows, P chains per chunk
            t = t[:, :seg]
            t = F.pad(t, (0, 0) * (t.dim() - 1) + (0, G - B * HV)) if G > B * HV else t
            return t.reshape(G // P, C, *t.shape[2:])

        c = dict(H=G // P, N=1, C=C, D=Dk, Dv=Dv, inv_ndb=3, gbatch=1, interleave=8, pack=P,
                 seg_sel=gdn_prefill_seg_sel(C, seg, p.device))
        out, state = wrap_nki(gdn_prefill_kernel)[get_logical_nc_config()](*(packed(t) for t in (q, k, kb, vb, g)),
                                                     *gdn_prefill_consts(C, Dk, p.device, seg=seg), **c,
                                                     state_vk=state_vk, copy_engine=gdn_copy_engine(),
                                                     psum_direct=gdn_psum_direct())
        out, state = gdn_prefill_unpack(out, state, B, HV, T, c, state_vk=state_vk)  # [B, T, HV, Dv], [B, HV, ..]
        return out.contiguous().to(p.dtype), state
    out, state = wrap_nki(gdn_prefill_kernel)[get_logical_nc_config()](q, k, kb, vb, g, *gdn_prefill_consts(C, Dk, p.device), *s0,
                                                 H=B * HV, N=Tp // C, C=C, D=Dk, Dv=Dv, inv_ndb=3, gbatch=1,
                                                 interleave=8, state_vk=state_vk, copy_engine=gdn_copy_engine(),
                                                 psum_direct=gdn_psum_direct())
    if Tp > T:  # drop the padding rows, as chunk_gated_delta_rule_nki does
        out = out.reshape(B * HV, Tp, Dv)[:, :T]
    if HV == 1:
        out = out.reshape(B, T, 1, Dv)
    else:  # [(b, h), T, Dv] -> [B, T, HV, Dv]
        out = out.reshape(B, HV, T, Dv).transpose(1, 2).contiguous()
    return out.to(p.dtype), state.reshape((B, HV, Dv, Dk) if state_vk else (B, HV, Dk, Dv))


def chunk_gated_delta_rule_nki(query, key, value, g, beta, chunk_size=128, state_vk=False, initial_state=None, pack=False):
    """torch_chunk_gated_delta_rule_masked(query, key, value, g, beta, chunk_size, initial_state,
    output_final_state=True, use_qk_l2norm_in_kernel=True) with the chunk math and recurrence in gdn_prefill_kernel.
    initial_state: None (zero) or [B, H, D, Dv] fp32, [B, H, Dv, D] with state_vk (the cache layout).
    pack (VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK): with a zero initial state and T below half a chunk, several
    sequences per chunk (gdn_prefill_inputs(pack=True)).
    Returns (out [B, T, H, Dv] in query's dtype, final state [B, H, D, Dv] fp32, or [B, H, Dv, D] with state_vk)."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    B, T, H, _ = query.shape
    tensors, c = gdn_prefill_inputs(query, key, value, g, beta, chunk_size, pack=pack and initial_state is None)
    if initial_state is not None:
        tensors = tensors + (initial_state.to(torch.float32).reshape(B * H, *initial_state.shape[2:]).contiguous(),)
    out, state = wrap_nki(gdn_prefill_kernel)[get_logical_nc_config()](*tensors, **c, state_vk=state_vk, copy_engine=gdn_copy_engine(),
                                                 psum_direct=gdn_psum_direct())
    out, state = gdn_prefill_unpack(out, state, B, H, T, c, state_vk=state_vk)
    return out.contiguous().to(query.dtype), state
