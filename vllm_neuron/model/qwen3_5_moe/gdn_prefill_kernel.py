# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaNet chunked prefill as one NKI kernel (Qwen3.5 prefill, LNC1).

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


def kernel_assert(condition, message=""):
    assert condition, message


_PARTITION_MAX = 128


def _mm(stationary, moving, M, N):
    """stationary[K,M] -> stationary^T @ moving[K,N] -> SBUF [M,N]."""
    ps = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=stationary, moving=moving)
    sb = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sb, src=ps)
    return sb


def _transpose(src, P, F):
    """src[P,F] -> SBUF [F,P] via Tensor-engine transpose (P,F <= 128).

    Tensor-engine nc_transpose is a matmul with an identity moving tensor; it
    reads SBUF and writes PSUM. Copy to SBUF for downstream ops.
    """
    ps = nl.ndarray((F, P), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps, data=src, engine=nisa.engine.tensor)
    dst = nl.ndarray((F, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=dst, src=ps)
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
        u = _mm(dT, t, C, C)                                # d @ t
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
        t = _mm(mpT, dm, C, 2 * C)                          # [mp @ d | mp @ mp]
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
    q_h, k_h, kb_h, vb_h, g_h, eye, tril_incl, strict_lower, eye_d, inv_bd8, inv_bd32, inv_r8T, inv_r32T,
    H=1, N=1, C=1, D=1, Dv=1, inv_ndb=3, gbatch=1, interleave=1,
):
    """Per-chunk GDN math + cross-chunk scan for H heads x N chunks. Compile-time ints: H, N, C (128), D, Dv (<= 128),
    inv_ndb = 3 (doubling steps of the stable inverse's 8 x 8 blocks). inv_bd8, inv_bd32 [C, C], inv_r8T, inv_r32T
    [3, C, C]: the inverse's masks (_stable_inverse). gbatch: the source branch's g-chain batching. interleave: chunk
    bodies in flight at once (_interleave; 1 = one after another)."""
    Tp = N * C
    kernel_assert(C == _PARTITION_MAX, "C (chunk) must be 128 (the source branch's free-axis C<128 inverse does not compile on trn3)")
    kernel_assert(D <= _PARTITION_MAX and Dv <= _PARTITION_MAX, "head dims must be <= 128")
    # NOTE: D<=C is NO LONGER required — G's [D,D] identity comes from the dedicated eye_d tile
    # (not sliced from eye[C,C]) and g_last is broadcast to [D,1] independently, so any chunk
    # size C (incl. C<D, e.g. C=32/64 with head_dim 128) is supported.

    out_hbm = nl.ndarray((H, Tp, Dv), dtype=nl.float32, buffer=nl.shared_hbm)
    state_hbm = nl.ndarray((H, D, Dv), dtype=nl.float32, buffer=nl.shared_hbm)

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
        for h in range(H):
            # g_h[h] is [Tp] = N chunks of C contiguous. Build [C, N] with chunk i in column i:
            # element [c, i] = g_h[h, i*C + c] -> partition stride 1, free-axis stride C.
            gmat = nl.ndarray((C, N), dtype=nl.float32, buffer=nl.sbuf)
            for i in range(N):
                nisa.dma_copy(dst=gmat[0:C, i:i + 1], src=g_h[h, i * C:(i + 1) * C].reshape((C, 1)))
            gcum_all[h] = _mm(triu_sb, gmat, C, N)              # triu^T @ gmat -> [C,N] all cumsums
            gexp_all[h] = nl.ndarray((C, N), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=gexp_all[h], op=nl.exp, data=gcum_all[h])
            # g_last per chunk. NOTE: must reproduce the per-chunk path's tensor_reduce EXACTLY,
            # not read gcum[C-1]. Both are valid fp32 sums of the same C values but they associate
            # differently (measured ~1e-7 apart), and that difference propagates through
            # k_decay/G into every output element. So transpose to [N,C] (chunk per partition) and
            # reduce along the free axis — the same sequential order over the same C values as the
            # per-chunk tensor_reduce(grow) — then broadcast back.
            gmatT = _transpose(gmat, C, N)                       # [N,C] chunk i on partition i
            gsum_col = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=gsum_col, op=nl.add, data=gmatT, axis=(1,))
            gsum_row = _transpose(gsum_col, N, 1)                # [1,N] g_last per chunk
            glast_all[h] = _mm(ones_1C, gsum_row, C, N)         # [C,N] every row = g_last_i
            glastD_all[h] = _mm(ones_1D, gsum_row, D, N)        # [D,N] every row = g_last_i

    # cross-chunk recurrent state S[D, Dv] per head, zero at the head's first chunk (each head of each sequence is its
    # own chain). Stages 3-10 of a chunk do not depend on S, so chunk bodies interleave (_interleave); only Stage 11
    # (the scan, after the body's last yield) reads and writes S, in chunk order.
    S_all = [None] * H

    def _body(h, i):
        if i == 0:
            S_all[h] = nl.zeros((D, Dv), dtype=nl.float32, buffer=nl.sbuf)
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
        gcum_row_bc = _mm(ones_1C, gcum_row, C, C)          # [C,C] every row = gcum_row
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
        M = _mm(kbT, kT, C, C)                              # kb @ k^T  [C,C]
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
        A = _mm(qT, kT, C, C)                               # q @ k^T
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
        Yaw = _mm(AT, uw, C, Dv + D)                        # [A @ u | A @ w], one matmul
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
        GkwT = _mm(w, k_decay, D, D)                        # w^T @ k_decay = (k_decay^T@w)^T  [D,D]
        glast_exp_D = nl.ndarray((D, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=glast_exp_D, op=nl.exp, data=glast_col_D)  # [D,1], C-independent
        GT = nl.ndarray((D, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=GT, data=eyeD_sb, op0=nl.multiply,
                           operand0=glast_exp_D)             # e^{g_last} * I_D  (diagonal = symmetric)
        nisa.tensor_tensor(dst=GT, data1=GT, data2=GkwT, op=nl.subtract)  # GT = e^{g_last}I_D - (k_decay^T@w)^T

        yield

        # ===== Stage 11: scan  out_i = Y + P@S ;  S = KU + G@S =====
        PT = _transpose(P, C, D)                            # [D,C]  (P^T)
        PS = _mm(PT, S_sb, C, Dv)                           # P @ S  [C,Dv]
        out_cd = nl.ndarray((C, Dv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=out_cd, data1=Y, data2=PS, op=nl.add)
        GS = _mm(GT, S_sb, D, Dv)                           # G @ S  [D,Dv]
        S_new = nl.ndarray((D, Dv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=S_new, data1=KU, data2=GS, op=nl.add)
        nisa.tensor_copy(dst=S_sb, src=S_new)               # carry forward

        # ===== Stage 12: write out_i (static offset) =====
        nisa.dma_copy(dst=out_hbm[h, c0:c0 + C, 0:Dv], src=out_cd)
        if i == N - 1:
            nisa.dma_copy(dst=state_hbm[h, 0:D, 0:Dv], src=S_sb)

    _interleave((_body(h, i) for h in range(H) for i in range(N)), interleave)

    return out_hbm, state_hbm




def gdn_prefill_inputs(query, key, value, g, beta, chunk_size=128):
    """The torch path's prologue (torch_chunk_gated_delta_rule_masked with use_qk_l2norm_in_kernel=True: l2norm in the
    input dtype, fp32, zero padding to a multiple of chunk_size, q / sqrt(D), k * beta, v * beta), then batch folded
    into heads. query, key [B, T, H, D], value [B, T, H, Dv], g, beta [B, T, H]. Returns the kernel's tensor inputs
    and compile-time ints."""
    from .delta_rule_chunked import _l2norm

    query = _l2norm(query, dim=-1)
    key = _l2norm(key, dim=-1)
    query, key, value, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)]
    B, H, T, D = key.shape
    Dv = value.shape[-1]
    C = chunk_size
    pad = (C - T % C) % C
    query = F.pad(query, (0, 0, 0, pad))
    key = F.pad(key, (0, 0, 0, pad))
    value = F.pad(value, (0, 0, 0, pad))
    beta = F.pad(beta, (0, pad))
    g = F.pad(g, (0, pad))
    Tp = T + pad
    query = query * (1 / (D ** 0.5))
    kb = key * beta.unsqueeze(-1)
    vb = value * beta.unsqueeze(-1)
    dev = query.device
    eye = torch.eye(C, dtype=torch.float32, device=dev)
    tril_incl = torch.tril(torch.ones(C, C, dtype=torch.float32, device=dev))
    strict_lower = torch.tril(torch.ones(C, C, dtype=torch.float32, device=dev), diagonal=-1)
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
    tensors = (query.reshape(B * H, Tp, D), key.reshape(B * H, Tp, D), kb.reshape(B * H, Tp, D),
               vb.reshape(B * H, Tp, Dv), g.reshape(B * H, Tp), eye, tril_incl, strict_lower, eye_d, inv_bd8, inv_bd32,
               inv_r8T, inv_r32T)
    # interleave 8: trn3 LNC1 kernel time 1834 -> 697 us at 4 x 2048 (a b128 step), 508 -> 208 us at 1 x 2176 (b1);
    # 6 is 718 / 201 us, 4 is 771 / 236 us
    consts = dict(H=B * H, N=Tp // C, C=C, D=D, Dv=Dv, inv_ndb=3, gbatch=1, interleave=8)
    return tensors, consts


def chunk_gated_delta_rule_nki(query, key, value, g, beta, chunk_size=128):
    """torch_chunk_gated_delta_rule_masked(query, key, value, g, beta, chunk_size, initial_state=None,
    output_final_state=True, use_qk_l2norm_in_kernel=True) with the chunk math and recurrence in gdn_prefill_kernel.
    Returns (out [B, T, H, Dv] in query's dtype, final state [B, H, D, Dv] fp32)."""
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    B, T, H, _ = query.shape
    tensors, c = gdn_prefill_inputs(query, key, value, g, beta, chunk_size)
    out, state = wrap_nki(gdn_prefill_kernel)[1](*tensors, **c)
    Tp, Dv = c["N"] * c["C"], c["Dv"]
    out = out.reshape(B, H, Tp, Dv)[:, :, :T].transpose(1, 2).contiguous().to(query.dtype)
    return out, state.reshape(B, H, c["D"], Dv)
