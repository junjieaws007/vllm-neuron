# SPDX-License-Identifier: Apache-2.0
"""Fused GatedDeltaNet decode step (one token per sequence) as one NKI kernel. VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_KERNEL (on by default) selects it.

Replaces the middle of Qwen3_5MoeGatedDeltaNet._forward_decode, between the input projections and out_proj (both stay
XLA matmuls), with the same op order (see that method):
  conv:   win = [conv_state, qkv] (kernel 4, oldest first); conv = bf16(sum_j bf16(win_j * w_j)); new state = win[1:]
          then SiLU (bf16)
  q,k,v:  split of conv; q, k <- bf16(l2norm_fp32(.)), q *= Dk^-0.5 (fp32)
  gates:  g = A * softplus(a + dt_bias) (fp32, A = -exp(A_log)); beta = bf16(sigmoid(b))
  state:  S *= exp(g); kv = S^T k; delta = (v - kv) * beta; S += k (x) delta; o = bf16(S^T q)      (fp32, S [Dk, Dv])
  norm:   out = bf16(bf16(weight * bf16(o * rsqrt(mean(o^2) + eps))) * silu(z))  (Qwen3_5MoeRMSNormGated)
Layouts: rows (sequences) on partitions for the conv, gates and norms; for the state step each sequence's S is a
[Dk partitions, Dv] fp32 tile, all of a program's sequences resident in SBUF at once. kv = S^T k and o = S^T q are
Tensor-Engine matmuls with every sequence's k (q) stationary (row n of the result is sequence n's); the rank-1 update
k (x) delta is a matmul with K = rows, the stationary masked to row n. Sequences are split across the LNC programs.
Dtype / chip agnostic (bf16 + fp32 only), one value and one key head per rank (Qwen3.5 at TP >= 16).

Inputs: qkv [N, 2Dk + Dv] bf16 (in_proj_qkv output), z [N, Dv] bf16, ab [N, 2] bf16 (in_proj_a, in_proj_b outputs),
conv_state [N, 2Dk + Dv, K - 1] bf16 and rec_state [N, Dk, Dv] fp32 (gathered at the batch's slots), conv_w
[2Dk + Dv, K] bf16, gate_params [1, 2] fp32 (A, dt_bias), norm_w [1, Dv] bf16.
Outputs: o [N, Dv] bf16 (gated-normed, before out_proj), conv_state', rec_state' (same shapes as the inputs).
With norm_external=True (Dv split: this rank holds Dv of the head's columns), the kernel skips the gated norm:
o is bf16(S^T q) [N, Dv], and a 4th output sumsq [N, 1] fp32 holds sum(fp32(o)^2) over the local columns. The
caller all-reduces sumsq over the ranks of the head and applies the norm.
"""

import nki
import nki.isa as nisa
import nki.language as nl

ACT = nisa.engine.scalar
DGE = nisa.dge_mode.none  # static descriptors for every (static-address) DMA
NORM_EPS = 1e-6  # Qwen3.5 rms_norm_eps (gated norm)
L2_EPS = 1e-6  # _l2norm eps


@nki.jit
def deltanet_decode_kernel(qkv, z, ab, conv_state, rec_state, conv_w, gate_params, norm_w, norm_external=False):
    N, CD = qkv.shape
    Dv = z.shape[1]
    Dk = (CD - Dv) // 2
    KS1 = conv_state.shape[2]
    KS = KS1 + 1
    n_prog, pid = nl.num_programs(0), nl.program_id(0)
    if N % n_prog == 0:
        Np, r0 = N // n_prog, pid * (N // n_prog)
    else:
        Np, r0 = (N if pid == 0 else 0), 0
    o_out = nl.ndarray((N, Dv), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    cs_out = nl.ndarray((N, CD, KS1), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    rs_out = nl.ndarray((N, Dk, Dv), dtype=nl.float32, buffer=nl.shared_hbm)
    ss_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm) if norm_external else None
    if Np == 0:
        return (o_out, cs_out, rs_out, ss_out) if norm_external else (o_out, cs_out, rs_out)
    rows = slice(r0, r0 + Np)
    f32, bf16 = nl.float32, nl.bfloat16

    # ---- Stage A: rows on partitions ----
    qkv_sb = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=qkv_sb, src=qkv[rows, :], dge_mode=DGE)
    ab_sb = nl.ndarray((Np, 2), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=ab_sb, src=ab[rows, :], dge_mode=DGE)
    cs_sb = nl.ndarray((Np, CD * KS1), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs_sb, src=conv_state.reshape((N, CD * KS1))[rows, :], dge_mode=DGE)
    w_sb = nl.ndarray((Np, CD * KS), dtype=bf16, buffer=nl.sbuf)  # conv weights broadcast to every row
    nisa.dma_copy(dst=w_sb, src=conv_w.reshape((1, CD * KS)).ap(pattern=[[0, Np], [1, CD * KS]], offset=0),
                  dge_mode=DGE)
    gp_sb = nl.ndarray((Np, 2), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gp_sb, src=gate_params.ap(pattern=[[0, Np], [1, 2]], offset=0), dge_mode=DGE)
    if not norm_external:  # z and the norm weight are read only by the gated norm (Stage C)
        z_sb = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=z_sb, src=z[rows, :], dge_mode=DGE)
        nw_sb = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=nw_sb, src=norm_w.ap(pattern=[[0, Np], [1, Dv]], offset=0), dge_mode=DGE)

    def win(j):  # conv window tap j of every channel: state taps 0..KS-2, then the new qkv
        if j < KS1:
            return cs_sb.ap(pattern=[[CD * KS1, Np], [KS1, CD]], offset=j)
        return qkv_sb

    acc = nl.ndarray((Np, CD), dtype=f32, buffer=nl.sbuf)
    for j in range(KS):
        pj = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=pj, data1=win(j), data2=w_sb.ap(pattern=[[CD * KS, Np], [KS, CD]], offset=j),
                           op=nl.multiply)
        if j == 0:
            nisa.tensor_copy(dst=acc, src=pj)
        else:
            nisa.tensor_tensor(dst=acc, data1=acc, data2=pj, op=nl.add)
    conv_b = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=conv_b, src=acc)
    conv = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=conv, op=nl.silu, data=conv_b)
    csn = nl.ndarray((Np, CD * KS1), dtype=bf16, buffer=nl.sbuf)
    for j in range(KS1):
        nisa.tensor_copy(dst=csn.ap(pattern=[[CD * KS1, Np], [KS1, CD]], offset=j), src=win(j + 1))
    nisa.dma_copy(dst=cs_out.reshape((N, CD * KS1))[rows, :], src=csn, dge_mode=DGE)

    def l2norm_bf16(src):
        f = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=f, src=src)
        sq = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sq, data1=f, data2=f, op=nl.multiply)
        ss = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=1, keepdims=True)
        r = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=r, op=nl.rsqrt, data=ss, bias=L2_EPS)
        out = nl.ndarray((Np, Dk), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=out, data=f, op0=nl.multiply, operand0=r)
        return out

    qn = l2norm_bf16(conv[:, 0:Dk])
    kn = l2norm_bf16(conv[:, Dk:2 * Dk])
    qs = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=qs, data=qn, op0=nl.multiply, operand0=float(Dk) ** -0.5)
    kf = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kf, src=kn)
    vf = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=vf, src=conv[:, 2 * Dk:CD])

    af = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=af, src=ab_sb[:, 0:1])
    nisa.tensor_tensor(dst=af, data1=af, data2=gp_sb[:, 1:2], op=nl.add)  # a + dt_bias
    sp = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sp, op=nl.softplus, data=af)
    g = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=g, data1=sp, data2=gp_sb[:, 0:1], op=nl.multiply)  # A * softplus
    eg = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=eg, op=nl.exp, data=g)
    beta_b = nl.ndarray((Np, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=beta_b, op=nl.sigmoid, data=ab_sb[:, 1:2])
    beta = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=beta, src=beta_b)

    # ---- Stage B: per-sequence state S [Dk partitions, Dv] ----
    def transpose_f32(src, P, F):  # [P, F] -> [F, P] (bit-accurate PE transpose)
        pt = nl.ndarray((F, P), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=src, engine=nisa.engine.tensor)
        out = nl.ndarray((F, P), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=out, src=pt, engine=ACT)
        return out

    kT = transpose_f32(kf, Np, Dk)  # [Dk, Np]
    qT = transpose_f32(qs, Np, Dk)
    egrow = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=egrow, value=1.0)
    nisa.tensor_scalar(dst=egrow, data=egrow, op0=nl.multiply, operand0=eg)
    egT = transpose_f32(egrow, Np, Dk)  # column n = exp(g_n) on every partition

    S = nl.ndarray((Dk, Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=S, src=rec_state.ap(pattern=[[Dv, Dk], [Dk * Dv, Np], [1, Dv]], offset=r0 * Dk * Dv),
                  dge_mode=DGE)
    nisa.tensor_tensor(dst=S, data1=S, data2=egT.ap(pattern=[[Np, Dk], [1, Np], [0, Dv]]), op=nl.multiply)

    # kv[n] = k_n^T S_n for every n into one PSUM tile: the stationary is kT masked to column n, so row n receives
    # sequence n's product and every other row adds exact zeros (single-partition row copies are not addressable).
    ciT = nl.ndarray((Dk, Np), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ciT, pattern=[[1, Np]], offset=0, channel_multiplier=0)  # column index on every partition

    def masked_T(srcT, n):
        m = nl.ndarray((Dk, Np), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=m, data=ciT, op0=nl.equal, operand0=float(n))
        nisa.tensor_tensor(dst=m, data1=m, data2=srcT, op=nl.multiply)
        return m

    kv_ps = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.psum)
    for n in range(Np):
        nisa.nc_matmul(dst=kv_ps, stationary=masked_T(kT, n), moving=S[:, n, :], accumulate=n > 0)
    delta = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=delta, data1=vf, data2=kv_ps, op=nl.subtract)
    nisa.tensor_scalar(dst=delta, data=delta, op0=nl.multiply, operand0=beta)

    # identity [Np, Np] for selecting row n as the K = rows stationary of the rank-1 update
    ri = nl.ndarray((Np, Np), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ri, pattern=[[0, Np]], offset=0, channel_multiplier=1)  # partition index
    ci = nl.ndarray((Np, Np), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=ci, pattern=[[1, Np]], offset=0, channel_multiplier=0)  # column index
    eye = nl.ndarray((Np, Np), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=eye, data1=ri, data2=ci, op=nl.equal)

    o_ps = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.psum)
    for n in range(Np):
        km = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=km, data=kf, op0=nl.multiply, operand0=eye[:, n:n + 1])
        po = nl.ndarray((Dk, Dv), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=po, stationary=km, moving=delta)  # k_n (x) delta_n
        nisa.tensor_tensor(dst=S[:, n, :], data1=S[:, n, :], data2=po, op=nl.add)
        nisa.nc_matmul(dst=o_ps, stationary=masked_T(qT, n), moving=S[:, n, :], accumulate=n > 0)
    o = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o, src=o_ps)
    nisa.dma_copy(dst=rs_out.ap(pattern=[[Dv, Dk], [Dk * Dv, Np], [1, Dv]], offset=r0 * Dk * Dv), src=S,
                  dge_mode=DGE)

    # ---- Stage C: gated RMSNorm (rows on partitions) ----
    ob = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ob, src=o)
    hs = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=hs, src=ob)
    sq = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=hs, data2=hs, op=nl.multiply)
    ss = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=1, keepdims=True)
    if norm_external:
        nisa.dma_copy(dst=o_out[rows, :], src=ob, dge_mode=DGE)
        nisa.dma_copy(dst=ss_out[rows, :], src=ss, dge_mode=DGE)
        return o_out, cs_out, rs_out, ss_out
    r = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / Dv, bias=NORM_EPS)
    t = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=t, data=hs, op0=nl.multiply, operand0=r)
    t2 = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t2, data1=t, data2=nw_sb, op=nl.multiply)
    zs = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=zs, op=nl.silu, data=z_sb)
    res = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=res, data1=t2, data2=zs, op=nl.multiply)
    nisa.dma_copy(dst=o_out[rows, :], src=res, dge_mode=DGE)
    return o_out, cs_out, rs_out


# Same contract as deltanet_decode_kernel. Stage B runs with rows on partitions on the Vector engine: the cost
# follows N * Dk * Dv / partitions, not the row count (the PE version issues ~6 matmuls per row).
@nki.jit
def deltanet_decode_kernel_v2(qkv, z, ab, conv_state, rec_state, conv_w, gate_params, norm_w, norm_external=False):
    N, CD = qkv.shape
    Dv = z.shape[1]
    Dk = (CD - Dv) // 2
    KS1 = conv_state.shape[2]
    KS = KS1 + 1
    n_prog, pid = nl.num_programs(0), nl.program_id(0)
    if N % n_prog == 0:
        Np, r0 = N // n_prog, pid * (N // n_prog)
    else:
        Np, r0 = (N if pid == 0 else 0), 0
    o_out = nl.ndarray((N, Dv), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    cs_out = nl.ndarray((N, CD, KS1), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    rs_out = nl.ndarray((N, Dk, Dv), dtype=nl.float32, buffer=nl.shared_hbm)
    ss_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm) if norm_external else None
    if Np == 0:
        return (o_out, cs_out, rs_out, ss_out) if norm_external else (o_out, cs_out, rs_out)
    rows = slice(r0, r0 + Np)
    f32, bf16 = nl.float32, nl.bfloat16

    # ---- Stage A: rows on partitions ----
    qkv_sb = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=qkv_sb, src=qkv[rows, :], dge_mode=DGE)
    ab_sb = nl.ndarray((Np, 2), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=ab_sb, src=ab[rows, :], dge_mode=DGE)
    cs_sb = nl.ndarray((Np, CD * KS1), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs_sb, src=conv_state.reshape((N, CD * KS1))[rows, :], dge_mode=DGE)
    w_sb = nl.ndarray((Np, CD * KS), dtype=bf16, buffer=nl.sbuf)  # conv weights broadcast to every row
    nisa.dma_copy(dst=w_sb, src=conv_w.reshape((1, CD * KS)).ap(pattern=[[0, Np], [1, CD * KS]], offset=0),
                  dge_mode=DGE)
    gp_sb = nl.ndarray((Np, 2), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gp_sb, src=gate_params.ap(pattern=[[0, Np], [1, 2]], offset=0), dge_mode=DGE)
    if not norm_external:  # z and the norm weight are read only by the gated norm (Stage C)
        z_sb = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=z_sb, src=z[rows, :], dge_mode=DGE)
        nw_sb = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=nw_sb, src=norm_w.ap(pattern=[[0, Np], [1, Dv]], offset=0), dge_mode=DGE)

    def win(j):  # conv window tap j of every channel: state taps 0..KS-2, then the new qkv
        if j < KS1:
            return cs_sb.ap(pattern=[[CD * KS1, Np], [KS1, CD]], offset=j)
        return qkv_sb

    acc = nl.ndarray((Np, CD), dtype=f32, buffer=nl.sbuf)
    for j in range(KS):
        pj = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=pj, data1=win(j), data2=w_sb.ap(pattern=[[CD * KS, Np], [KS, CD]], offset=j),
                           op=nl.multiply)
        if j == 0:
            nisa.tensor_copy(dst=acc, src=pj)
        else:
            nisa.tensor_tensor(dst=acc, data1=acc, data2=pj, op=nl.add)
    conv_b = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=conv_b, src=acc)
    conv = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=conv, op=nl.silu, data=conv_b)
    csn = nl.ndarray((Np, CD * KS1), dtype=bf16, buffer=nl.sbuf)
    for j in range(KS1):
        nisa.tensor_copy(dst=csn.ap(pattern=[[CD * KS1, Np], [KS1, CD]], offset=j), src=win(j + 1))
    nisa.dma_copy(dst=cs_out.reshape((N, CD * KS1))[rows, :], src=csn, dge_mode=DGE)

    def l2norm_bf16(src):
        f = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=f, src=src)
        sq = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sq, data1=f, data2=f, op=nl.multiply)
        ss = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=1, keepdims=True)
        r = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=r, op=nl.rsqrt, data=ss, bias=L2_EPS)
        out = nl.ndarray((Np, Dk), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=out, data=f, op0=nl.multiply, operand0=r)
        return out

    qn = l2norm_bf16(conv[:, 0:Dk])
    kn = l2norm_bf16(conv[:, Dk:2 * Dk])
    qs = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=qs, data=qn, op0=nl.multiply, operand0=float(Dk) ** -0.5)
    kf = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kf, src=kn)
    vf = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=vf, src=conv[:, 2 * Dk:CD])

    af = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=af, src=ab_sb[:, 0:1])
    nisa.tensor_tensor(dst=af, data1=af, data2=gp_sb[:, 1:2], op=nl.add)  # a + dt_bias
    sp = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sp, op=nl.softplus, data=af)
    g = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=g, data1=sp, data2=gp_sb[:, 0:1], op=nl.multiply)  # A * softplus
    eg = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=eg, op=nl.exp, data=g)
    beta_b = nl.ndarray((Np, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=beta_b, op=nl.sigmoid, data=ab_sb[:, 1:2])
    beta = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=beta, src=beta_b)

    # ---- Stage B (v2): rows on partitions; row n's state S_n [Dk, Dv] fills the free dimension of partition n ----
    # One Vector-engine pass per step of the recurrence over all rows at once (no per-row loop). Every per-row
    # operand (exp(g), beta, k, q, v) is already on the row's partition: broadcast it with a zero-stride pattern.
    F = Dk * Dv
    S = nl.ndarray((Np, F), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=S, src=rec_state.reshape((N, F))[rows, :], dge_mode=DGE)
    nisa.tensor_scalar(dst=S, data=S, op0=nl.multiply, operand0=eg)  # S *= exp(g)

    def kv_view(t):  # [n, k, v]: the state order
        return t.ap(pattern=[[F, Np], [Dv, Dk], [1, Dv]])

    def vk_view(t):  # [n, v, k]: k innermost, for the sums over k
        return t.ap(pattern=[[F, Np], [1, Dv], [Dv, Dk]])

    def bcast_v(t):  # [n, k] -> [n, k, v]
        return t.ap(pattern=[[Dk, Np], [1, Dk], [0, Dv]])

    T = nl.ndarray((Np, F), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=kv_view(T), data1=kv_view(S), data2=bcast_v(kf), op=nl.multiply)
    kv = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=kv, op=nl.add, data=vk_view(T), axis=2)  # kv = S^T k
    delta = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=delta, data1=vf, data2=kv, op=nl.subtract)
    nisa.tensor_scalar(dst=delta, data=delta, op0=nl.multiply, operand0=beta)
    nisa.tensor_tensor(dst=kv_view(T), data1=bcast_v(kf), data2=delta.ap(pattern=[[Dv, Np], [0, Dk], [1, Dv]]),
                       op=nl.multiply)  # k (x) delta
    nisa.tensor_tensor(dst=S, data1=S, data2=T, op=nl.add)
    nisa.tensor_tensor(dst=kv_view(T), data1=kv_view(S), data2=bcast_v(qs), op=nl.multiply)
    o = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=o, op=nl.add, data=vk_view(T), axis=2)  # o = S^T q
    nisa.dma_copy(dst=rs_out.reshape((N, F))[rows, :], src=S, dge_mode=DGE)

    # ---- Stage C: gated RMSNorm (rows on partitions) ----
    ob = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ob, src=o)
    hs = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=hs, src=ob)
    sq = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=hs, data2=hs, op=nl.multiply)
    ss = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=1, keepdims=True)
    if norm_external:
        nisa.dma_copy(dst=o_out[rows, :], src=ob, dge_mode=DGE)
        nisa.dma_copy(dst=ss_out[rows, :], src=ss, dge_mode=DGE)
        return o_out, cs_out, rs_out, ss_out
    r = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / Dv, bias=NORM_EPS)
    t = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=t, data=hs, op0=nl.multiply, operand0=r)
    t2 = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t2, data1=t, data2=nw_sb, op=nl.multiply)
    zs = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=zs, op=nl.silu, data=z_sb)
    res = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=res, data1=t2, data2=zs, op=nl.multiply)
    nisa.dma_copy(dst=o_out[rows, :], src=res, dge_mode=DGE)
    return o_out, cs_out, rs_out


# deltanet_decode_kernel_v2 with the batch's states gathered from and written back to the slot caches in-kernel
# (VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_V3, 1 program). Same math and instruction order as v2; only the state
# loads and stores change:
#   conv_cache [S, CD, K - 1] bf16 and rec_cache [S, 1, Dk, Dv] fp32 are the layers' slot caches (prefill and the XLA
#   path use the same layouts); slots [N, 1] int32 is each row's slot, with S (out of range) for a pad row.
#   Row n's states are read from slot slots[n] with an indirect DMA (a pad row reads zeros) and the new states are
#   written back to the same slot in place (pad rows are skipped).
# Outputs: o (+ sumsq with norm_external) as v2, then conv_cache and rec_cache themselves: the in-place updated
# caches, returned so that the graph's aliasing pass threads the writes back to the caller's buffers.
@nki.jit
def deltanet_decode_kernel_v3(qkv, z, ab, conv_cache, rec_cache, slots, conv_w, gate_params, norm_w,
                              norm_external=False):
    N, CD = qkv.shape
    Dv = z.shape[1]
    Dk = (CD - Dv) // 2
    S_n, _, KS1 = conv_cache.shape
    KS = KS1 + 1
    assert nl.num_programs(0) == 1 and N <= 128, "v3: one program, rows on the partitions"
    Np = N
    o_out = nl.ndarray((N, Dv), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    ss_out = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm) if norm_external else None
    rows = slice(0, N)
    f32, bf16 = nl.float32, nl.bfloat16
    slot_sb = nl.ndarray((N, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slot_sb, src=slots, dge_mode=DGE)
    cs_flat = conv_cache.reshape((S_n, CD * KS1))
    rs_flat = rec_cache.reshape((S_n, Dk * Dv))

    def at_slots(t, width):  # row n -> t[slots[n], :] (indirect, out-of-range slots skipped)
        return t.ap(pattern=[[width, N], [1, width]], offset=0, vector_offset=slot_sb, indirect_dim=0)

    def slot_dma(dst, src):  # indirect DMA: software DGE (descriptors on GpSimd; indirect DMAs reject HWDGE)
        nisa.dma_copy(dst=dst, src=src, oob_mode=nisa.oob_mode.skip)

    # ---- Stage A: rows on partitions ----
    qkv_sb = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=qkv_sb, src=qkv[rows, :], dge_mode=DGE)
    ab_sb = nl.ndarray((Np, 2), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=ab_sb, src=ab[rows, :], dge_mode=DGE)
    cs_sb = nl.ndarray((Np, CD * KS1), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=cs_sb, value=0.0, engine=nisa.engine.gpsimd)  # pad rows keep zeros (finite)
    slot_dma(cs_sb, at_slots(cs_flat, CD * KS1))
    w_sb = nl.ndarray((Np, CD * KS), dtype=bf16, buffer=nl.sbuf)  # conv weights broadcast to every row
    nisa.dma_copy(dst=w_sb, src=conv_w.reshape((1, CD * KS)).ap(pattern=[[0, Np], [1, CD * KS]], offset=0),
                  dge_mode=DGE)
    gp_sb = nl.ndarray((Np, 2), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gp_sb, src=gate_params.ap(pattern=[[0, Np], [1, 2]], offset=0), dge_mode=DGE)
    if not norm_external:  # z and the norm weight are read only by the gated norm (Stage C)
        z_sb = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=z_sb, src=z[rows, :], dge_mode=DGE)
        nw_sb = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=nw_sb, src=norm_w.ap(pattern=[[0, Np], [1, Dv]], offset=0), dge_mode=DGE)

    def win(j):  # conv window tap j of every channel: state taps 0..KS-2, then the new qkv
        if j < KS1:
            return cs_sb.ap(pattern=[[CD * KS1, Np], [KS1, CD]], offset=j)
        return qkv_sb

    acc = nl.ndarray((Np, CD), dtype=f32, buffer=nl.sbuf)
    for j in range(KS):
        pj = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=pj, data1=win(j), data2=w_sb.ap(pattern=[[CD * KS, Np], [KS, CD]], offset=j),
                           op=nl.multiply)
        if j == 0:
            nisa.tensor_copy(dst=acc, src=pj)
        else:
            nisa.tensor_tensor(dst=acc, data1=acc, data2=pj, op=nl.add)
    conv_b = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=conv_b, src=acc)
    conv = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=conv, op=nl.silu, data=conv_b)
    csn = nl.ndarray((Np, CD * KS1), dtype=bf16, buffer=nl.sbuf)
    for j in range(KS1):
        nisa.tensor_copy(dst=csn.ap(pattern=[[CD * KS1, Np], [KS1, CD]], offset=j), src=win(j + 1))
    slot_dma(at_slots(cs_flat, CD * KS1), csn)

    def l2norm_bf16(src):
        f = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=f, src=src)
        sq = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sq, data1=f, data2=f, op=nl.multiply)
        ss = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=1, keepdims=True)
        r = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=r, op=nl.rsqrt, data=ss, bias=L2_EPS)
        out = nl.ndarray((Np, Dk), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=out, data=f, op0=nl.multiply, operand0=r)
        return out

    qn = l2norm_bf16(conv[:, 0:Dk])
    kn = l2norm_bf16(conv[:, Dk:2 * Dk])
    qs = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=qs, data=qn, op0=nl.multiply, operand0=float(Dk) ** -0.5)
    kf = nl.ndarray((Np, Dk), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kf, src=kn)
    vf = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=vf, src=conv[:, 2 * Dk:CD])

    af = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=af, src=ab_sb[:, 0:1])
    nisa.tensor_tensor(dst=af, data1=af, data2=gp_sb[:, 1:2], op=nl.add)  # a + dt_bias
    sp = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sp, op=nl.softplus, data=af)
    g = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=g, data1=sp, data2=gp_sb[:, 0:1], op=nl.multiply)  # A * softplus
    eg = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=eg, op=nl.exp, data=g)
    beta_b = nl.ndarray((Np, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=beta_b, op=nl.sigmoid, data=ab_sb[:, 1:2])
    beta = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=beta, src=beta_b)

    # ---- Stage B (v2): rows on partitions; row n's state S_n [Dk, Dv] fills the free dimension of partition n ----
    # One Vector-engine pass per step of the recurrence over all rows at once (no per-row loop). Every per-row
    # operand (exp(g), beta, k, q, v) is already on the row's partition: broadcast it with a zero-stride pattern.
    F = Dk * Dv
    S = nl.ndarray((Np, F), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=S, value=0.0, engine=nisa.engine.gpsimd)
    slot_dma(S, at_slots(rs_flat, F))
    nisa.tensor_scalar(dst=S, data=S, op0=nl.multiply, operand0=eg)  # S *= exp(g)

    def kv_view(t):  # [n, k, v]: the state order
        return t.ap(pattern=[[F, Np], [Dv, Dk], [1, Dv]])

    def vk_view(t):  # [n, v, k]: k innermost, for the sums over k
        return t.ap(pattern=[[F, Np], [1, Dv], [Dv, Dk]])

    def bcast_v(t):  # [n, k] -> [n, k, v]
        return t.ap(pattern=[[Dk, Np], [1, Dk], [0, Dv]])

    T = nl.ndarray((Np, F), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=kv_view(T), data1=kv_view(S), data2=bcast_v(kf), op=nl.multiply)
    kv = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=kv, op=nl.add, data=vk_view(T), axis=2)  # kv = S^T k
    delta = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=delta, data1=vf, data2=kv, op=nl.subtract)
    nisa.tensor_scalar(dst=delta, data=delta, op0=nl.multiply, operand0=beta)
    nisa.tensor_tensor(dst=kv_view(T), data1=bcast_v(kf), data2=delta.ap(pattern=[[Dv, Np], [0, Dk], [1, Dv]]),
                       op=nl.multiply)  # k (x) delta
    nisa.tensor_tensor(dst=S, data1=S, data2=T, op=nl.add)
    nisa.tensor_tensor(dst=kv_view(T), data1=kv_view(S), data2=bcast_v(qs), op=nl.multiply)
    o = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=o, op=nl.add, data=vk_view(T), axis=2)  # o = S^T q
    slot_dma(at_slots(rs_flat, F), S)

    # ---- Stage C: gated RMSNorm (rows on partitions) ----
    ob = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ob, src=o)
    hs = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=hs, src=ob)
    sq = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=hs, data2=hs, op=nl.multiply)
    ss = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=1, keepdims=True)
    if norm_external:
        nisa.dma_copy(dst=o_out[rows, :], src=ob, dge_mode=DGE)
        nisa.dma_copy(dst=ss_out[rows, :], src=ss, dge_mode=DGE)
        return o_out, conv_cache, rec_cache, ss_out
    r = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / Dv, bias=NORM_EPS)
    t = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=t, data=hs, op0=nl.multiply, operand0=r)
    t2 = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t2, data1=t, data2=nw_sb, op=nl.multiply)
    zs = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=zs, op=nl.silu, data=z_sb)
    res = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=res, data1=t2, data2=zs, op=nl.multiply)
    nisa.dma_copy(dst=o_out[rows, :], src=res, dge_mode=DGE)
    return o_out, conv_cache, rec_cache
