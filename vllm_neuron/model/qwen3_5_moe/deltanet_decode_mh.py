# SPDX-License-Identifier: Apache-2.0
"""Fused GatedDeltaNet decode step for one key head and HV value heads per rank (Qwen3.5-122B-A10B at TP16: 16 key
heads, 64 value heads, so 1 key head and 4 value heads per rank). VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_MH
(on by default) selects it.

This is deltanet_decode_kernel_v3 (the conv, the gates, the l2norm, the Vector-engine recurrence and the gated norm,
with the state gather and scatter at the slots inside the kernel) with two changes:
  - HV value heads share the key head (the GQA layout of Qwen3_5MoeGatedDeltaNet: q and k are repeated over the
    value heads). The conv runs over all CD = 2 Dk + HV Dv channels at once. The recurrence and the gated norm run
    once for each value head h, with q, k of the key head, v_h, a_h, b_h and the state S_h.
  - The rows are split over the LNC programs. Each program gathers and writes the states of its own rows.
Op order (per value head, as Qwen3_5MoeGatedDeltaNet._forward_decode):
  conv:   win = [conv_state, qkv]; conv = bf16(sum_j bf16(win_j * w_j)); new state = win[1:]; SiLU (bf16)
  q, k:   bf16(l2norm_fp32(.)), q *= Dk^-0.5 (fp32)
  gates:  g_h = A_h * softplus(a_h + dt_bias_h) (fp32); beta_h = bf16(sigmoid(b_h))
  state:  S_h *= exp(g_h); kv = S_h^T k; delta = (v_h - kv) * beta_h; S_h += k (x) delta; o_h = bf16(S_h^T q)
  norm:   out_h = bf16(bf16(weight * bf16(o_h * rsqrt(mean(o_h^2) + eps))) * silu(z_h))

Inputs: qkv [N, CD] bf16, z [N, HV Dv] bf16, ab [N, 2 HV] bf16 (a of the HV heads, then b of the HV heads),
conv_cache [S, CD, K - 1] bf16, rec_cache [S, HV, Dk, Dv] fp32 (HF layout; with state_vk the bytes hold S^T [S, HV, Dv, Dk],
the DN_STATE_VK cache layout), slots [N, 1] int32 (a slot
outside [0, S) is a pad row: it reads zeros and is not written), conv_w [CD, K] bf16, gate_params [2, HV] fp32 (row 0:
A = -exp(A_log), row 1: dt_bias), norm_w [1, Dv] bf16.
Outputs: o [N, HV Dv] bf16 (gated-normed, before out_proj), then conv_cache and rec_cache (written in place).
"""

import nki
import nki.isa as nisa
import nki.language as nl

DGE = nisa.dge_mode.none  # static descriptors for every (static-address) DMA
NORM_EPS = 1e-6  # Qwen3.5 rms_norm_eps (gated norm)
L2_EPS = 1e-6  # _l2norm eps


@nki.jit
def deltanet_decode_kernel_mh(qkv, z, ab, conv_cache, rec_cache, slots, conv_w, gate_params, norm_w, state_vk=False):
    N, CD = qkv.shape
    S_n, HV, Dk, Dv = rec_cache.shape
    KS1 = conv_cache.shape[2]
    KS = KS1 + 1
    assert CD == 2 * Dk + HV * Dv, (CD, Dk, HV, Dv)
    n_prog, pid = nl.num_programs(0), nl.program_id(0)
    if N % n_prog == 0:
        Np, r0 = N // n_prog, pid * (N // n_prog)
    else:
        Np, r0 = (N if pid == 0 else 0), 0
    assert Np <= 128, "the rows of a program go on the partitions"
    o_out = nl.ndarray((N, HV * Dv), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    if Np == 0:
        return o_out, conv_cache, rec_cache
    rows = slice(r0, r0 + Np)
    f32, bf16 = nl.float32, nl.bfloat16
    F = Dk * Dv

    slot_sb = nl.ndarray((Np, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slot_sb, src=slots[rows, :], dge_mode=DGE)
    cs_flat = conv_cache.reshape((S_n, CD * KS1))
    rs_flat = rec_cache.reshape((S_n, HV * F))

    def at_slots(t, row_width, width, offset):  # row n -> t[slots[n], offset:offset + width] (indirect)
        return t.ap(pattern=[[row_width, Np], [1, width]], offset=offset, vector_offset=slot_sb, indirect_dim=0)

    def slot_dma(dst, src):  # indirect DMA: software DGE; out-of-range slots skipped
        nisa.dma_copy(dst=dst, src=src, oob_mode=nisa.oob_mode.skip)

    # ---- Stage A: rows on partitions: conv over all channels, l2norm of q and k ----
    qkv_sb = nl.ndarray((Np, CD), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=qkv_sb, src=qkv[rows, :], dge_mode=DGE)
    ab_sb = nl.ndarray((Np, 2 * HV), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=ab_sb, src=ab[rows, :], dge_mode=DGE)
    z_sb = nl.ndarray((Np, HV * Dv), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=z_sb, src=z[rows, :], dge_mode=DGE)
    cs_sb = nl.ndarray((Np, CD * KS1), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=cs_sb, value=0.0, engine=nisa.engine.gpsimd)  # pad rows keep zeros (finite)
    slot_dma(cs_sb, at_slots(cs_flat, CD * KS1, CD * KS1, 0))
    w_sb = nl.ndarray((Np, CD * KS), dtype=bf16, buffer=nl.sbuf)  # conv weights broadcast to every row
    nisa.dma_copy(dst=w_sb, src=conv_w.reshape((1, CD * KS)).ap(pattern=[[0, Np], [1, CD * KS]], offset=0),
                  dge_mode=DGE)
    gp_sb = nl.ndarray((Np, 2 * HV), dtype=f32, buffer=nl.sbuf)  # [A_0 .. A_HV-1, dt_bias_0 .. dt_bias_HV-1]
    nisa.dma_copy(dst=gp_sb, src=gate_params.reshape((1, 2 * HV)).ap(pattern=[[0, Np], [1, 2 * HV]], offset=0),
                  dge_mode=DGE)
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
    slot_dma(at_slots(cs_flat, CD * KS1, CD * KS1, 0), csn)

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

    # The state of one value head is F = Dk Dv fp32 values a row: S[k, v] at k Dv + v, or (state_vk, the S^T cache
    # layout) at v Dk + k. Every view below iterates [n, v, k] (k innermost), so the two sums over k read S
    # contiguously under state_vk (a stride of Dv otherwise).
    if state_vk:
        def s_view(t):
            return t.ap(pattern=[[F, Np], [Dk, Dv], [1, Dk]])
    else:
        def s_view(t):
            return t.ap(pattern=[[F, Np], [1, Dv], [Dv, Dk]])

    def bcast_k(t):  # [n, k] -> [n, v, k]
        return t.ap(pattern=[[Dk, Np], [0, Dv], [1, Dk]])

    def bcast_v(t):  # [n, v] -> [n, v, k]
        return t.ap(pattern=[[Dv, Np], [1, Dv], [0, Dk]])

    # ---- Stage B + C, once for each value head: gates, recurrence (state at the slots), gated norm ----
    S = nl.ndarray((Np, F), dtype=f32, buffer=nl.sbuf)
    T = nl.ndarray((Np, F), dtype=f32, buffer=nl.sbuf)
    res_all = nl.ndarray((Np, HV * Dv), dtype=bf16, buffer=nl.sbuf)
    for h in range(HV):
        vf = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=vf, src=conv[:, 2 * Dk + h * Dv:2 * Dk + (h + 1) * Dv])

        af = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=af, src=ab_sb[:, h:h + 1])
        nisa.tensor_tensor(dst=af, data1=af, data2=gp_sb[:, HV + h:HV + h + 1], op=nl.add)  # a + dt_bias
        sp = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=sp, op=nl.softplus, data=af)
        g = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=g, data1=sp, data2=gp_sb[:, h:h + 1], op=nl.multiply)  # A * softplus
        eg = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=eg, op=nl.exp, data=g)
        beta_b = nl.ndarray((Np, 1), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=beta_b, op=nl.sigmoid, data=ab_sb[:, HV + h:HV + h + 1])
        beta = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=beta, src=beta_b)

        nisa.memset(dst=S, value=0.0, engine=nisa.engine.gpsimd)
        slot_dma(S, at_slots(rs_flat, HV * F, F, h * F))
        # kv = (S exp(g))^T k: the decay and the product with k in one instruction (same fp32 ops as S *= exp(g);
        # T = S * k)
        nisa.scalar_tensor_tensor(dst=s_view(T), data=s_view(S), op0=nl.multiply, operand0=eg, op1=nl.multiply,
                                  operand1=bcast_k(kf))
        kv = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=kv, op=nl.add, data=s_view(T), axis=2)
        delta = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=delta, data1=vf, data2=kv, op=nl.subtract)
        nisa.tensor_scalar(dst=delta, data=delta, op0=nl.multiply, operand0=beta)
        nisa.tensor_tensor(dst=s_view(T), data1=bcast_k(kf), data2=bcast_v(delta), op=nl.multiply)  # k (x) delta
        # S = S exp(g) + k (x) delta
        nisa.scalar_tensor_tensor(dst=s_view(S), data=s_view(S), op0=nl.multiply, operand0=eg, op1=nl.add,
                                  operand1=s_view(T))
        nisa.tensor_tensor(dst=s_view(T), data1=s_view(S), data2=bcast_k(qs), op=nl.multiply)
        o = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=o, op=nl.add, data=s_view(T), axis=2)  # o = S^T q
        slot_dma(at_slots(rs_flat, HV * F, F, h * F), S)

        ob = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=o)
        hs = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=hs, src=ob)
        sq = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sq, data1=hs, data2=hs, op=nl.multiply)
        ss = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=1, keepdims=True)
        r = nl.ndarray((Np, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / Dv, bias=NORM_EPS)
        t = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t, data=hs, op0=nl.multiply, operand0=r)
        t2 = nl.ndarray((Np, Dv), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t2, data1=t, data2=nw_sb, op=nl.multiply)
        zs = nl.ndarray((Np, Dv), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=zs, op=nl.silu, data=z_sb[:, h * Dv:(h + 1) * Dv])
        nisa.tensor_tensor(dst=res_all[:, h * Dv:(h + 1) * Dv], data1=t2, data2=zs, op=nl.multiply)
    nisa.dma_copy(dst=o_out[rows, :], src=res_all, dge_mode=DGE)
    return o_out, conv_cache, rec_cache
