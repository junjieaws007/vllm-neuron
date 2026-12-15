# SPDX-License-Identifier: Apache-2.0
"""Chip-neutral helpers of the Qwen3.5 decode MoE block kernels and the decode layer kernels: the RMSNorm on SBUF rows,
the bf16x3 split of its fp32 scale, the router with this rank's local affinities and an SBUF identity. The MXFP4
block (mxfp4_moe_block.py, trn3) and the bf16 block (trn2) share them."""

import functools
import inspect

import nki.isa as nisa
import nki.language as nl
import nkilib.core.router_topk.router_topk as _router_topk_module
from nkilib.core.router_topk.router_topk import XSBLayout_tp201__2
from nkilib.core.router_topk.router_topk import router_topk as _router_topk
from nkilib.core.utils.common_types import RouterActFnType

NORM_EPS = 1e-6

# The SBUF-weight branch of nkilib router_topk: the kernel detects w's buffer itself, so the signature doesn't show it.
_ROUTER_SBUF_W_CHECK = "w.buffer == nl.sbuf"


def router_topk_source_takes_sbuf_w(source: str) -> bool:
    """Whether router_topk source text has the branch that takes w already in SBUF ([128, H/128, E])."""
    return _ROUTER_SBUF_W_CHECK in source


@functools.lru_cache(maxsize=None)
def router_topk_takes_sbuf_w() -> bool:
    """Whether the installed nkilib router_topk accepts the router weight already in SBUF, which load_router_w
    (VLLM_NEURON_BACKEND_QWEN35_GK_ROUTER_AFTER_MIX) needs. Older nkilib reads w as [H, E] only."""
    try:
        return router_topk_source_takes_sbuf_w(inspect.getsource(_router_topk_module))
    except (OSError, TypeError):
        return False

NCOL = 512  # moving free size per matmul = one 2 KiB PSUM bank of fp32
DGE = nisa.dge_mode.none  # static DMA descriptors


def split_gamma_bf16x3(gamma, check=True):
    """fp32 RMSNorm scale [H] -> [3, H] bf16 (hi, mid, lo) with hi + mid + lo == gamma exactly in fp32, so the kernel
    broadcasts it over the token rows with one K=3 bf16 matmul (fp32 PSUM) per 512 columns. torch ops, so the model
    can run it in its graph (check=False there: the check reads the values on the host)."""
    import torch

    g = gamma.float().reshape(-1)
    hi = g.to(torch.bfloat16)
    r = g - hi.float()
    mid = r.to(torch.bfloat16)
    lo = (r - mid.float()).to(torch.bfloat16)
    if check:
        assert torch.equal(hi.float() + mid.float() + lo.float(), g)
    return torch.stack([hi, mid, lo])


def split_gamma_bf16x3_rows(gamma):
    """split_gamma_bf16x3 for each row of [L, H]: [L, 3, H] bf16 (no check; torch ops, run in the model's graph)."""
    import torch

    g = gamma.float()
    hi = g.to(torch.bfloat16)
    r = g - hi.float()
    mid = r.to(torch.bfloat16)
    lo = (r - mid.float()).to(torch.bfloat16)
    return torch.stack([hi, mid, lo], dim=-2)


def _identity(n):
    """[n, n] bf16 identity in SBUF (moving operand of the fp32-output transposes in _kq_tile)."""
    ones = nl.ndarray((n, n), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=nisa.engine.gpsimd)
    ident = nl.ndarray((n, n), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.affine_select(dst=ident, pattern=[[-1, n]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0)
    return ident


def order_after(hbm, sb):
    """Make the next write of the SBUF tile sb (a DMA load) wait until the last element of the HBM tensor hbm is written:
    copy that element into sb's first element, which the load then overwrites (the scheduler keeps the write-after-write
    order). For a load that shares the DMA engines with a latency-critical write (a collective's source) and would
    otherwise start as soon as its SBUF frees up. hbm is written in program order, its last element last."""
    n = hbm.shape[0] * hbm.shape[1]
    last = hbm.reshape((1, n))
    e = nl.ndarray((1, 1), dtype=hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=e, src=last[:, n - 1:n], dge_mode=DGE)
    free = 1
    for d in sb.shape[1:]:
        free *= d
    nisa.tensor_copy(dst=sb.reshape((sb.shape[0], free))[0:1, 0:1], src=e)


def load_router_w(router_w, after=None):
    """router_w [H, E] (HBM) -> SBUF [128, H / 128, E] with w_sb[p, t, e] = router_w[t * 128 + p, e]: nkilib
    router_topk's weight layout for x_sb_layout 2, loaded here so the caller chooses when (after: order_after)."""
    H, E = router_w.shape
    HT = H // 128
    w_sb = nl.ndarray((128, HT, E), dtype=router_w.dtype, buffer=nl.sbuf)
    if after is not None:
        order_after(after, w_sb)
    nisa.dma_copy(dst=w_sb, src=router_w.ap(pattern=[[E, 128], [128 * E, HT], [1, E]], offset=0), dge_mode=DGE)
    return w_sb


def _router_local(x_rt, router_w, local_ids, aff, T, E_L, top_k, lid_offset=0):
    """nkilib router_topk on x_rt (NF.router's settings), then this rank's local affinities into aff [T, E_L] fp32:
    aff[t, e] = sum_k (idx[t, k] == local_ids[lid_offset + e]) * eager[t, k], rounded to bf16 (NF.router output).
    router_w: [H, E] in HBM (router_topk loads it) or load_router_w's SBUF tile. local_ids: [1, >= lid_offset + E_L]
    fp32 (lid_offset 0: the [1, E_L] ids; a per-layer table of an expert permutation otherwise)."""
    f32, bf16 = nl.float32, nl.bfloat16
    idx_sb = nl.ndarray((T, top_k), dtype=nl.uint32, buffer=nl.sbuf)
    routed = _router_topk(
        x=x_rt.permute([0, 2, 1]), w=router_w, w_bias=None, router_logits=None, expert_affinities=None,
        expert_index=idx_sb,
        act_fn=RouterActFnType.SOFTMAX, k=top_k, x_hbm_layout=0, x_sb_layout=XSBLayout_tp201__2,
        router_pre_norm=True, norm_topk_prob=True, use_column_tiling=False, use_indirect_dma_scatter=False,
        return_eager_affi=True, shard_on_tokens=False, skip_store_router_logits=True,
        skip_store_expert_affinities=True)
    idx, eager = routed[1], routed[3].reshape((T, top_k))
    idx_f = nl.ndarray((T, top_k), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idx_f, src=idx)
    lid = nl.ndarray((T, E_L), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lid, src=local_ids.ap(pattern=[[0, T], [1, E_L]], offset=lid_offset), dge_mode=DGE)
    for le in range(E_L):
        m = nl.ndarray((T, top_k), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=m, data=idx_f, op0=nl.equal, operand0=lid[:, le:le + 1])
        nisa.tensor_tensor(dst=m, data1=m, data2=eager, op=nl.multiply)
        nisa.tensor_reduce(dst=aff[:, le:le + 1], op=nl.add, data=m, axis=1, keepdims=True)
    aff_b = nl.ndarray((T, E_L), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=aff_b, src=aff)
    nisa.tensor_copy(dst=aff, src=aff_b)


def rms_norm_rows(hb, gamma3, normed):
    """Qwen3_5MoeRMSNorm on rows in SBUF (rows on partitions, fp32 inside): normed = bf16((1 + w) * (h * r)), with
    r = rsqrt(mean(h^2) + eps). hb [T, H] bf16 (SBUF), gamma3 [3, H] bf16 (HBM, split_gamma_bf16x3), normed [T, H] bf16
    (SBUF). The sum of squares runs on Scalar, the fused scale on Vector."""
    T, H = hb.shape
    f32, bf16 = nl.float32, nl.bfloat16
    g3 = nl.ndarray((3, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=g3, src=gamma3, dge_mode=DGE)
    ones = nl.ndarray((3, T), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ss = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=normed, op=nl.square, data=hb, reduce_op=nl.add, reduce_res=ss,
                    reduce_cmd=nisa.reduce_cmd.reset_reduce)  # the squares are discarded (normed is overwritten)
    r = nl.ndarray((T, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=r, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=NORM_EPS)
    for n in range(H // NCOL):  # gamma broadcast over the rows: ones^T @ [hi; mid; lo] (exact in fp32 PSUM)
        pg = nl.ndarray((T, NCOL), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pg, stationary=ones, moving=g3[:, n * NCOL:(n + 1) * NCOL])
        nisa.scalar_tensor_tensor(dst=normed[:, n * NCOL:(n + 1) * NCOL], data=hb[:, n * NCOL:(n + 1) * NCOL],
                                  op0=nl.multiply, operand0=r, op1=nl.multiply,
                                  operand1=pg)  # bf16((h * r) * gamma)


def rms_norm_shard(xs, gamma3, normed, exact=False):
    """rms_norm_rows on one token row held across the partitions: xs [P, C] bf16 (SBUF), xs[p, c] = x[p * C + c] with
    H = P * C, gamma3 [3, H] bf16 (HBM, split_gamma_bf16x3), normed [P, C] bf16 (SBUF). The same ops per element as
    rms_norm_rows; the sum of squares adds per-partition sums across the partitions (a ones matmul of their exact bf16x3
    split, fp32 PSUM), so it may round differently from the one-partition sum. exact=True sums the squares of the row on
    one partition as rms_norm_rows does (an HBM round trip and one H-wide pass: bit-identical to it, slower)."""
    P, C = xs.shape
    H = P * C
    f32, bf16 = nl.float32, nl.bfloat16
    g3 = nl.ndarray((P, 3, C), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=g3, src=gamma3.ap(pattern=[[C, P], [H, 3], [1, C]], offset=0), dge_mode=DGE)
    g = nl.ndarray((P, C), dtype=f32, buffer=nl.sbuf)  # hi + mid + lo == 1 + w exactly in fp32
    nisa.tensor_tensor(dst=g, data1=g3[:, 0, :], data2=g3[:, 1, :], op=nl.add)
    nisa.tensor_tensor(dst=g, data1=g, data2=g3[:, 2, :], op=nl.add)
    if exact:
        row_hbm = nl.ndarray((1, H), dtype=bf16, buffer=nl.private_hbm)
        nisa.dma_copy(dst=row_hbm.reshape((P, C)), src=xs, dge_mode=DGE)
        row = nl.ndarray((1, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=row, src=row_hbm, dge_mode=DGE)
        sq_row = nl.ndarray((1, H), dtype=bf16, buffer=nl.sbuf)
        ss1 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=sq_row, op=nl.square, data=row, reduce_op=nl.add, reduce_res=ss1,
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
        src_ss, K = ss1, 1
    else:
        ss = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=normed, op=nl.square, data=xs, reduce_op=nl.add, reduce_res=ss,
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)  # the squares are discarded (normed is overwritten)
        src_ss, K = ss, P
    ss = src_ss
    ss3 = nl.ndarray((K, 3), dtype=bf16, buffer=nl.sbuf)  # ss as hi + mid + lo bf16 (exact)
    rem = ss
    for i in range(3):
        nisa.tensor_copy(dst=ss3[:, i:i + 1], src=rem)
        if i < 2:
            r_ = nl.ndarray((K, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=r_, data1=rem, data2=ss3[:, i:i + 1], op=nl.subtract)
            rem = r_
    ones = nl.ndarray((K, P), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    pt = nl.ndarray((P, 3), dtype=f32, buffer=nl.psum)  # every partition: the column sums over the K partitions
    nisa.nc_matmul(dst=pt, stationary=ones, moving=ss3)
    tot = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=tot, op=nl.add, data=pt, axis=1, keepdims=True)
    r = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=r, op=nl.rsqrt, data=tot, scale=1.0 / H, bias=NORM_EPS)
    nisa.scalar_tensor_tensor(dst=normed, data=xs, op0=nl.multiply, operand0=r, op1=nl.multiply,
                              operand1=g)  # bf16((h * r) * gamma)
