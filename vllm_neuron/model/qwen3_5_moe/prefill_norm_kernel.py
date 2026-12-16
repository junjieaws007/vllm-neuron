# SPDX-License-Identifier: Apache-2.0
"""Qwen3_5MoeRMSNorm over prefill rows as an NKI kernel. XLA lowers the norm's mean over the hidden dim of a [T, H]
activation to full-activation PE transposes (~26 ms of a 2176-token trn3 prefill); here each 128-row tile holds its rows
on the partitions and reduces along the free axis (rms_norm_rows, the giga kernel's norm)."""
import nki
import nki.isa as nisa
import nki.language as nl

from .moe_block_common import DGE, rms_norm_rows

P_ROWS = 128


@nki.jit
def rms_norm_prefill_kernel(x, gamma3):
    """x [T, H] bf16 (HBM), gamma3 [3, H] bf16 (split_gamma_bf16x3(1 + weight)) -> [T, H] bf16:
    bf16((1 + w) * (x * rsqrt(mean(x^2) + eps))), per tile of up to 128 rows. LNC 2: the row tiles are split over the
    2 programs."""
    T, H = x.shape
    bf16 = nl.bfloat16
    out = nl.ndarray((T, H), dtype=bf16, buffer=nl.shared_hbm)
    # LNC 2 (grid 2): program p takes the row tiles i with i % 2 == p
    n_prog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    for t0 in range(pid * P_ROWS, T, n_prog * P_ROWS):
        n = min(P_ROWS, T - t0)
        xb = nl.ndarray((n, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xb, src=x[t0:t0 + n, :], dge_mode=DGE)
        nb = nl.ndarray((n, H), dtype=bf16, buffer=nl.sbuf)
        rms_norm_rows(xb, gamma3, nb)
        nisa.dma_copy(dst=out[t0:t0 + n, :], src=nb, dge_mode=DGE)
    return out
