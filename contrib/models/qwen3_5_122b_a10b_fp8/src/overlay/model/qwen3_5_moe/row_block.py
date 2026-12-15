# SPDX-License-Identifier: Apache-2.0
"""Select one contiguous row block of a tensor at a runtime block index, as one hardware-DGE DMA.

The Qwen3.5 decode attention row groups (Qwen3_5MoeAttention.forward_decode) give each replica group a slice of the
rows. The group index comes from the rank tensor, so the slice offset is a runtime value. A torch index_select with a
runtime index lowers to GpSimd software-DGE gathers (~270 us per attention layer on trn3). This kernel loads the index
into a register and copies the block with one DMA at a register offset, on the hardware DGE.

Inputs: x [G, R, C] (any dtype, HBM), g [1, 1] int32 (block index, 0 <= g < G).
Output: [R, C], rows [g * R, (g + 1) * R) of x viewed as [G * R, C].
"""

import nki
import nki.isa as nisa
import nki.language as nl

HWDGE = nisa.dge_mode.hwdge


@nki.jit
def row_block_kernel(x, g):
    G, R, C = x.shape
    out = nl.ndarray((R, C), dtype=x.dtype, buffer=nl.shared_hbm)
    g_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=g_sb, src=g)
    nisa.dma_copy(dst=out, src=x.ap(pattern=[[C, R], [1, C]], offset=0, scalar_offset=g_sb, indirect_dim=0),
                  dge_mode=HWDGE)
    return out
