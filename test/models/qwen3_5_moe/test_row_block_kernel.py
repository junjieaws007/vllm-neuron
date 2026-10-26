# SPDX-License-Identifier: Apache-2.0
"""row_block_kernel (one contiguous row block at a runtime block index) vs torch indexing, in the NKI CPU simulator.

The attention row groups select each group's rows of X, positions, cos, sin and the block table with it.

Run:
    VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1 pytest test/models/qwen3_5_moe/test_row_block_kernel.py -v
"""
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1" or os.environ.get("VLLM_NEURON_CPU_MODE") != "1",
    reason="needs the NKI CPU simulator (VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1)",
)


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((4, 32, 4096), torch.bfloat16),  # X rows of one group (S_decode 1)
        ((4, 32, 64), torch.float32),  # cos / sin
        ((4, 32, 2), torch.int32),  # block table
        ((4, 32, 1), torch.int64),  # positions
    ],
    ids=["x_bf16", "rope_fp32", "block_table_i32", "positions_i64"],
)
def test_row_block_matches_indexing(shape, dtype):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.model.qwen3_5_moe.row_block import row_block_kernel

    torch.manual_seed(42)
    x = (torch.randn(shape) * 100).to(dtype)
    for g in range(shape[0]):
        out = wrap_nki(row_block_kernel)[1](x, torch.tensor([[g]], dtype=torch.int32))
        assert torch.equal(out, x[g]), g
