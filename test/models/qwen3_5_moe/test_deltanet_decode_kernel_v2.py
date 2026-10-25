# SPDX-License-Identifier: Apache-2.0
"""deltanet_decode_kernel_v2 (Stage B on the Vector engine) vs deltanet_decode_kernel (v1, PE) and the torch
reference, in the NKI CPU simulator.

v2 keeps the v1 contract and changes only the recurrence: rows on partitions, each row's state [Dk, Dv] in the
free dimension, one pass per step of the recurrence. Cases: the per-core shapes at LNC-2 (grid 2, Dv 128) and
at LNC-1 with the Dv split (grid 1, Dv 64, norm_external), plus partial batches (N not divisible by the grid,
N < partitions).

Run:
    VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1 pytest test/models/qwen3_5_moe/test_deltanet_decode_kernel_v2.py -v
"""
import os

import pytest
import torch

from test_deltanet_decode_kernel import DV, _inputs, reference

pytestmark = pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1" or os.environ.get("VLLM_NEURON_CPU_MODE") != "1",
    reason="needs the NKI CPU simulator (VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1)",
)


def _run(kernel, grid, ins, norm_external):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    qkv, z, ab, conv_state, rec_state, conv_w, A_log, dt_bias, norm_w = ins
    gate_params = torch.stack([-A_log.float().exp()[0], dt_bias.float()[0]]).reshape(1, 2)
    out = wrap_nki(kernel)[grid](qkv, z, ab, conv_state, rec_state.float(), conv_w, gate_params,
                                 norm_w.reshape(1, -1), norm_external=norm_external)
    return [o.float() for o in out]


def _rel(a, r):
    return ((a.double() - r.double()).abs().max() / r.double().abs().max().clamp_min(1e-30)).item()


@pytest.mark.parametrize(
    "N,dv,grid,norm_external",
    [
        (128, DV, 2, False),  # LNC-2, TP64
        (128, DV // 2, 1, True),  # LNC-1, TP128 Dv split
        (128, DV, 1, False),  # LNC-1 without a split
        (64, DV // 2, 2, True),
        (3, DV // 2, 2, True),  # partial batch: N not divisible by the grid
        (1, DV, 1, False),
    ],
    ids=["lnc2_b128", "lnc1_split_b128", "lnc1_b128", "lnc2_split_b64", "lnc2_split_b3", "lnc1_b1"],
)
def test_v2_matches_v1_and_reference(N, dv, grid, norm_external):
    from vllm_neuron.model.qwen3_5_moe.deltanet_decode import deltanet_decode_kernel, deltanet_decode_kernel_v2

    ins = _inputs(N, DV=dv)
    o_ref, cs_ref, rs_ref = reference(*ins, pre_norm=norm_external)
    v1 = _run(deltanet_decode_kernel, grid, ins, norm_external)
    v2 = _run(deltanet_decode_kernel_v2, grid, ins, norm_external)
    assert len(v2) == len(v1) == (4 if norm_external else 3)
    o1, cs1, rs1 = v1[:3]
    o2, cs2, rs2 = v2[:3]
    # Conv state is a copy: exact. The recurrence is fp32 on both (summation order differs).
    assert torch.equal(cs2, cs_ref.float()) and torch.equal(cs2, cs1)
    assert _rel(rs2, rs_ref.float()) < 1e-6 and _rel(rs2, rs1) < 1e-6
    assert _rel(o2, o_ref.float()) < 1e-3 and _rel(o2, o1) < 1e-4
    if norm_external:
        # sumsq is the one of the kernel's own bf16 o, in the order that _gated_norm uses.
        assert _rel(v2[3], o2.pow(2).sum(-1, keepdim=True)) < 1e-5
        assert _rel(v2[3], v1[3]) < 1e-5
