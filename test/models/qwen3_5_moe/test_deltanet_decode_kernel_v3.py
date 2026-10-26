# SPDX-License-Identifier: Apache-2.0
"""deltanet_decode_kernel_v3 (v2 with the slot-cache gather and scatter in-kernel) vs v2 on explicitly gathered
states, in the NKI CPU simulator.

v3 reads row n's conv and recurrent states from the caches at slots[n] and writes the new states back to the same
slots in place; a pad row (slot S, out of range) reads zeros and is not written. Reference: v2 on the states that
index_select would gather (zeros for pad rows), followed by the index_copy_ that the model does. Same instruction
sequence for the step itself, so o, sumsq and the written states must match bit for bit, and every slot that no
row owns must keep its old contents.
Cases: LNC-1 with the Dv split (Dv 64, norm_external) and without (Dv 128); a full batch of 128 rows with permuted
slots and 2 pad rows at each end; a partial batch.

Run:
    VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1 pytest test/models/qwen3_5_moe/test_deltanet_decode_kernel_v3.py -v
"""
import os

import pytest
import torch

from test_deltanet_decode_kernel import DV, _inputs

pytestmark = pytest.mark.skipif(
    os.environ.get("NKI_SIMULATOR") != "1" or os.environ.get("VLLM_NEURON_CPU_MODE") != "1",
    reason="needs the NKI CPU simulator (VLLM_NEURON_CPU_MODE=1 NKI_SIMULATOR=1)",
)

SLOTS = 160


def _slots(N, n_pad, seed=1):
    """N row slots: 2 * n_pad pad rows (slot SLOTS, out of range) at both ends, the rest distinct permuted slots."""
    g = torch.Generator().manual_seed(seed)
    real = torch.randperm(SLOTS, generator=g)[: N - 2 * n_pad]
    pad = torch.full((n_pad,), SLOTS, dtype=torch.long)
    return torch.cat([pad, real, pad]) if n_pad else real


@pytest.mark.parametrize(
    "N,dv,norm_external,n_pad",
    [(128, DV // 2, True, 2), (128, DV, False, 2), (5, DV // 2, True, 1), (1, DV, False, 0)],
    ids=["lnc1_split_b128_pad", "lnc1_b128_pad", "lnc1_split_b5_pad", "lnc1_b1"],
)
def test_v3_matches_v2_with_gather_scatter(N, dv, norm_external, n_pad):
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from vllm_neuron.model.qwen3_5_moe.deltanet_decode import deltanet_decode_kernel_v2, deltanet_decode_kernel_v3

    qkv, z, ab, conv_state, rec_state, conv_w, A_log, dt_bias, norm_w = _inputs(N, DV=dv)
    gate_params = torch.stack([-A_log.float().exp()[0], dt_bias.float()[0]]).reshape(1, 2)
    g = torch.Generator().manual_seed(2)
    CD, KS1 = conv_state.shape[1], conv_state.shape[2]
    Dk, Dv = rec_state.shape[-2], rec_state.shape[-1]
    conv_cache = (torch.randn(SLOTS, CD, KS1, generator=g) * 0.5).to(conv_state.dtype)
    rec_cache = torch.randn(SLOTS, 1, Dk, Dv, generator=g) * 0.1
    slots = _slots(N, n_pad)
    valid = slots < SLOTS

    # Reference: gather (zeros for pad rows), v2, scatter the valid rows.
    cs_g = torch.zeros(N, CD, KS1, dtype=conv_cache.dtype)
    rs_g = torch.zeros(N, Dk, Dv)
    cs_g[valid] = conv_cache[slots[valid]]
    rs_g[valid] = rec_cache[slots[valid], 0]
    v2 = wrap_nki(deltanet_decode_kernel_v2)[1](qkv, z, ab, cs_g, rs_g, conv_w, gate_params, norm_w.reshape(1, -1),
                                                norm_external=norm_external)
    conv_ref, rec_ref = conv_cache.clone(), rec_cache.clone()
    conv_ref[slots[valid]] = v2[1][valid].to(conv_ref.dtype)
    rec_ref[slots[valid], 0] = v2[2][valid].float()

    v3 = wrap_nki(deltanet_decode_kernel_v3)[1](qkv, z, ab, conv_cache.clone(), rec_cache.clone(),
                                                slots.to(torch.int32).reshape(N, 1), conv_w, gate_params,
                                                norm_w.reshape(1, -1), norm_external=norm_external)
    assert len(v3) == (4 if norm_external else 3)
    assert torch.equal(v3[0].float(), v2[0].float()), "o"
    if norm_external:
        assert torch.equal(v3[3].float(), v2[3].float()), "sumsq"
    assert torch.equal(v3[1], conv_ref), "conv cache (written slots = v2's states, others unchanged)"
    assert torch.equal(v3[2], rec_ref), "recurrent cache (written slots = v2's states, others unchanged)"
