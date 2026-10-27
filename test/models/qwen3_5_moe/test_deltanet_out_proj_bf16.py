# SPDX-License-Identifier: Apache-2.0
"""deltanet_decode_kernel_v4 with a bf16 w_out vs the same bf16 values in fp32, on device: the out_proj then runs as a
bf16 matmul, which must give the fp32 matmul's sums (exact products, fp32 PSUM), so the output partial and both caches
are bit-identical. The giga kernel's stacks hold dn_w_out in bf16 (the fp32 parameter holds the bf16 checkpoint values).
TP128 shapes: H 4096, Dv 64, 128 rows with pad slots. Needs trn3: NEURON_PLATFORM_TARGET_OVERRIDE=trn3
NEURON_LOGICAL_NC_CONFIG=1, runtime 2.35.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_deltanet_decode_kernel import DK, KS  # noqa: E402

H, SLOTS, DV = 4096, 160, 64


@pytest.mark.parametrize("N,n_pad", [(128, 2), (8, 1)])
def test_out_proj_bf16_matches_fp32(N, n_pad):
    import neuron_dtypes as dt
    import nki.language as nl

    from vllm_neuron.model.qwen3_5_moe.deltanet_decode import deltanet_decode_kernel_v4

    def b(x):
        return dt.static_cast(x.float().numpy(), nl.bfloat16)

    def f(a):
        return torch.from_numpy(dt.static_cast(np.asarray(a), np.float32))

    g = torch.Generator().manual_seed(5)
    bf = torch.bfloat16
    CD = 2 * DK + DV
    hn = torch.randn(N, H, generator=g).to(bf)
    w_in = (torch.randn(H, CD + DV + 2, generator=g) * H ** -0.5).to(bf)
    w_out = (torch.randn(DV, H, generator=g) * DV ** -0.5).to(bf)  # bf16 values (as the checkpoint's)
    conv_w = (torch.randn(CD, KS, generator=g) * 0.5).to(bf)
    gate_params = torch.tensor([[-2.0, 0.3]])
    norm_w = (1 + 0.1 * torch.randn(1, DV, generator=g)).to(bf)
    conv_cache = (torch.randn(SLOTS, CD, KS - 1, generator=g) * 0.5).to(bf)
    rec_cache = torch.randn(SLOTS, 1, DK, DV, generator=g) * 0.05
    real = torch.randperm(SLOTS, generator=g)[: N - 2 * n_pad]
    pad = torch.full((n_pad,), SLOTS, dtype=torch.long)
    slots = torch.cat([pad, real, pad]).to(torch.int32).reshape(N, 1).numpy()

    outs = []
    for w in (w_out.float().numpy(), b(w_out)):
        o, c, r = deltanet_decode_kernel_v4[1](b(hn), b(w_in), b(conv_cache), rec_cache.numpy().copy(), slots, b(conv_w),
                                               gate_params.numpy(), b(norm_w), w, dv_full=DV)
        outs.append((f(o), f(c), torch.from_numpy(np.asarray(r, dtype=np.float32))))
    (o32, c32, r32), (o16, c16, r16) = outs
    print(f"N={N}: out identical {torch.equal(o32, o16)} (max |diff| {(o32 - o16).abs().max():.3e}, "
          f"|out| {o32.abs().max():.3e}); conv {torch.equal(c32, c16)}, rec {torch.equal(r32, r16)}")
    assert torch.equal(o32, o16) and torch.equal(c32, c16) and torch.equal(r32, r16)
