# SPDX-License-Identifier: Apache-2.0
"""rms_norm_prefill_kernel vs Qwen3_5MoeRMSNorm (the model's torch norm, HF's ops) on prefill rows: the kernel sums the
squares in another order, so a few elements may differ by one bf16 ulp; every element is within one ulp of the fp64
norm. T 2176 (17 full tiles), 200 (a partial tile). Needs trn3: NEURON_PLATFORM_TARGET_OVERRIDE=trn3
NEURON_LOGICAL_NC_CONFIG=1, runtime 2.35.
"""
import numpy as np
import pytest
import torch

H = 4096


@pytest.mark.parametrize("T", [2176, 200])
def test_prefill_norm_matches_the_torch_norm(T):
    import neuron_dtypes as dt
    import nki.language as nl

    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeRMSNorm
    from vllm_neuron.model.qwen3_5_moe.moe_block_common import split_gamma_bf16x3
    from vllm_neuron.model.qwen3_5_moe.prefill_norm_kernel import rms_norm_prefill_kernel

    g = torch.Generator().manual_seed(T)
    x = (torch.randn(T, H, generator=g) * 3.0).to(torch.bfloat16)
    x[0, :64] = 0.0
    x[1, 5] = 900.0  # an outlier
    norm = Qwen3_5MoeRMSNorm(H, eps=1e-6, dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_((0.05 * torch.randn(H, generator=g)).to(torch.bfloat16))
        ref = norm(x)
    g3 = split_gamma_bf16x3(1.0 + norm.weight.detach().float())
    out = rms_norm_prefill_kernel[1](dt.static_cast(x.float().numpy(), nl.bfloat16),
                                     dt.static_cast(g3.float().numpy(), nl.bfloat16))
    out = torch.from_numpy(dt.static_cast(np.asarray(out), np.float32)).to(torch.bfloat16)
    xf = x.double()
    exact = (1.0 + norm.weight.detach().double()) * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
    ulp = (exact.abs() * 2.0 ** -7).clamp(min=2.0 ** -126)
    diff = out.view(torch.int16) != ref.view(torch.int16)
    print(f"T={T}: {int(diff.sum())} of {diff.numel()} elements differ from the torch norm")
    assert ((out.double() - exact).abs() <= ulp).all()
    assert diff.float().mean() < 0.01
