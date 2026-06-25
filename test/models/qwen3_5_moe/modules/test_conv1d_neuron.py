# SPDX-License-Identifier: Apache-2.0
"""Unit test: conv1d on Neuron vs CPU."""
import pytest
import torch
import torch.nn as nn
import sys
sys.path.insert(0, "/home/hnchn/private-vllm-neuron")
from vllm_neuron.model.qwen3_5_moe.model_bf16 import _torch_causal_conv1d


class Conv1dModule(nn.Module):
    def __init__(self, channels, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(channels, kernel_size, dtype=torch.bfloat16) * 0.1)

    def forward(self, x):
        return _torch_causal_conv1d(x, self.weight, x.shape[-1])


@pytest.mark.parametrize("T", [8, 64])
def test_conv1d_neuron_vs_cpu(T):
    """Compare conv1d on Neuron (compiled) vs CPU."""
    channels = 384  # same as per-rank QKV dim
    kernel_size = 4
    torch.manual_seed(42)

    module = Conv1dModule(channels, kernel_size).eval()
    x = torch.randn(1, channels, T, dtype=torch.bfloat16)

    with torch.no_grad():
        cpu_out = module(x)

    neuron_module = torch.compile(
        Conv1dModule(channels, kernel_size).eval().to("neuron:0"),
        fullgraph=True, backend="vllm_neuron",
    )
    # Copy same weights
    neuron_module._orig_mod.weight.data.copy_(module.weight.data)

    with torch.no_grad():
        neuron_out = neuron_module(x.to("neuron:0")).cpu()

    diff = (neuron_out.float() - cpu_out.float()).abs()
    print(f"\n  Conv1d T={T}: CPU max={cpu_out.float().abs().max():.6f} Neuron max={neuron_out.float().abs().max():.6f} diff max={diff.max():.6f} mean={diff.mean():.6f}", flush=True)

    assert diff.max() < 0.1, f"Conv1d Neuron vs CPU diff too large: {diff.max():.6f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
