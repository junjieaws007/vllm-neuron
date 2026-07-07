# SPDX-License-Identifier: Apache-2.0
"""Unit test: delta rule on single Neuron core (compiled) vs CPU."""
import pytest
import torch
import torch.nn as nn
import sys
sys.path.insert(0, "/home/hnchn/private-vllm-neuron")
from vllm_neuron.model.qwen3_5_moe.model_bf16 import _torch_chunk_gated_delta_rule


class DeltaRuleModule(nn.Module):
    def forward(self, query, key, value, g, beta):
        out, _state = _torch_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64)
        return out


@pytest.mark.parametrize("T", [8, 64, 128])
def test_delta_rule_neuron_vs_cpu(T):
    """Compare delta rule on Neuron (compiled) vs CPU."""
    B, H, Dk, Dv = 1, 1, 128, 128
    torch.manual_seed(42)

    query = torch.nn.functional.normalize(torch.randn(B, T, H, Dk, dtype=torch.bfloat16), dim=-1)
    key = torch.nn.functional.normalize(torch.randn(B, T, H, Dk, dtype=torch.bfloat16), dim=-1)
    value = torch.randn(B, T, H, Dv, dtype=torch.bfloat16) * 0.1
    g = -torch.rand(B, T, H, dtype=torch.bfloat16) * 0.5  # negative (decay)
    beta = torch.sigmoid(torch.randn(B, T, H, dtype=torch.bfloat16))

    # CPU reference
    module = DeltaRuleModule().eval()
    with torch.no_grad():
        cpu_out = module(query, key, value, g, beta)

    # Neuron compiled
    neuron_module = torch.compile(
        DeltaRuleModule().eval().to("neuron:0"),
        fullgraph=True, backend="vllm_neuron",
    )
    with torch.no_grad():
        neuron_out = neuron_module(
            query.to("neuron:0"), key.to("neuron:0"), value.to("neuron:0"),
            g.to("neuron:0"), beta.to("neuron:0"),
        ).cpu()

    diff = (neuron_out.float() - cpu_out.float()).abs()
    print(f"\n  T={T}: CPU max={cpu_out.float().abs().max():.6f} Neuron max={neuron_out.float().abs().max():.6f} diff max={diff.max():.6f} mean={diff.mean():.6f}", flush=True)

    assert diff.max() < 1.0, f"Delta rule Neuron vs CPU diff too large: {diff.max():.6f}"


def test_delta_rule_neuron_real_inputs():
    """Compare delta rule on Neuron vs CPU using real model inputs."""
    import os
    inputs_path = "/home/hnchn/debug_tensors/delta_rule_inputs_all_heads.pt"
    if not os.path.exists(inputs_path):
        pytest.skip("Run test_deltanet first to dump real inputs")

    inputs = torch.load(inputs_path)
    query = inputs['query'][:, :, 0:1, :]  # head 0 only
    key = inputs['key'][:, :, 0:1, :]
    value = inputs['value'][:, :, 0:1, :]
    g = inputs['g']
    beta = inputs['beta']
    if g.dim() == 4:
        g = g[:, :, 0:1, :].squeeze(-1)
    else:
        g = g[:, :, 0:1]
    if beta.dim() == 4:
        beta = beta[:, :, 0:1, :].squeeze(-1)
    else:
        beta = beta[:, :, 0:1]

    print(f"\n  Real inputs: query={list(query.shape)} g={list(g.shape)}")

    # CPU reference
    module = DeltaRuleModule().eval()
    with torch.no_grad():
        cpu_out = module(query, key, value, g, beta)

    # Neuron compiled
    neuron_module = torch.compile(
        DeltaRuleModule().eval().to("neuron:0"),
        fullgraph=True, backend="vllm_neuron",
    )
    with torch.no_grad():
        neuron_out = neuron_module(
            query.to("neuron:0"), key.to("neuron:0"), value.to("neuron:0"),
            g.to("neuron:0"), beta.to("neuron:0"),
        ).cpu()

    diff = (neuron_out.float() - cpu_out.float()).abs()
    print(f"  Real inputs: CPU max={cpu_out.float().abs().max():.6f} Neuron max={neuron_out.float().abs().max():.6f} diff max={diff.max():.6f}", flush=True)

    assert diff.max() < 1.0, f"Delta rule Neuron vs CPU diff too large: {diff.max():.6f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
