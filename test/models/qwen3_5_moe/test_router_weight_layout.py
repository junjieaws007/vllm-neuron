# SPDX-License-Identifier: Apache-2.0
"""Router weight layout of the Qwen3.5 MoE (CPU).

Qwen3_5MoeExperts stores the router weight as [H, E], the layout that NF.moe_block_tkg and the
prefill router take. router_weight_loader transposes the checkpoint tensor [E, H] once at load
time, so the forward does not transpose it in every step.

Run:
    pytest test/models/qwen3_5_moe/test_router_weight_layout.py -v
"""
import pytest
import torch

from vllm_neuron.model.qwen3_5_moe.model_bf16 import router_weight_loader


@pytest.mark.parametrize("ckpt_hidden,hidden", [(64, 64), (60, 64)], ids=["no_pad", "pad"])
def test_router_weight_loader_gives_the_transposed_padded_weight(ckpt_hidden, hidden):
    torch.manual_seed(42)
    experts = 16
    ckpt = torch.randn(experts, ckpt_hidden).to(torch.bfloat16)  # checkpoint layout [E, H]

    loaded = router_weight_loader(hidden).load([ckpt], rank=0)

    assert loaded.shape == (hidden, experts)
    assert loaded.is_contiguous()
    assert torch.equal(loaded[:ckpt_hidden], ckpt.T)
    assert torch.count_nonzero(loaded[ckpt_hidden:]) == 0


def test_router_logits_are_unchanged():
    """x @ W_[H,E] equals the earlier x @ W_[E,H].T."""
    torch.manual_seed(42)
    ckpt = torch.randn(16, 64).to(torch.bfloat16)
    x = torch.randn(8, 64).to(torch.bfloat16)
    loaded = router_weight_loader(64).load([ckpt], rank=0)
    assert torch.equal(x @ loaded, x @ ckpt.T)
