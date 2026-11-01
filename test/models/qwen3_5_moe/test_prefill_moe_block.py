# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK (CPU): the prefill MoE block size. Default 256; at 512 the block mapping
the model builds (NF.build_blockwise_mapping, as forward_prefill calls it) still covers every routed (token, local expert)
pair exactly once, so a blockwise MoE over it equals the per-token MoE, as at 256.

Run:
    pytest test/models/qwen3_5_moe/test_prefill_moe_block.py -v
"""
import math

import pytest
import torch

import vllm_neuron.functional as NF
from vllm_neuron import envs

FLAG = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK"
T, H, I, E, K = 1536, 32, 16, 4, 10  # rows, hidden, intermediate, local experts, top-k of the full router


class _Group:  # the one-rank group forward_prefill passes (ep_tp_group); the torch flow reads only the rank tensor
    rank_in_group_tensor = torch.tensor([0], dtype=torch.int32)


def test_block_flag(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK == 256
    monkeypatch.setenv(FLAG, "512")
    assert envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK == 512


def _local_affinities(seed=0):
    """[T, E] local-expert affinities as get_local_expert_affinities gives them: top-10 of 512 experts, renormalized,
    the columns of this rank's 4 experts (most rows route to none of them, some to 2+), skewed like a hot expert."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(T, 512, generator=g)
    logits[:, 1] += 2.5  # a generalist expert on this rank
    w, idx = torch.topk(torch.softmax(logits, -1), K, dim=-1)
    full = torch.zeros(T, 512).scatter(1, idx, w / w.sum(-1, keepdim=True))
    return full[:, :E].contiguous()


def _blockwise(x, aff, gate_up, down, block):
    eam, tpti, bte, cond = NF.build_blockwise_mapping(expert_affinities=aff, num_local_experts=E, num_experts_per_token=K,
                                                      block_size=block, moe_group=_Group(), tp_degree=1)
    n = bte.shape[0]
    assert tpti.shape[0] == n * block and n == math.ceil((T * E - (E - 1)) / block) + E - 1
    out, seen = torch.zeros(T, H), torch.zeros(T, E)
    for b in range(n):
        tok = tpti[b * block:(b + 1) * block].long()
        tok = tok[tok >= 0]
        if not bool(cond[b]):
            assert tok.numel() == 0
            continue
        e = int(bte[b])
        gu = x[tok] @ gate_up[e]  # [n, 2I]
        y = (torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]) @ down[e]
        out.index_add_(0, tok, y * eam.view(T, E)[tok, e:e + 1])
        seen[tok, e] += 1
    return out, seen


@pytest.mark.parametrize("block", [256, 512])
def test_mapping_covers_each_pair_once(block):
    g = torch.Generator().manual_seed(1)
    aff = _local_affinities()
    x = torch.randn(T, H, generator=g)
    gate_up, down = torch.randn(E, H, 2 * I, generator=g) * 0.1, torch.randn(E, I, H, generator=g) * 0.1
    out, seen = _blockwise(x, aff, gate_up, down, block)
    assert torch.equal(seen, (aff != 0).float())  # every routed (token, expert) pair once, nothing else
    ref = torch.zeros(T, H)
    for e in range(E):
        gu = x @ gate_up[e]
        ref += ((torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]) @ down[e]) * aff[:, e:e + 1]
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
