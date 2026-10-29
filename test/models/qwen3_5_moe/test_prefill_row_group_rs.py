# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUP_RS (CPU), step 0 of the L1 prefill row groups: the split prefill attention
(PREFILL_ATTN_SPLIT) reduce-scatters its row group's o_proj partial [T / G, H] over the group's attn_tp_size consecutive
ranks instead of the world reduce-scatter of the zero-padded [T, H] (_place_row_group). Every rank gets the same rows of
the same sum both ways (the sequence-parallel residual layout is group-major: rank r holds rows r * T / TP, which lie in
block r // attn_tp_size). The process group is the attn_tp_size consecutive ranks. Off by default. The in-model check
is a device A/B + CPU score (the reduce runs over 32 ranks instead of 128).

Run:
    pytest test/models/qwen3_5_moe/test_prefill_row_group_rs.py -v
"""
import pytest
import torch

import vllm_neuron.envs as envs
from vllm_neuron.model.qwen3_5_moe import model_bf16
from vllm_neuron.model.qwen3_5_moe.model_bf16 import _place_row_group

FLAG = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUP_RS"


@pytest.mark.parametrize("TP,A,rows_per_rank", [(8, 2, 3), (128, 32, 2), (16, 4, 1)])
def test_group_rs_gives_every_rank_its_world_rs_rows(TP, A, rows_per_rank):
    """World RS of each rank's zero-padded partial vs the group RS of its group's partials: same rows per rank."""
    G, H = TP // A, 5
    T = TP * rows_per_rank
    g = torch.Generator().manual_seed(TP + A)
    partials = [torch.randn(T // G, H, generator=g) for _ in range(TP)]  # rank r: its o_proj partial of block r // A
    world = sum(_place_row_group(partials[r], torch.tensor([r // A]), G) for r in range(TP))
    for r in range(TP):
        grp = r // A
        group_sum = sum(partials[grp * A + j] for j in range(A))
        j = r % A
        mine_group = group_sum[j * rows_per_rank:(j + 1) * rows_per_rank]
        mine_world = world[r * rows_per_rank:(r + 1) * rows_per_rank]
        torch.testing.assert_close(mine_group, mine_world, rtol=1e-6, atol=1e-6)


def test_row_group_is_consecutive_ranks(monkeypatch):
    seen = {}

    def fake_init(groups, local_rank, backend, **kw):
        seen.update(groups=groups, backend=backend, **kw)
        return "group"

    import vllm_neuron.parallel.neuron_parallel_state as nps
    monkeypatch.setattr(nps, "init_model_parallel_group", fake_init)
    monkeypatch.setattr(model_bf16, "_PREFILL_ROW_GROUPS", {})

    class _TP:
        world_size = 128
        ranks = list(range(128))
        local_rank = 0

    assert model_bf16._get_prefill_row_group(_TP(), 32) == "group"
    assert seen["groups"] == [list(range(g * 32, g * 32 + 32)) for g in range(4)]
    assert seen["group_name"] == "qwen35_prefill_row_group"
    model_bf16._get_prefill_row_group(_TP(), 32)  # cached: one group per (world, size)
    assert len(model_bf16._PREFILL_ROW_GROUPS) == 1


def test_flag_off_by_default(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUP_RS is False
    monkeypatch.setenv(FLAG, "1")
    assert envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUP_RS is True
