# SPDX-License-Identifier: Apache-2.0
"""The row-group prefill's 32-rank sub-group collectives on the 128 LNC1 ranks, through the model's own group
(model_bf16._get_prefill_row_group: the group linear_attn_rg all-gathers its rows over and the split attention and the
row-group DeltaNet reduce-scatter their partials over): all_gather of bf16 [R, H] rows and reduce_scatter of bf16
[32 R, H] partials (prefill_ar_input rounds prefill partials to bf16), at R rows per rank (ROWS, default 64,128,256:
b128 x 64 short prompts, pb8 x 2048, larger). Check: the all-gather bit-exact against the members' inputs in member
order; the reduce-scatter against the CPU sum of the 32 members' blocks (within bf16 rounding of a 32-term sum).
Needs trn2 at LNC1: NEURON_LOGICAL_NC_CONFIG=1 NEURON_RT_VIRTUAL_CORE_SIZE=1 NEURON_RT_NUM_CORES=128.
"""
import os

import pytest
import torch

WORLD, GS, H = 128, 32, 4096
ROWS = [int(r) for r in os.environ.get("ROWS", "64,128,256").split(",")]


class _Coll(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from vllm_neuron.model.qwen3_5_moe import model_bf16

        self.group = model_bf16._get_prefill_row_group(model_bf16.get_tp_group(), GS)

    def forward(self, x, y):
        return self.group.all_gather(x, dim=0), self.group.reduce_scatter(y, dim=0)


def _model_load():
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(_Coll().to("neuron:0"), fullgraph=True, backend=get_compile_backend_name())


def _inputs(R):
    xs, ys = [], []
    for r in range(WORLD):
        g_ = torch.Generator().manual_seed(1000 + r)
        xs.append(torch.randn(R, H, generator=g_).to(torch.bfloat16))
        ys.append(torch.randn(GS * R, H, generator=g_).to(torch.bfloat16))
    return xs, ys


@pytest.mark.parametrize("R", ROWS)
def test_row_group_all_gather_and_reduce_scatter(R):
    from vllm_neuron.utils.executor import MPExecutor

    xs, ys = _inputs(R)
    ex = MPExecutor(world_size=WORLD, model_load=_model_load, device="neuron:0")
    try:
        ex.dispatch_per_rank([(xs[r], ys[r]) for r in range(WORLD)])
        outs = ex.collect(timeout=3600)
    finally:
        ex.shutdown()
    bad_ag, bad_rs, worst = [], [], 0.0
    for r, (ag, rs) in enumerate(outs):
        g, j = r // GS, r % GS
        members = range(g * GS, (g + 1) * GS)
        want_ag = torch.cat([xs[m] for m in members], dim=0)
        if not torch.equal(ag.cpu(), want_ag):
            bad_ag.append(r)
        want_rs = sum(ys[m][j * R:(j + 1) * R].float() for m in members)
        err = (rs.cpu().float() - want_rs).abs().max().item() / want_rs.abs().max().item()
        worst = max(worst, err)
        if err > 2e-2:
            bad_rs.append(r)
    print(f"R={R}: all_gather bit-exact on {WORLD - len(bad_ag)} of {WORLD} ranks (bad {bad_ag[:16]}); reduce_scatter "
          f"max rel err {worst:.2e}, bad {bad_rs[:16]}", flush=True)
    assert not bad_ag and not bad_rs
