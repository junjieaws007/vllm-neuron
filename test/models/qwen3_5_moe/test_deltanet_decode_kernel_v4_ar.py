# SPDX-License-Identifier: Apache-2.0
"""deltanet_decode_kernel_v4 with a split value head (dv_full = 2 Dv): the gated norm's sum-of-squares all-reduce over
each pair of ranks in-kernel (mesh = the v_split_group cells), on the LNC1 ranks.

Each rank r holds half of value head r // 2 (its own w_in, so the two halves differ) and runs, in one graph:
  v4 with the pair mesh -> out [N, H] fp32;
  deltanet_decode_kernel_v3(norm_external=True) on the host projections of the same w_in (copies of the caches) ->
  the un-normed o and its local sum of squares.
Host reference per rank: Qwen3_5MoeGatedDeltaNet._gated_norm's ops on o with the pair's summed sum of squares, then
fp32 out_proj. Check: v4 out equals it (fp32 out_proj of a bf16 o; tolerance as the single-rank v4 test).
The kernels run through MPExecutor (one process per rank, torch.compile with the vLLM-Neuron backend).
Needs trn3: NEURON_PLATFORM_TARGET_OVERRIDE=trn3 NEURON_LOGICAL_NC_CONFIG=1 NEURON_RT_VIRTUAL_CORE_SIZE=1, runtime 2.35.
V4_AR_WORLD sets the rank count (default 128, even).
"""
import os
from functools import partial

import torch

WORLD = int(os.environ.get("V4_AR_WORLD", "128"))
N, H, DK, DV, KS, SLOTS = 128, 4096, 128, 64, 4, 160
CD = 2 * DK + DV
EPS = 1e-6


def _shared():
    g = torch.Generator().manual_seed(21)
    bf = torch.bfloat16
    slots = torch.randperm(SLOTS, generator=g)[:N].to(torch.int32).reshape(N, 1)
    slots[0, 0] = slots[-1, 0] = SLOTS  # pad rows
    return dict(
        conv_cache=(torch.randn(SLOTS, CD, KS - 1, generator=g) * 0.5).to(bf),
        rec_cache=torch.randn(SLOTS, 1, DK, DV, generator=g) * 0.05,
        slots=slots,
        conv_w=(torch.randn(CD, KS, generator=g) * 0.5).to(bf),
        gate_params=torch.tensor([[-2.0, 0.3]]),
        norm_w=(1 + 0.1 * torch.randn(1, DV, generator=g)).to(bf),
        w_out=torch.randn(DV, H, generator=g) * DV ** -0.5,
    ), (torch.randn(N, H, generator=g)).to(bf)


class _Pair(torch.nn.Module):
    def __init__(self, t):
        super().__init__()
        for k, v in t.items():
            self.register_buffer(k, v, persistent=False)
        self.register_buffer("conv_ref", t["conv_cache"].clone(), persistent=False)
        self.register_buffer("rec_ref", t["rec_cache"].clone(), persistent=False)
        self.mesh = tuple((i, i + 1) for i in range(0, WORLD, 2))

    def forward(self, hn, w_in, qkv, z, ab):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.model.qwen3_5_moe.deltanet_decode import deltanet_decode_kernel_v3, deltanet_decode_kernel_v4

        out, _, _ = wrap_nki(deltanet_decode_kernel_v4)[1](
            hn, w_in, self.conv_cache, self.rec_cache, self.slots, self.conv_w, self.gate_params, self.norm_w,
            self.w_out, dv_full=2 * DV, mesh=self.mesh)
        o, _, _, sumsq = wrap_nki(deltanet_decode_kernel_v3)[1](
            qkv, z, ab, self.conv_ref, self.rec_ref, self.slots, self.conv_w, self.gate_params, self.norm_w,
            norm_external=True)
        return out, o, sumsq


def _load(t):
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(_Pair(t).to("neuron:0"), fullgraph=True, backend=get_compile_backend_name())


def test_v4_split_head_pair_all_reduce():
    from vllm_neuron.utils.executor import MPExecutor

    t, hn = _shared()
    bf = torch.bfloat16
    inputs, zs = [], []
    for r in range(WORLD):
        g = torch.Generator().manual_seed(100 + r)
        w_in = (torch.randn(H, CD + DV + 2, generator=g) * H ** -0.5).to(bf)
        proj = (hn.float() @ w_in.float()).to(bf)  # nn.Linear numerics (fp32 accumulation)
        qkv, z = proj[:, :CD].contiguous(), proj[:, CD:CD + DV].contiguous()
        ab = torch.stack([proj[:, CD + DV + 1], proj[:, CD + DV]], dim=1).contiguous()
        inputs.append((hn, w_in, qkv, z, ab))
        zs.append(z)
    ex = MPExecutor(world_size=WORLD, model_load=partial(_load, t), device="neuron:0")
    try:
        ex.dispatch_per_rank(inputs)
        outs = ex.collect(timeout=3600)
    finally:
        ex.shutdown()
    worst_rel, worst_cos = 0.0, 1.0
    for r, (out, o, sumsq) in enumerate(outs):
        ss = sumsq.float() + outs[r ^ 1][2].float()  # the pair's sum of squares
        hs = o.float() * torch.rsqrt(ss / (2 * DV) + EPS)  # _gated_norm with the all-reduced sum of squares
        hs = t["norm_w"] * hs.to(bf)
        ob = (hs.float() * torch.nn.functional.silu(zs[r].float())).to(bf)
        ref = ob.float() @ t["w_out"]
        rel = ((out.float() - ref).abs().max() / ref.abs().max()).item()
        cos = torch.nn.functional.cosine_similarity(out.double().flatten(), ref.double().flatten(), dim=0).item()
        worst_rel, worst_cos = max(worst_rel, rel), min(worst_cos, cos)
    print(f"WORLD={WORLD}: worst rel {worst_rel:.3e}, worst cos {worst_cos:.8f}")
    assert worst_cos > 0.99999 and worst_rel < 2e-2
