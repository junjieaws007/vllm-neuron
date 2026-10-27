# SPDX-License-Identifier: Apache-2.0
"""qwen35_dn_layer_kernel_bf16 (one DeltaNet decoder layer as one kernel with the bf16 MoE block, in-kernel
all-reduces; trn2) on the LNC-1 ranks vs the layer composed from its parts with the all-reduces done on the host.
The bf16 twin of test_dn_layer_kernel.py.

The ranks hold different out_proj weights (w_out scaled per rank) and different local experts (4r..4r+3 of 512, as
at EP128), so the partials differ. Modes:
  mixer_only: zero MoE down weights, so y = h1 = x + bf16(mix). Reference: the v4 mixer partials of the host-normed
    input (deltanet_decode_kernel_v4 without a mesh, on copies of the caches), summed on the host.
  moe_only: zero w_out, so h1 = x. Reference: bf16_moe_block_kernel's partials on x, summed on the host.
  full: both halves. The kernel also runs with zero MoE down weights in the same graph (on copies of the caches), which
    gives its own h1 exactly. Reference: h1 + bf16(sum of the MoE kernel's partials on that h1).
  moe_ar: bf16_moe_block_kernel with the mesh of all ranks equals the host sum of its partials.
Check: every rank's y equals the reference (bf16; fp32 sums in another order) and the ranks agree.
The kernels run through MPExecutor (one process per rank, torch.compile with the vLLM-Neuron backend).
Needs trn2 at LNC-1: NEURON_LOGICAL_NC_CONFIG=1 NEURON_RT_VIRTUAL_CORE_SIZE=1 NEURON_RT_NUM_CORES=128.
DN_LAYER_WORLD sets the rank count (default 128).
"""
import os
from functools import partial

import pytest
import torch

WORLD = int(os.environ.get("DN_LAYER_WORLD", "128"))
T, H, I, E, E_L, IS, TOP_K = 128, 4096, 512, 512, 4, 8, 10
DK, DV, KS, SLOTS = 128, 64, 4, 160  # the TP128 shapes: one k head, half a v head (no split all-reduce: dv_full = DV)
bf = torch.bfloat16


def _moe_tensors():
    from vllm_neuron.model.qwen3_5_moe.moe_block_common import split_gamma_bf16x3

    g = torch.Generator().manual_seed(42)
    x = torch.randn(T, H, generator=g).to(bf)
    w_norm = (torch.randn(H, generator=g) * 0.1).to(bf)
    return x, dict(
        gamma3=split_gamma_bf16x3(1.0 + w_norm.float()),
        router_w=(torch.randn(H, E, generator=g) * 0.05).to(bf),
        wgu=(torch.randn(E_L, H, 2 * I, generator=g) * H ** -0.5).to(bf),
        wd=(torch.randn(E_L, I, H, generator=g) * I ** -0.5).to(bf),
        sh_gu=(torch.randn(H, 2 * IS, generator=g) * H ** -0.5).to(bf),
        sh_d=(torch.randn(IS, H, generator=g) * IS ** -0.5).to(bf),
        sh_g=(torch.randn(H, 1, generator=g) * H ** -0.5).to(bf),
    )


def _dn_tensors():
    from vllm_neuron.model.qwen3_5_moe.moe_block_common import split_gamma_bf16x3

    g = torch.Generator().manual_seed(11)
    CD = 2 * DK + DV
    slots = torch.randperm(SLOTS, generator=g)[:T].to(torch.int32).reshape(T, 1)
    slots[0, 0] = slots[-1, 0] = SLOTS  # pad rows
    return dict(
        in_gamma3=split_gamma_bf16x3(1.0 + (torch.randn(H, generator=g) * 0.1).to(bf).float()),
        w_in=(torch.randn(H, CD + DV + 2, generator=g) * H ** -0.5).to(bf),
        conv_cache=(torch.randn(SLOTS, CD, KS - 1, generator=g) * 0.5).to(bf),
        rec_cache=torch.randn(SLOTS, 1, DK, DV, generator=g) * 0.05,
        slots=slots,
        conv_w=(torch.randn(CD, KS, generator=g) * 0.5).to(bf),
        gate_params=torch.tensor([[-2.0, 0.3]]),
        norm_w=(1 + 0.1 * torch.randn(1, DV, generator=g)).to(bf),
    ), (torch.randn(DV, H, generator=g) * DV ** -0.5)


def _rmsnorm(x, w):
    # Qwen3_5MoeRMSNorm: fp32 inside, (1 + w) scale, bf16 out
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w.float())).to(bf)


class _Layer(torch.nn.Module):
    def __init__(self, dn, moe):
        super().__init__()
        for k, v in {**dn, **moe}.items():
            self.register_buffer(k, v, persistent=False)
        for k in ("conv", "rec"):
            self.register_buffer(f"{k}_ref", dn[f"{k}_cache"].clone(), persistent=False)
            self.register_buffer(f"{k}_h1", dn[f"{k}_cache"].clone(), persistent=False)
            self.register_buffer(f"{k}_st", dn[f"{k}_cache"].clone(), persistent=False)
            self.register_buffer(f"{k}_bf", dn[f"{k}_cache"].clone(), persistent=False)
        # GK stacks: [2, ...] with the real tensor in row 1 and zeros in row 0, built on the host (as at load). The
        # routed experts stay per layer, as the bf16 model passes them.
        for k, v in {**dn, **moe}.items():
            if k not in ("wgu", "wd"):
                self.register_buffer(f"st_{k}", torch.stack([torch.zeros_like(v), v]), persistent=False)
        self.register_buffer("wd0", torch.zeros_like(moe["wd"]), persistent=False)
        self.register_buffer("sh_d0", torch.zeros_like(moe["sh_d"]), persistent=False)
        self.mesh = (tuple(range(WORLD)),)

    def forward(self, x, hn, local_ids, w_out):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.model.qwen3_5_moe.deltanet_decode import deltanet_decode_kernel_v4
        from vllm_neuron.model.qwen3_5_moe.dn_layer_kernel import qwen35_dn_layer_kernel_bf16

        dn = (self.in_gamma3, self.w_in)
        y, _, _ = wrap_nki(qwen35_dn_layer_kernel_bf16)[1](
            x, *dn, self.conv_cache, self.rec_cache, self.slots, self.conv_w, self.gate_params, self.norm_w, w_out,
            self.gamma3, self.router_w, local_ids, self.wgu, self.wd, self.sh_gu, self.sh_d, self.sh_g, dv_full=DV,
            tp_mesh=self.mesh, top_k=TOP_K)
        part, _, _ = wrap_nki(deltanet_decode_kernel_v4)[1](
            hn, self.w_in, self.conv_ref, self.rec_ref, self.slots, self.conv_w, self.gate_params, self.norm_w, w_out,
            dv_full=DV)
        h1, _, _ = wrap_nki(qwen35_dn_layer_kernel_bf16)[1](  # zero MoE output: the kernel's own h1
            x, *dn, self.conv_h1, self.rec_h1, self.slots, self.conv_w, self.gate_params, self.norm_w, w_out,
            self.gamma3, self.router_w, local_ids, self.wgu, self.wd0, self.sh_gu, self.sh_d0, self.sh_g, dv_full=DV,
            tp_mesh=self.mesh, top_k=TOP_K)
        # GK stacks: the same weights in row 1 of [2, ...] stacks, li = lt = 1 (w_out is per rank: an input)
        w_out_st = torch.cat([torch.zeros_like(w_out).unsqueeze(0), w_out.unsqueeze(0)])
        y_st, _, _ = wrap_nki(qwen35_dn_layer_kernel_bf16)[1](
            x, self.st_in_gamma3, self.st_w_in, self.conv_st, self.rec_st, self.slots, self.st_conv_w,
            self.st_gate_params, self.st_norm_w, w_out_st, self.st_gamma3, self.st_router_w, local_ids, self.wgu,
            self.wd, self.st_sh_gu, self.st_sh_d, self.st_sh_g, dv_full=DV, tp_mesh=self.mesh, top_k=TOP_K, li=1, lt=1)
        # bf16 all-reduces (VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16)
        y_bf, _, _ = wrap_nki(qwen35_dn_layer_kernel_bf16)[1](
            x, *dn, self.conv_bf, self.rec_bf, self.slots, self.conv_w, self.gate_params, self.norm_w, w_out,
            self.gamma3, self.router_w, local_ids, self.wgu, self.wd, self.sh_gu, self.sh_d, self.sh_g, dv_full=DV,
            tp_mesh=self.mesh, top_k=TOP_K, ar_bf16=True)
        return y, part, h1, y_st, y_bf


class _Moe(torch.nn.Module):
    def __init__(self, moe):
        super().__init__()
        for k, v in moe.items():
            self.register_buffer(k, v, persistent=False)
        self.mesh = (tuple(range(WORLD)),)

    def forward(self, h1, local_ids):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.model.qwen3_5_moe.bf16_moe_block import bf16_moe_block_kernel

        args = (h1, self.gamma3, self.router_w, local_ids, self.wgu, self.wd, self.sh_gu, self.sh_d, self.sh_g)
        part, _ = wrap_nki(bf16_moe_block_kernel)[1](*args, top_k=TOP_K)
        red, _ = wrap_nki(bf16_moe_block_kernel)[1](*args, top_k=TOP_K, mesh=self.mesh)
        return part, red


def _compile(module):
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(module.to("neuron:0"), fullgraph=True, backend=get_compile_backend_name())


def _load_layer(dn, moe):
    return _compile(_Layer(dn, moe))


def _load_moe(moe):
    return _compile(_Moe(moe))


def _run(model_load, inputs):
    from vllm_neuron.utils.executor import MPExecutor

    ex = MPExecutor(world_size=WORLD, model_load=model_load, device="neuron:0")
    try:
        ex.dispatch_per_rank(inputs)
        return ex.collect(timeout=3600)
    finally:
        ex.shutdown()


def _local_ids():
    return [(torch.arange(E_L, dtype=torch.float32) + r * E_L).reshape(1, E_L) for r in range(WORLD)]


def test_bf16_moe_block_in_kernel_all_reduce():
    """moe_ar: the in-kernel MoE all-reduce equals the host sum of the ranks' partials."""
    x, moe = _moe_tensors()
    outs = _run(partial(_load_moe, moe), [(x, lid) for lid in _local_ids()])
    ref = torch.stack([o[0].double() for o in outs]).sum(0)
    worst = max((o[1].double() - ref).abs().max().item() / ref.abs().max().item() for o in outs)
    spread = max((o[1] - outs[0][1]).abs().max().item() for o in outs)
    print(f"WORLD={WORLD} moe_ar: worst rel |red - sum(parts)| {worst:.3e}, rank spread {spread:.3e}")
    assert spread == 0.0 and worst < 1e-5


@pytest.mark.parametrize("mode", ["full", "mixer_only", "moe_only"])
def test_dn_layer_kernel_bf16_matches_the_composed_layer(mode):
    """full: both halves. mixer_only: zero MoE down weights (y = h1). moe_only: zero w_out (h1 = x)."""
    x, moe = _moe_tensors()
    dn, w_out0 = _dn_tensors()
    w_out0 = w_out0 / WORLD  # the sum over the ranks stays near the size of x
    if mode == "moe_only":
        w_out0 = torch.zeros_like(w_out0)
    if mode == "mixer_only":
        moe = dict(moe, wd=torch.zeros_like(moe["wd"]), sh_d=torch.zeros_like(moe["sh_d"]))
    w_outs = [w_out0 * (1.0 + r / WORLD) for r in range(WORLD)]
    local_ids = _local_ids()
    hn = _rmsnorm(x, dn["in_gamma3"].float().sum(0) - 1.0)  # input_layernorm (1 + w = hi + mid + lo)

    outs = _run(partial(_load_layer, dn, moe), [(x, hn, local_ids[r], w_outs[r]) for r in range(WORLD)])
    ys = torch.stack([o[0].float() for o in outs])
    mix = torch.stack([o[1].double() for o in outs]).sum(0).float()
    h1 = x + mix.to(bf)
    if mode == "full":
        h1_k = outs[0][2]
        assert all(torch.equal(o[2], h1_k) for o in outs), "the kernel's h1 differs between ranks"
        h1_err = ((h1_k.float() - h1.float()).abs().max() / h1.float().abs().max()).item()
        print(f"kernel h1 vs host h1: max rel {h1_err:.3e}")
        assert h1_err < 2e-2
        h1 = h1_k

    parts = _run(partial(_load_moe, moe), [(h1, local_ids[r]) for r in range(WORLD)])
    moe_sum = torch.stack([p[0].double() for p in parts]).sum(0).float()
    y_ref = (h1 + moe_sum.to(bf)).float()

    assert all(torch.equal(o[3], o[0]) for o in outs), "the stacked-weights call (li = lt = 1) differs"
    rank_spread = (ys - ys[0]).abs().max().item()
    rel = ((ys - y_ref).abs().amax(dim=(1, 2)) / y_ref.abs().max()).max().item()
    cos = min(torch.nn.functional.cosine_similarity(y.double().flatten(), y_ref.double().flatten(), dim=0).item()
              for y in ys)
    print(f"WORLD={WORLD} {mode}: max rel |y - y_ref| {rel:.3e}, min cos {cos:.8f}, rank spread {rank_spread:.3e}, "
          f"|x| {x.float().abs().max():.3f} |mix| {mix.abs().max():.3f} |moe| {moe_sum.abs().max():.3f}")
    assert rank_spread == 0.0
    assert cos > 0.9999 and rel < 2e-2
    if mode == "full":  # bf16 all-reduces: the same layer, the sums rounded in bf16
        ybs = torch.stack([o[4].float() for o in outs])
        rel_b = ((ybs - y_ref).abs().amax(dim=(1, 2)) / y_ref.abs().max()).max().item()
        cos_b = min(torch.nn.functional.cosine_similarity(y.double().flatten(), y_ref.double().flatten(), dim=0).item()
                    for y in ybs)
        # the same error size from the sums alone: the MoE partials rounded to bf16 and summed in bf16 in rank order
        acc = torch.zeros_like(y_ref).to(bf)
        for p_ in parts:
            acc = (acc.float() + p_[0].float().to(bf).float()).to(bf)
        rel_e = ((h1 + acc).float() - y_ref).abs().max().item() / y_ref.abs().max().item()
        print(f"WORLD={WORLD} bf16 all-reduces: max rel |y - y_ref| {rel_b:.3e} (fp32 ARs {rel:.3e}), min cos "
              f"{cos_b:.8f}, rank spread {(ybs - ybs[0]).abs().max().item():.3e}; host emulation (bf16 partials, "
              f"sequential bf16 sum) max rel {rel_e:.3e}")
        assert (ybs - ybs[0]).abs().max().item() == 0.0
        assert cos_b > 0.998 and rel_b < 3 * max(rel_e, 1e-2)  # the error of bf16 sums, not a wrong layer
