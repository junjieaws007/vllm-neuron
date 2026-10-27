# SPDX-License-Identifier: Apache-2.0
"""qwen35_dn_layer_kernel (one DeltaNet decoder layer as one kernel, in-kernel all-reduces) on the LNC1 ranks vs the
layer composed from its parts with the all-reduces done on the host.

The ranks hold different out_proj weights (w_out scaled per rank) and different local experts (4r..4r+3 of 512, as
at EP128), so the partials differ. Modes:
  mixer_only: zero MoE down weights, so y = h1 = x + bf16(mix). Reference: the v4 mixer partials of the host-normed
    input (deltanet_decode_kernel_v4 without a mesh, on copies of the caches), summed on the host.
  moe_only: zero w_out, so h1 = x. Reference: mxfp4_moe_block_kernel's partials on x, summed on the host.
  full: both halves. The kernel also runs with zero MoE down weights in the same graph (on copies of the caches), which
    gives its own h1 exactly. Reference: h1 + bf16(sum of the MoE kernel's partials on that h1). (A host h1 differs from
    the kernel's by bf16 ulps, which flips near-tied router choices of the random router weights.)
Check: every rank's y equals the reference (bf16; fp32 sums in another order) and the ranks agree.
The kernels run through MPExecutor (one process per rank, torch.compile with the vLLM-Neuron backend).
Needs trn3: NEURON_PLATFORM_TARGET_OVERRIDE=trn3 NEURON_LOGICAL_NC_CONFIG=1 NEURON_RT_VIRTUAL_CORE_SIZE=1, runtime 2.35.
DN_LAYER_WORLD sets the rank count (default 128).
"""
import os
import sys
from functools import partial

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import test_mxfp4_moe_block as tb  # noqa: E402
import test_mxfp4_moe_block_ar as tar  # noqa: E402

WORLD = int(os.environ.get("DN_LAYER_WORLD", "128"))
T = tar.T
E_L = tar.E_L
H = tb.H
DK, DV, KS, SLOTS = 128, 64, 4, 160  # the TP128 shapes: one k head, half a v head (no split all-reduce: dv_full = DV)


def _dn_tensors():
    from vllm_neuron.model.qwen3_5_moe.mxfp4_moe_block import split_gamma_bf16x3

    g = torch.Generator().manual_seed(11)
    bf = torch.bfloat16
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
        # GK stacks: [2, ...] with the real tensor in row 1 and zeros in row 0, built on the host (as at load)
        for k, v in {**dn, **moe}.items():
            self.register_buffer(f"st_{k}", torch.stack([torch.zeros_like(v), v]), persistent=False)
        self.register_buffer("wd0", torch.zeros_like(moe["wd"]), persistent=False)
        self.register_buffer("sh_d0", torch.zeros_like(moe["sh_d"]), persistent=False)
        self.mesh = (tuple(range(WORLD)),)

    def forward(self, x, hn, local_ids, w_out):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.model.qwen3_5_moe.deltanet_decode import deltanet_decode_kernel_v4
        from vllm_neuron.model.qwen3_5_moe.dn_layer_kernel import qwen35_dn_layer_kernel

        y, _, _ = wrap_nki(qwen35_dn_layer_kernel)[1](
            x, self.in_gamma3, self.w_in, self.conv_cache, self.rec_cache, self.slots, self.conv_w, self.gate_params,
            self.norm_w, w_out, self.gamma3, self.router_w, local_ids, self.wg, self.sg, self.wd, self.sd, self.sh_gu,
            self.sh_d, self.sh_g, dv_full=DV, tp_mesh=self.mesh)
        part, _, _ = wrap_nki(deltanet_decode_kernel_v4)[1](
            hn, self.w_in, self.conv_ref, self.rec_ref, self.slots, self.conv_w, self.gate_params, self.norm_w, w_out,
            dv_full=DV)
        h1, _, _ = wrap_nki(qwen35_dn_layer_kernel)[1](  # zero MoE output: the kernel's own h1
            x, self.in_gamma3, self.w_in, self.conv_h1, self.rec_h1, self.slots, self.conv_w, self.gate_params,
            self.norm_w, w_out, self.gamma3, self.router_w, local_ids, self.wg, self.sg, self.wd0, self.sd, self.sh_gu,
            self.sh_d0, self.sh_g, dv_full=DV, tp_mesh=self.mesh)
        # GK stacks: the same weights in row 1 of [2, ...] stacks, li = lt = 1 (w_out is per rank: an input)
        w_out_st = torch.cat([torch.zeros_like(w_out).unsqueeze(0), w_out.unsqueeze(0)])
        y_st, _, _ = wrap_nki(qwen35_dn_layer_kernel)[1](
            x, self.st_in_gamma3, self.st_w_in, self.conv_st, self.rec_st, self.slots, self.st_conv_w,
            self.st_gate_params, self.st_norm_w, w_out_st, self.st_gamma3, self.st_router_w, local_ids,
            self.st_wg, self.st_sg, self.st_wd, self.st_sd, self.st_sh_gu, self.st_sh_d, self.st_sh_g,
            dv_full=DV, tp_mesh=self.mesh, li=1, lt=1)
        # bf16 all-reduces (VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16)
        y_bf, _, _ = wrap_nki(qwen35_dn_layer_kernel)[1](
            x, self.in_gamma3, self.w_in, self.conv_bf, self.rec_bf, self.slots, self.conv_w, self.gate_params,
            self.norm_w, w_out, self.gamma3, self.router_w, local_ids, self.wg, self.sg, self.wd, self.sd, self.sh_gu,
            self.sh_d, self.sh_g, dv_full=DV, tp_mesh=self.mesh, ar_bf16=True)
        return y, part, h1, y_st, y_bf


class _Moe(torch.nn.Module):
    def __init__(self, moe):
        super().__init__()
        for k, v in moe.items():
            self.register_buffer(k, v, persistent=False)

    def forward(self, h1, local_ids):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.model.qwen3_5_moe.mxfp4_moe_block import mxfp4_moe_block_kernel

        part, _ = wrap_nki(mxfp4_moe_block_kernel)[1](h1, self.gamma3, self.router_w, local_ids, self.wg, self.sg,
                                                      self.wd, self.sd, self.sh_gu, self.sh_d, self.sh_g)
        return part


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


@pytest.mark.parametrize("mode", ["full", "mixer_only", "moe_only"])
def test_dn_layer_kernel_matches_the_composed_layer(mode):
    """full: both halves. mixer_only: zero MoE down weights (y = h1). moe_only: zero w_out (h1 = x)."""
    x, moe = tar._tensors()
    dn, w_out0 = _dn_tensors()
    w_out0 = w_out0 / WORLD  # the sum over the ranks stays near the size of x
    if mode == "moe_only":
        w_out0 = torch.zeros_like(w_out0)
    if mode == "mixer_only":
        moe = dict(moe, wd=torch.zeros_like(moe["wd"]), sh_d=torch.zeros_like(moe["sh_d"]))
    w_outs = [w_out0 * (1.0 + r / WORLD) for r in range(WORLD)]
    local_ids = [(torch.arange(E_L, dtype=torch.float32) + r * E_L).reshape(1, E_L) for r in range(WORLD)]
    hn = tb._rmsnorm(x, dn["in_gamma3"].float().sum(0) - 1.0)  # input_layernorm (1 + w = hi + mid + lo)

    outs = _run(partial(_load_layer, dn, moe), [(x, hn, local_ids[r], w_outs[r]) for r in range(WORLD)])
    ys = torch.stack([o[0].float() for o in outs])
    mix = torch.stack([o[1].double() for o in outs]).sum(0).float()
    h1 = x + mix.to(torch.bfloat16)
    if mode == "full":
        h1_k = outs[0][2]
        assert all(torch.equal(o[2], h1_k) for o in outs), "the kernel's h1 differs between ranks"
        h1_err = ((h1_k.float() - h1.float()).abs().max() / h1.float().abs().max()).item()
        print(f"kernel h1 vs host h1: max rel {h1_err:.3e}")
        assert h1_err < 2e-2
        h1 = h1_k

    parts = _run(partial(_load_moe, moe), [(h1, local_ids[r]) for r in range(WORLD)])
    moe_sum = torch.stack([p.double() for p in parts]).sum(0).float()
    y_ref = (h1 + moe_sum.to(torch.bfloat16)).float()

    assert all(torch.equal(o[3], o[0]) for o in outs), "the stacked-weights call (li = lt = 1) differs"
    rank_spread = (ys - ys[0]).abs().max().item()
    rel = ((ys - y_ref).abs().amax(dim=(1, 2)) / y_ref.abs().max()).max().item()
    cos = min(torch.nn.functional.cosine_similarity(y.double().flatten(), y_ref.double().flatten(), dim=0).item()
              for y in ys)
    row_cos = torch.nn.functional.cosine_similarity(ys[0].double(), y_ref.double(), dim=1)
    ulp = (ys[0] - y_ref).abs() / y_ref.abs().clamp_min(1e-3)
    print(f"WORLD={WORLD} {mode}: max rel |y - y_ref| {rel:.3e}, min cos {cos:.8f}, rank spread {rank_spread:.3e}, "
          f"|x| {x.float().abs().max():.3f} |mix| {mix.abs().max():.3f} |moe| {moe_sum.abs().max():.3f}; "
          f"rows with cos < 0.9999: {int((row_cos < 0.9999).sum())} (worst {row_cos.min():.6f} at row "
          f"{int(row_cos.argmin())}); elements off by > 1% {int((ulp > 1e-2).sum())}, equal {int((ys[0] == y_ref).sum())}"
          f" of {y_ref.numel()}")
    assert rank_spread == 0.0
    assert cos > 0.9999 and rel < 2e-2
    if mode == "full":  # bf16 all-reduces: the same layer, the sums rounded in bf16
        ybs = torch.stack([o[4].float() for o in outs])
        rel_b = ((ybs - y_ref).abs().amax(dim=(1, 2)) / y_ref.abs().max()).max().item()
        cos_b = min(torch.nn.functional.cosine_similarity(y.double().flatten(), y_ref.double().flatten(), dim=0).item()
                    for y in ybs)
        print(f"WORLD={WORLD} bf16 all-reduces: max rel |y - y_ref| {rel_b:.3e} (fp32 ARs {rel:.3e}), min cos "
              f"{cos_b:.8f}, rank spread {(ybs - ybs[0]).abs().max().item():.3e}, equal to the fp32-AR y "
              f"{int((ybs[0] == ys[0]).sum())} of {y_ref.numel()}")
        # the same error size from the sums alone: the MoE partials rounded to bf16 and summed in bf16 in rank order
        acc = torch.zeros_like(y_ref).to(torch.bfloat16)
        for p_ in parts:
            acc = (acc.float() + p_.float().to(torch.bfloat16).float()).to(torch.bfloat16)
        rel_e = ((h1 + acc).float() - y_ref).abs().max().item() / y_ref.abs().max().item()
        print(f"  host emulation (bf16 partials, sequential bf16 sum): max rel {rel_e:.3e}")
        assert (ybs - ybs[0]).abs().max().item() == 0.0
        assert cos_b > 0.998 and rel_b < 3 * max(rel_e, 1e-2)  # the error of bf16 sums, not a wrong layer
