# SPDX-License-Identifier: Apache-2.0
"""The bf16 decode giga kernel (qwen35_gk.make_qwen35_decode_gk(..., bf16=True), trn2) vs the bf16 per-layer layer
kernels it is built from, on the LNC1 ranks. The bf16 twin of test_qwen35_gk.py: the same 4-layer pattern DeltaNet ->
attention -> DeltaNet -> attention, different weights per layer, [L, ...] GK stacks as the bf16 model holds them (the
routed experts per layer, not stacked), per-rank out-projections and local experts.

The reference runs qwen35_dn_layer_kernel_bf16 / qwen35_attn_layer_kernel_bf16 one after the other (li / lt into the
same stacks, each layer's output into the next) on one copy of the caches; the giga kernel runs once on another copy.
The giga kernel runs the same bodies in the same order, so its output and every cache must be bit-identical.

test_bf16_giga_kernel_sp_matches_the_giga_kernel: the sequence-parallel residual (one residual row per rank,
reduce-scatter / all-gather instead of the all-reduces, the norms on the row) vs sp=False, with fp32 and bf16
collectives, bit-identical with sp="exact" (the row norms sum their squares as sp=False does).
Needs trn2 at LNC-1: NEURON_LOGICAL_NC_CONFIG=1 NEURON_RT_VIRTUAL_CORE_SIZE=1 NEURON_RT_NUM_CORES=128.
GK_WORLD sets the rank count (default 128).
"""
import os
import sys
from functools import partial

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import test_attn_layer_kernel_bf16 as tat  # noqa: E402
import test_dn_layer_kernel_bf16 as tdn  # noqa: E402

WORLD = int(os.environ.get("GK_WORLD", "128"))
TYPES = ("dn", "attn", "dn", "attn")
N, G = tdn.T, 4
R = N // G
D = tat.D


def _stacks():
    """The GK stacks of the 4 layers (all-layer, DeltaNet and attention kinds), the per-layer routed experts and the
    per-step attention tensors."""
    from vllm_neuron.model.qwen3_5_moe.moe_block_common import split_gamma_bf16x3

    x, moe = tdn._moe_tensors()
    dn, _ = tdn._dn_tensors()
    at, _ = tat._attn_tensors()
    L = len(TYPES)
    roll = lambda t, l: torch.roll(t, shifts=l, dims=0)  # noqa: E731  (experts first: other weights per layer)
    st = dict(
        in_g3=torch.stack([dn["in_gamma3"] if t == "dn" else at["in_gamma3"] for t in TYPES]),
        post_g3=torch.stack([split_gamma_bf16x3(moe["gamma3"].float().sum(0) * (1.0 + 0.05 * l)) for l in range(L)]),
        router_w=torch.stack([moe["router_w"] * (1.0 + 0.1 * l) for l in range(L)]),
        **{k: torch.stack([moe[k] * (1.0 - 0.1 * l) for l in range(L)]) for k in ("sh_gu", "sh_d", "sh_g")},
        dn_w_in=torch.stack([dn["w_in"], (dn["w_in"].float() * 0.9).to(torch.bfloat16)]),
        dn_conv_w=torch.stack([dn["conv_w"], (dn["conv_w"].float() * 1.1).to(torch.bfloat16)]),
        dn_gate_params=torch.stack([dn["gate_params"], dn["gate_params"] * 0.8]),
        dn_norm_w=torch.stack([dn["norm_w"], (dn["norm_w"].float() * 0.95).to(torch.bfloat16)]),
        at_qkv=torch.stack([at["w_qkv"], (at["w_qkv"].float() * 0.9).to(torch.bfloat16)]),
        at_gate=torch.stack([at["w_gate"], (at["w_gate"].float() * 1.1).to(torch.bfloat16)]),
        at_qn1=torch.stack([(1.0 + at["qn_w"]).view(D, 1), (1.0 + 0.5 * at["qn_w"]).view(D, 1)]),
        at_kn1=torch.stack([(1.0 + at["kn_w"]).view(D, 1), (1.0 + 0.5 * at["kn_w"]).view(D, 1)]),
        at_kn=torch.stack([at["kn_w"].reshape(1, D), (0.5 * at["kn_w"].float()).to(torch.bfloat16).reshape(1, D)]),
    )
    experts = {f"{k}_{l}": roll(moe[k], l).contiguous() for l in range(L) for k in ("wgu", "wd")}
    return x, st, experts, dn, at


class _Gk(torch.nn.Module):
    COPIES = ("ref", "gk")

    def __init__(self, st, experts, dn, at):
        super().__init__()
        for k, v in {**st, **experts}.items():
            self.register_buffer(k, v, persistent=False)
        for k in ("pos", "bt", "cos_hf", "sin_hf", "slots"):
            self.register_buffer(f"at_{k}", at[k], persistent=False)
        self.register_buffer("dn_slots", dn["slots"], persistent=False)
        for c in self.COPIES:  # one copy of every cache per run
            for i in range(2):
                self.register_buffer(f"conv_{c}{i}", dn["conv_cache"].clone(), persistent=False)
                self.register_buffer(f"rec_{c}{i}", (dn["rec_cache"] * (1.0 + i)).clone(), persistent=False)
            for j in range(2):
                for k in ("k", "v"):
                    self.register_buffer(f"{k}_{c}{j}", (at[f"{k}_cache"].float() * (1.0 - 0.2 * j)).to(
                        torch.bfloat16).unsqueeze(1).contiguous(), persistent=False)
        self.expert_keys = tuple(experts)
        self.mesh = (tuple(range(WORLD)),)
        from vllm_neuron.model.qwen3_5_moe.qwen35_gk import make_qwen35_decode_gk

        self.gk_kernel = make_qwen35_decode_gk(TYPES, bf16=True)  # outside the traced forward (exec), as the model does

    def _inputs(self, local_ids, dn_w_out, at_o, g):
        """The kernels' weights (GK stacks), the routed experts and the giga kernel's per-step inputs."""
        import vllm_neuron.functional as NF

        from vllm_neuron.model.qwen3_5_moe.model_bf16 import decode_rope_tables
        from vllm_neuron.model.qwen3_5_moe.qwen35_gk import AT_KEYS, DN_KEYS, gk_all_keys

        gi = g.reshape(-1)[:1].to(torch.int64)
        rows = lambda t: t.reshape(G, R, *t.shape[1:]).index_select(0, gi).reshape(R, *t.shape[1:])  # noqa: E731
        cos_k, sin_k = decode_rope_tables(rows(self.at_cos_hf), rows(self.at_sin_hf), R, 1, torch.bfloat16)
        mask = NF.gen_attention_decode_mask(pos_ids=rows(self.at_pos.reshape(N, 1)).reshape(1, R).to(torch.float32),
                                            bs=R, q_head=1, s_active=1, s_prior=tat.NBLK * tat.BLK, start_pos=None,
                                            block_len=tat.BLK)
        bt_g = rows(self.at_bt)
        w = {k: getattr(self, k) for k in gk_all_keys(True) + DN_KEYS + AT_KEYS if k not in ("dn_w_out", "at_o")}
        w.update(dn_w_out=dn_w_out, at_o=at_o)
        experts = {k: getattr(self, k) for k in self.expert_keys}
        step = dict(local_ids=local_ids, dn_slots=self.dn_slots, cos_hf=self.at_cos_hf, sin_hf=self.at_sin_hf,
                    cos_k=cos_k, sin_k=sin_k, bt_g=bt_g, mask=mask, kv_slots=self.at_slots, g=g)
        return w, experts, step

    def _caches(self, c):
        return {f"{k}_{i}": getattr(self, f"{k}_{c}{i}") for k in ("conv", "rec", "k", "v") for i in range(2)}

    def forward(self, x, local_ids, dn_w_out, at_o, g):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.model.qwen3_5_moe.attn_layer_kernel import qwen35_attn_layer_kernel_bf16
        from vllm_neuron.model.qwen3_5_moe.dn_layer_kernel import qwen35_dn_layer_kernel_bf16

        w, experts, step = self._inputs(local_ids, dn_w_out, at_o, g)
        moe = [w[k] for k in ("post_g3", "router_w")]
        shared = [w[k] for k in ("sh_gu", "sh_d", "sh_g")]

        # reference: the bf16 layer kernels one after the other
        y = x
        i_dn = i_at = 0
        for li, typ in enumerate(TYPES):
            routed = (experts[f"wgu_{li}"], experts[f"wd_{li}"])
            if typ == "dn":
                y, _, _ = wrap_nki(qwen35_dn_layer_kernel_bf16)[1](
                    y, w["in_g3"], w["dn_w_in"], getattr(self, f"conv_ref{i_dn}"), getattr(self, f"rec_ref{i_dn}"),
                    self.dn_slots, w["dn_conv_w"], w["dn_gate_params"], w["dn_norm_w"], w["dn_w_out"], *moe,
                    local_ids, *routed, *shared, dv_full=tdn.DV, tp_mesh=self.mesh, top_k=tdn.TOP_K, li=li, lt=i_dn)
                i_dn += 1
            else:
                y, _, _ = wrap_nki(qwen35_attn_layer_kernel_bf16)[1](
                    y, w["in_g3"], w["at_qkv"], w["at_gate"], w["at_o"], w["at_qn1"], w["at_kn1"], w["at_kn"],
                    self.at_cos_hf, self.at_sin_hf, step["cos_k"], step["sin_k"], step["bt_g"], step["mask"],
                    getattr(self, f"k_ref{i_at}"), getattr(self, f"v_ref{i_at}"), self.at_slots, g, *moe, local_ids,
                    *routed, *shared, tp_mesh=self.mesh, softmax_scale=D ** -0.5, top_k=tdn.TOP_K, li=li, lt=i_at)
                i_at += 1

        # the giga kernel
        out = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("gk"), **experts, dv_full=tdn.DV,
                                          tp_mesh=self.mesh, softmax_scale=D ** -0.5, top_k=tdn.TOP_K)
        return (y, out[0], self.conv_ref0, self.conv_gk0, self.conv_ref1, self.conv_gk1, self.rec_ref0, self.rec_gk0,
                self.rec_ref1, self.rec_gk1, self.k_ref0, self.k_gk0, self.v_ref0, self.v_gk0, self.k_ref1, self.k_gk1,
                self.v_ref1, self.v_gk1)


def _load(st, experts, dn, at):
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(_Gk(st, experts, dn, at).to("neuron:0"), fullgraph=True, backend=get_compile_backend_name())


def _rank_inputs():
    """Per rank: out-projections (scaled per rank), the attention row group and the local expert ids."""
    _, w_out0 = tdn._dn_tensors()
    _, w_o0 = tat._attn_tensors()
    w_out0 = w_out0 / WORLD
    dn_w_outs = [torch.stack([w_out0 * (1.0 + r / WORLD), w_out0 * (1.0 - r / (2 * WORLD))]) for r in range(WORLD)]
    at_os = [torch.stack([(w_o0.float() * (1.0 + r / WORLD) / G).to(torch.bfloat16),
                          (w_o0.float() * (1.0 - r / (2 * WORLD)) / G).to(torch.bfloat16)]) for r in range(WORLD)]
    group = [torch.tensor([[r // (WORLD // G)]], dtype=torch.int32) for r in range(WORLD)]
    return [(tdn._local_ids()[r], dn_w_outs[r], at_os[r], group[r]) for r in range(WORLD)]


@pytest.mark.parametrize("pattern", [TYPES])
def test_bf16_giga_kernel_matches_the_layer_kernels(pattern):
    x, st, experts, dn, at = _stacks()
    outs = tdn._run(partial(_load, st, experts, dn, at), [(x, *ri) for ri in _rank_inputs()])
    names = ["y", "conv0", "conv1", "rec0", "rec1", "k0", "v0", "k1", "v1"]
    for r, o in enumerate(outs):
        for i, name in enumerate(names):
            ref, gk = o[2 * i], o[2 * i + 1]
            same = torch.equal(ref, gk)
            if r == 0 or not same:
                d = (ref.float() - gk.float()).abs().max().item()
                print(f"rank {r} {name}: identical {same} (max |diff| {d:.3e}, |ref| {ref.float().abs().max():.3e})")
            assert same, f"rank {r}: the bf16 giga kernel's {name} differs from the layer kernels'"
    assert all(torch.equal(o[0], outs[0][0]) for o in outs), "the ranks' outputs differ"


class _GkSp(_Gk):
    """The giga kernel with sp=False and with sp (True or "exact") on two copies of the caches."""
    COPIES = ("gk", "sp")

    def __init__(self, st, experts, dn, at, ar_bf16, sp):
        super().__init__(st, experts, dn, at)
        self.ar_bf16, self.sp = ar_bf16, sp

    def forward(self, x, local_ids, dn_w_out, at_o, g, sp_row):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        w, experts, step = self._inputs(local_ids, dn_w_out, at_o, g)
        kw = dict(dv_full=tdn.DV, tp_mesh=self.mesh, softmax_scale=D ** -0.5, top_k=tdn.TOP_K, ar_bf16=self.ar_bf16)
        y = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("gk"), **experts, **kw)[0]
        y_sp = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("sp"), **experts, sp_row=sp_row, sp=self.sp,
                                           **kw)[0]
        gk, sp = self._caches("gk"), self._caches("sp")
        return (y, y_sp, *(t for k in gk for t in (gk[k], sp[k])))


def _load_sp(st, experts, dn, at, ar_bf16, sp):
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(_GkSp(st, experts, dn, at, ar_bf16, sp).to("neuron:0"), fullgraph=True,
                         backend=get_compile_backend_name())


@pytest.mark.parametrize("ar_bf16,sp", [(False, "exact"), (True, "exact"), (False, True)])
def test_bf16_giga_kernel_sp_matches_the_giga_kernel(ar_bf16, sp):
    """sp="exact": bit-identical to sp=False. sp=True (the model's: cross-partition sums of squares in the row norms):
    close, reported with its rounding-level error (bf16 MoE: no fp4 rounding to amplify it)."""
    if WORLD != N:
        pytest.skip(f"the sequence-parallel residual needs one row per rank (N {N}, world {WORLD})")
    x, st, experts, dn, at = _stacks()
    rows = [torch.tensor([[r]], dtype=torch.int32) for r in range(WORLD)]
    outs = tdn._run(partial(_load_sp, st, experts, dn, at, ar_bf16, sp),
                    [(x, *ri, rows[r]) for r, ri in enumerate(_rank_inputs())])
    names = ["y"] + [f"{k}{i}" for k in ("conv", "rec", "k", "v") for i in range(2)]
    bad = []
    for r, o in enumerate(outs):
        for i, name in enumerate(names):
            ref, spo = o[2 * i].float(), o[2 * i + 1].float()
            rel = ((spo - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp(min=1e-30)).item()
            if r == 0 or (rel > 0 and len(bad) < 8):
                same = (o[2 * i] == o[2 * i + 1]).float().mean().item()
                print(f"rank {r} {name}: identical {same * 100:.2f}%, rel rms {rel:.2e}, "
                      f"max |diff| {(spo - ref).abs().max():.3e} (|ref| {ref.abs().max():.3e})")
            if rel > (0.0 if sp == "exact" else 1e-2):
                bad.append((r, name, rel))
    assert not bad, f"sp={sp} differs from sp=False: {bad[:8]}"
    assert all(torch.equal(o[1], outs[0][1]) for o in outs), "the ranks' sp outputs differ"


class _GkKvdp(_Gk):
    """The bf16 giga kernel (sequence-parallel residual, as the model runs it) without and with the KV data parallel
    attention (kv_mesh: the 16 consecutive ranks sharing a kv head) on two copies of the caches."""
    COPIES = ("gk", "kv")
    KV = 16

    def forward(self, x, local_ids, dn_w_out, at_o, g, sp_row, rank):
        import vllm_neuron.functional as NF
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        w, experts, step = self._inputs(local_ids, dn_w_out, at_o, g)
        K, B_a = self.KV, R // self.KV
        kr = rank.reshape(-1)[:1].to(torch.int64) % K
        sub = lambda t: t.reshape(K, B_a, *t.shape[1:]).index_select(0, kr).reshape(B_a, *t.shape[1:])  # noqa: E731
        gi = g.reshape(-1)[:1].to(torch.int64)
        pos_g = self.at_pos.reshape(G, R).index_select(0, gi).reshape(R, 1)
        kv = dict(kvdp_rank=kr.to(torch.uint32).reshape(1), bt_kv=sub(step["bt_g"]),
                  mask_kv=NF.gen_attention_decode_mask(pos_ids=sub(pos_g).reshape(1, B_a).to(torch.float32), bs=B_a,
                                                       q_head=K, s_active=1, s_prior=tat.NBLK * tat.BLK,
                                                       start_pos=None, block_len=tat.BLK),
                  kv_mesh=tuple(tuple(range(s, s + K)) for s in range(0, WORLD, K)))
        kw = dict(dv_full=tdn.DV, tp_mesh=self.mesh, softmax_scale=D ** -0.5, top_k=tdn.TOP_K, ar_bf16=True,
                  sp_row=sp_row, sp=True)
        y = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("gk"), **experts, **kw)[0]
        y_kv = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("kv"), **experts, **kw, **kv)[0]
        gk, kc = self._caches("gk"), self._caches("kv")
        return (y, y_kv, *(t for k in gk for t in (gk[k], kc[k])))


def _load_kvdp(st, experts, dn, at):
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(_GkKvdp(st, experts, dn, at).to("neuron:0"), fullgraph=True,
                         backend=get_compile_backend_name())


def test_bf16_giga_kernel_kvdp_matches_the_giga_kernel():
    """KV data parallel attention in the bf16 giga kernel (2 attention layers: the KVDP collectives' fixed buffer names
    must not collide) vs the row-group attention: the same math per (row, q head), so y and the caches are expected
    equal or within rounding of a changed summation order (printed)."""
    if WORLD != N or WORLD // G != 2 * _GkKvdp.KV:
        pytest.skip(f"needs one row per rank and row groups of 2 kv heads x 16 q heads (N {N}, world {WORLD})")
    x, st, experts, dn, at = _stacks()
    rows = [torch.tensor([[r]], dtype=torch.int32) for r in range(WORLD)]
    ranks = [torch.tensor([r], dtype=torch.int32) for r in range(WORLD)]
    outs = tdn._run(partial(_load_kvdp, st, experts, dn, at),
                    [(x, *ri, rows[r], ranks[r]) for r, ri in enumerate(_rank_inputs())])
    names = ["y"] + [f"{k}{i}" for k in ("conv", "rec", "k", "v") for i in range(2)]
    # before the first attention output is used (layer 0's DeltaNet states, layer 1's K/V write): bit-identical; y and
    # the later states follow the attention output
    exact = ("conv0", "rec0", "k0", "v0")
    worst = {}
    for r, o in enumerate(outs):
        for i, name in enumerate(names):
            ref, kv = o[2 * i].float(), o[2 * i + 1].float()
            rel = ((kv - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp(min=1e-30)).item()
            worst[name] = max(worst.get(name, 0.0), rel)
            if r == 0:
                same = (o[2 * i] == o[2 * i + 1]).float().mean().item()
                print(f"rank 0 {name}: identical {same * 100:.2f}%, rel rms {rel:.2e}")
            if name in exact:
                assert torch.equal(o[2 * i], o[2 * i + 1]), f"rank {r}: the KVDP giga kernel's {name} differs"
    print("KVDP vs row groups, worst rel rms over the ranks: " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    assert max(worst.values()) < 2e-2
    assert all(torch.equal(o[1], outs[0][1]) for o in outs), "the ranks' KVDP outputs differ"


class _GkDmaOrder(_Gk):
    """The bf16 giga kernel (sequence-parallel residual, as the model runs it) without and with the DMA order options
    (router_after_mix) on two copies of the caches."""
    COPIES = ("gk", "do")

    def __init__(self, st, experts, dn, at, order):
        super().__init__(st, experts, dn, at)
        self.order = order

    def forward(self, x, local_ids, dn_w_out, at_o, g, sp_row):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        w, experts, step = self._inputs(local_ids, dn_w_out, at_o, g)
        kw = dict(dv_full=tdn.DV, tp_mesh=self.mesh, softmax_scale=D ** -0.5, top_k=tdn.TOP_K, ar_bf16=True,
                  sp_row=sp_row, sp=True)
        y = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("gk"), **experts, **kw)[0]
        y_do = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("do"), **experts, **kw, **self.order)[0]
        gk, do = self._caches("gk"), self._caches("do")
        return (y, y_do, *(t for k in gk for t in (gk[k], do[k])))


def _load_dma_order(st, experts, dn, at, order):
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(_GkDmaOrder(st, experts, dn, at, order).to("neuron:0"), fullgraph=True,
                         backend=get_compile_backend_name())


@pytest.mark.parametrize("order", [dict(router_after_mix=True)], ids=["router"])
def test_bf16_giga_kernel_dma_order_matches_the_giga_kernel(order):
    """VLLM_NEURON_BACKEND_QWEN35_GK_ROUTER_AFTER_MIX only moves when the router weight load runs: output and caches
    bit-identical to the giga kernel without it."""
    if WORLD != N:
        pytest.skip(f"the sequence-parallel residual needs one row per rank (N {N}, world {WORLD})")
    x, st, experts, dn, at = _stacks()
    rows = [torch.tensor([[r]], dtype=torch.int32) for r in range(WORLD)]
    outs = tdn._run(partial(_load_dma_order, st, experts, dn, at, order),
                    [(x, *ri, rows[r]) for r, ri in enumerate(_rank_inputs())])
    names = ["y"] + [f"{k}{i}" for k in ("conv", "rec", "k", "v") for i in range(2)]
    for r, o in enumerate(outs):
        for i, name in enumerate(names):
            assert torch.equal(o[2 * i], o[2 * i + 1]), f"rank {r} {name}: {order} changes the values"
    print(f"{order}: output and caches identical on all {len(outs)} ranks")
