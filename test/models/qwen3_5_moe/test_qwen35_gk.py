# SPDX-License-Identifier: Apache-2.0
"""The decode giga kernel (qwen35_gk.make_qwen35_decode_gk) vs the per-layer layer kernels it is built from, on the
LNC1 ranks: a 4-layer pattern DeltaNet -> attention -> DeltaNet -> attention (both layer types, two layers of each
type, both transitions; two attention layers also check that their kernels' fixed op names do not collide), with
different weights per layer (the MoE experts rolled per layer, the mixer weights scaled), [L, ...] weight stacks as the
model holds them (GK stacks), per-rank out-projections and local experts.

The reference runs qwen35_dn_layer_kernel / qwen35_attn_layer_kernel one after the other (li / lt into the same stacks,
each layer's output into the next) on one copy of the caches; the giga kernel runs once on another copy. The giga
kernel runs the same bodies in the same order, so its output and every cache must be bit-identical.
test_giga_kernel_sp_matches_the_giga_kernel: the sequence-parallel residual (one residual row per rank,
reduce-scatter / all-gather instead of the all-reduces, the norms and the x QDQ on the row) vs sp=False, with fp32 and
bf16 collectives, bit-identical with sp="exact" (the row norms sum their squares as sp=False does). sp=True's row norm
(cross-partition sum of squares) is checked against the row norm in test_sp_row_ops.py: one bf16 ulp in a few elements,
which the W4A4 MoE of this test amplifies (fp4 rounding, routing) past any rounding-level tolerance.
Needs trn3: NEURON_PLATFORM_TARGET_OVERRIDE=trn3 NEURON_LOGICAL_NC_CONFIG=1 NEURON_RT_VIRTUAL_CORE_SIZE=1, runtime 2.35.
GK_WORLD sets the rank count (default 128).
"""
import os
import sys
from functools import partial

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
import test_attn_layer_kernel as tat  # noqa: E402
import test_dn_layer_kernel as tdn  # noqa: E402
import test_mxfp4_moe_block_ar as tar  # noqa: E402

WORLD = int(os.environ.get("GK_WORLD", "128"))
TYPES = ("dn", "attn", "dn", "attn")
N, G = tar.T, 4
R = N // G
D = tat.D


def _stacks():
    """The GK stacks of the 3 layers (all-layer, DeltaNet and attention kinds) and the per-step attention tensors."""
    from vllm_neuron.model.qwen3_5_moe.mxfp4_moe_block import split_gamma_bf16x3

    x, moe = tar._tensors()
    dn, _ = tdn._dn_tensors()
    at, _ = tat._attn_tensors()
    L = len(TYPES)
    roll = lambda t, l: torch.roll(t, shifts=l, dims=0)  # noqa: E731  (experts first: other weights per layer)
    st = dict(
        in_g3=torch.stack([dn["in_gamma3"] if t == "dn" else at["in_gamma3"] for t in TYPES]),
        post_g3=torch.stack([split_gamma_bf16x3(moe["gamma3"].float().sum(0) * (1.0 + 0.05 * l)) for l in range(L)]),
        router_w=torch.stack([moe["router_w"] * (1.0 + 0.1 * l) for l in range(L)]),
        **{k: torch.stack([roll(moe[k], l) for l in range(L)]) for k in ("wg", "sg", "wd", "sd")},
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
    return x, st, dn, at


class _Gk(torch.nn.Module):
    COPIES = ("ref", "gk")

    def __init__(self, st, dn, at):
        super().__init__()
        for k, v in st.items():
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
        self.mesh = (tuple(range(WORLD)),)
        from vllm_neuron.model.qwen3_5_moe.qwen35_gk import make_qwen35_decode_gk

        self.gk_kernel = make_qwen35_decode_gk(TYPES)  # outside the traced forward (exec), as the model does

    def _inputs(self, local_ids, dn_w_out, at_o, g):
        """The kernels' weights (GK stacks) and the giga kernel's per-step inputs."""
        import vllm_neuron.functional as NF

        from vllm_neuron.model.qwen3_5_moe.model_bf16 import decode_rope_tables
        from vllm_neuron.model.qwen3_5_moe.qwen35_gk import ALL_KEYS, AT_KEYS, DN_KEYS

        gi = g.reshape(-1)[:1].to(torch.int64)
        rows = lambda t: t.reshape(G, R, *t.shape[1:]).index_select(0, gi).reshape(R, *t.shape[1:])  # noqa: E731
        cos_k, sin_k = decode_rope_tables(rows(self.at_cos_hf), rows(self.at_sin_hf), R, 1, torch.bfloat16)
        mask = NF.gen_attention_decode_mask(pos_ids=rows(self.at_pos.reshape(N, 1)).reshape(1, R).to(torch.float32),
                                            bs=R, q_head=1, s_active=1, s_prior=tat.NBLK * tat.BLK, start_pos=None,
                                            block_len=tat.BLK)
        bt_g = rows(self.at_bt)
        w = {k: getattr(self, k) for k in ALL_KEYS + DN_KEYS + AT_KEYS if k not in ("dn_w_out", "at_o")}
        w.update(dn_w_out=dn_w_out, at_o=at_o)
        step = dict(local_ids=local_ids, dn_slots=self.dn_slots, cos_hf=self.at_cos_hf, sin_hf=self.at_sin_hf,
                    cos_k=cos_k, sin_k=sin_k, bt_g=bt_g, mask=mask, kv_slots=self.at_slots, g=g)
        return w, step, cos_k, sin_k, bt_g, mask

    def _caches(self, c):
        return {f"{k}_{i}": getattr(self, f"{k}_{c}{i}") for k in ("conv", "rec", "k", "v") for i in range(2)}

    def forward(self, x, local_ids, dn_w_out, at_o, g):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.model.qwen3_5_moe.attn_layer_kernel import qwen35_attn_layer_kernel
        from vllm_neuron.model.qwen3_5_moe.dn_layer_kernel import qwen35_dn_layer_kernel

        w, step, cos_k, sin_k, bt_g, mask = self._inputs(local_ids, dn_w_out, at_o, g)
        moe = [w[k] for k in ("post_g3", "router_w")]
        moe2 = [w[k] for k in ("wg", "sg", "wd", "sd", "sh_gu", "sh_d", "sh_g")]

        # reference: the layer kernels one after the other
        y = x
        i_dn = i_at = 0
        for li, typ in enumerate(TYPES):
            if typ == "dn":
                y, _, _ = wrap_nki(qwen35_dn_layer_kernel)[1](
                    y, w["in_g3"], w["dn_w_in"], getattr(self, f"conv_ref{i_dn}"), getattr(self, f"rec_ref{i_dn}"),
                    self.dn_slots, w["dn_conv_w"], w["dn_gate_params"], w["dn_norm_w"], w["dn_w_out"], *moe,
                    local_ids, *moe2, dv_full=tdn.DV, tp_mesh=self.mesh, li=li, lt=i_dn)
                i_dn += 1
            else:
                y, _, _ = wrap_nki(qwen35_attn_layer_kernel)[1](
                    y, w["in_g3"], w["at_qkv"], w["at_gate"], w["at_o"], w["at_qn1"], w["at_kn1"], w["at_kn"],
                    self.at_cos_hf, self.at_sin_hf, cos_k, sin_k, bt_g, mask, getattr(self, f"k_ref{i_at}"),
                    getattr(self, f"v_ref{i_at}"), self.at_slots, g, *moe, local_ids, *moe2, tp_mesh=self.mesh,
                    softmax_scale=D ** -0.5, li=li, lt=i_at)
                i_at += 1

        # the giga kernel
        out = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("gk"), dv_full=tdn.DV, tp_mesh=self.mesh,
                                          softmax_scale=D ** -0.5)
        return (y, out[0], self.conv_ref0, self.conv_gk0, self.conv_ref1, self.conv_gk1, self.rec_ref0, self.rec_gk0,
                self.rec_ref1, self.rec_gk1, self.k_ref0, self.k_gk0, self.v_ref0, self.v_gk0, self.k_ref1, self.k_gk1,
                self.v_ref1, self.v_gk1)


def _load(st, dn, at):
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(_Gk(st, dn, at).to("neuron:0"), fullgraph=True, backend=get_compile_backend_name())


@pytest.mark.parametrize("pattern", [TYPES])
def test_giga_kernel_matches_the_layer_kernels(pattern):
    x, st, dn, at = _stacks()
    _, w_out0 = tdn._dn_tensors()
    _, w_o0 = tat._attn_tensors()
    w_out0 = w_out0 / WORLD
    dn_w_outs = [torch.stack([w_out0 * (1.0 + r / WORLD), w_out0 * (1.0 - r / (2 * WORLD))]) for r in range(WORLD)]
    at_os = [torch.stack([(w_o0.float() * (1.0 + r / WORLD) / G).to(torch.bfloat16),
                          (w_o0.float() * (1.0 - r / (2 * WORLD)) / G).to(torch.bfloat16)]) for r in range(WORLD)]
    group = [torch.tensor([[r // (WORLD // G)]], dtype=torch.int32) for r in range(WORLD)]
    local_ids = [(torch.arange(tar.E_L, dtype=torch.float32) + r * tar.E_L).reshape(1, tar.E_L) for r in range(WORLD)]
    outs = tdn._run(partial(_load, st, dn, at),
                    [(x, local_ids[r], dn_w_outs[r], at_os[r], group[r]) for r in range(WORLD)])
    names = ["y", "conv0", "conv1", "rec0", "rec1", "k0", "v0", "k1", "v1"]
    for r, o in enumerate(outs):
        for i, name in enumerate(names):
            ref, gk = o[2 * i], o[2 * i + 1]
            same = torch.equal(ref, gk)
            if r == 0 or not same:
                d = (ref.float() - gk.float()).abs().max().item()
                print(f"rank {r} {name}: identical {same} (max |diff| {d:.3e}, |ref| {ref.float().abs().max():.3e})")
            assert same, f"rank {r}: the giga kernel's {name} differs from the layer kernels'"
    assert all(torch.equal(o[0], outs[0][0]) for o in outs), "the ranks' outputs differ"


class _GkSp(_Gk):
    """The giga kernel with sp=False and with sp (True or "exact") on two copies of the caches."""
    COPIES = ("gk", "sp")

    def __init__(self, st, dn, at, ar_bf16, sp):
        super().__init__(st, dn, at)
        self.ar_bf16, self.sp = ar_bf16, sp

    def forward(self, x, local_ids, dn_w_out, at_o, g, sp_row):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        w, step, *_ = self._inputs(local_ids, dn_w_out, at_o, g)
        kw = dict(dv_full=tdn.DV, tp_mesh=self.mesh, softmax_scale=D ** -0.5, ar_bf16=self.ar_bf16)
        y = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("gk"), **kw)[0]
        y_sp = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("sp"), sp_row=sp_row, sp=self.sp, **kw)[0]
        gk, sp = self._caches("gk"), self._caches("sp")
        return (y, y_sp, *(t for k in gk for t in (gk[k], sp[k])))


def _load_sp(st, dn, at, ar_bf16, sp):
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(_GkSp(st, dn, at, ar_bf16, sp).to("neuron:0"), fullgraph=True,
                         backend=get_compile_backend_name())


@pytest.mark.parametrize("ar_bf16,sp", [(False, "exact"), (True, "exact")])
def test_giga_kernel_sp_matches_the_giga_kernel(ar_bf16, sp):
    if WORLD != N:
        pytest.skip(f"the sequence-parallel residual needs one row per rank (N {N}, world {WORLD})")
    x, st, dn, at = _stacks()
    _, w_out0 = tdn._dn_tensors()
    _, w_o0 = tat._attn_tensors()
    w_out0 = w_out0 / WORLD
    dn_w_outs = [torch.stack([w_out0 * (1.0 + r / WORLD), w_out0 * (1.0 - r / (2 * WORLD))]) for r in range(WORLD)]
    at_os = [torch.stack([(w_o0.float() * (1.0 + r / WORLD) / G).to(torch.bfloat16),
                          (w_o0.float() * (1.0 - r / (2 * WORLD)) / G).to(torch.bfloat16)]) for r in range(WORLD)]
    group = [torch.tensor([[r // (WORLD // G)]], dtype=torch.int32) for r in range(WORLD)]
    local_ids = [(torch.arange(tar.E_L, dtype=torch.float32) + r * tar.E_L).reshape(1, tar.E_L) for r in range(WORLD)]
    rows = [torch.tensor([[r]], dtype=torch.int32) for r in range(WORLD)]
    outs = tdn._run(partial(_load_sp, st, dn, at, ar_bf16, sp),
                    [(x, local_ids[r], dn_w_outs[r], at_os[r], group[r], rows[r]) for r in range(WORLD)])
    # sp="exact" sums the norms' squares as sp=False does, and a reduce-scatter adds the partials as the all-reduce
    # does, so every output must be bit-identical
    tol = 0.0
    names = ["y"] + [f"{k}{i}" for k in ("conv", "rec", "k", "v") for i in range(2)]
    bad = []
    for r, o in enumerate(outs):
        for i, name in enumerate(names):
            ref, sp = o[2 * i].float(), o[2 * i + 1].float()
            rel = ((sp - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp(min=1e-30)).item()
            if r == 0 or (rel > tol and len(bad) < 8):
                same = (o[2 * i] == o[2 * i + 1]).float().mean().item()
                print(f"rank {r} {name}: identical {same * 100:.2f}%, rel rms {rel:.2e}, "
                      f"max |diff| {(sp - ref).abs().max():.3e} (|ref| {ref.abs().max():.3e})")
                if name == "y" and rel > tol:  # which rows
                    rr = ((sp - ref).pow(2).mean(-1).sqrt() / ref.pow(2).mean(-1).sqrt().clamp(min=1e-30))
                    print(f"  y rel rms per row: min {rr.min():.2e} median {rr.median():.2e} max {rr.max():.2e}; "
                          f"rows > tol: {(rr > tol).nonzero().flatten().tolist()[:16]}")
            if rel > tol:
                bad.append((r, name, rel))
    assert not bad, f"sp differs from sp=False: {bad[:8]}"
    assert all(torch.equal(o[1], outs[0][1]) for o in outs), "the ranks' sp outputs differ"


class _GkKvdp(_Gk):
    """The giga kernel (sequence-parallel residual, as the model runs it) without and with the KV data parallel
    attention (kv_mesh: the 16 consecutive ranks sharing a kv head) on two copies of the caches."""
    COPIES = ("gk", "kv")
    KV = 16

    def forward(self, x, local_ids, dn_w_out, at_o, g, sp_row, rank):
        import vllm_neuron.functional as NF
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        w, step, _, _, bt_g, _ = self._inputs(local_ids, dn_w_out, at_o, g)
        K, B_a = self.KV, R // self.KV
        kr = rank.reshape(-1)[:1].to(torch.int64) % K
        sub = lambda t: t.reshape(K, B_a, *t.shape[1:]).index_select(0, kr).reshape(B_a, *t.shape[1:])  # noqa: E731
        gi = g.reshape(-1)[:1].to(torch.int64)
        pos_g = self.at_pos.reshape(G, R).index_select(0, gi).reshape(R, 1)
        kv = dict(kvdp_rank=kr.to(torch.uint32).reshape(1), bt_kv=sub(bt_g),
                  mask_kv=NF.gen_attention_decode_mask(pos_ids=sub(pos_g).reshape(1, B_a).to(torch.float32), bs=B_a,
                                                       q_head=K, s_active=1, s_prior=tat.NBLK * tat.BLK,
                                                       start_pos=None, block_len=tat.BLK),
                  kv_mesh=tuple(tuple(range(s, s + K)) for s in range(0, WORLD, K)))
        kw = dict(dv_full=tdn.DV, tp_mesh=self.mesh, softmax_scale=D ** -0.5, ar_bf16=True, sp_row=sp_row, sp=True)
        y = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("gk"), **kw)[0]
        y_kv = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("kv"), **kw, **kv)[0]
        gk, kc = self._caches("gk"), self._caches("kv")
        return (y, y_kv, *(t for k in gk for t in (gk[k], kc[k])))


def _load_kvdp(st, dn, at):
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(_GkKvdp(st, dn, at).to("neuron:0"), fullgraph=True, backend=get_compile_backend_name())


def test_giga_kernel_kvdp_matches_the_giga_kernel():
    """KV data parallel attention in the giga kernel (2 attention layers: the KVDP collectives' fixed buffer names
    must not collide) vs the row-group attention: the same math per (row, q head), so y and the caches are expected
    equal or within rounding of a changed summation order (printed)."""
    if WORLD != N or WORLD // G != 2 * _GkKvdp.KV:
        pytest.skip(f"needs one row per rank and row groups of 2 kv heads x 16 q heads (N {N}, world {WORLD})")
    x, st, dn, at = _stacks()
    _, w_out0 = tdn._dn_tensors()
    _, w_o0 = tat._attn_tensors()
    w_out0 = w_out0 / WORLD
    dn_w_outs = [torch.stack([w_out0 * (1.0 + r / WORLD), w_out0 * (1.0 - r / (2 * WORLD))]) for r in range(WORLD)]
    at_os = [torch.stack([(w_o0.float() * (1.0 + r / WORLD) / G).to(torch.bfloat16),
                          (w_o0.float() * (1.0 - r / (2 * WORLD)) / G).to(torch.bfloat16)]) for r in range(WORLD)]
    group = [torch.tensor([[r // (WORLD // G)]], dtype=torch.int32) for r in range(WORLD)]
    local_ids = [(torch.arange(tar.E_L, dtype=torch.float32) + r * tar.E_L).reshape(1, tar.E_L) for r in range(WORLD)]
    rows = [torch.tensor([[r]], dtype=torch.int32) for r in range(WORLD)]
    ranks = [torch.tensor([r], dtype=torch.int32) for r in range(WORLD)]
    outs = tdn._run(partial(_load_kvdp, st, dn, at),
                    [(x, local_ids[r], dn_w_outs[r], at_os[r], group[r], rows[r], ranks[r]) for r in range(WORLD)])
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


class _GkVariant(_Gk):
    """The giga kernel (sequence-parallel residual, as the model runs it) with the default options and with VARIANT
    (extra keyword options) on two copies of the caches; with VK the variant copy's recurrent-state caches hold the
    bytes of S^T in the declared [.., Dk, Dv] shape (state_vk)."""
    COPIES = ("gk", "var")
    VARIANT = {}
    VK = False

    def __init__(self, st, dn, at):
        super().__init__(st, dn, at)
        if self.VK:
            for i in range(2):
                r = getattr(self, f"rec_var{i}")
                setattr(self, f"rec_var{i}", r.transpose(-1, -2).contiguous().reshape(r.shape))

    def forward(self, x, local_ids, dn_w_out, at_o, g, sp_row):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        w, step, _, _, _, _ = self._inputs(local_ids, dn_w_out, at_o, g)
        kw = dict(dv_full=tdn.DV, tp_mesh=self.mesh, softmax_scale=D ** -0.5, ar_bf16=True, sp_row=sp_row, sp=True)
        y = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("gk"), **kw)[0]
        y_var = wrap_nki(self.gk_kernel)[1](x, **w, **step, **self._caches("var"), **kw, **self.VARIANT)[0]
        gk, var = self._caches("gk"), self._caches("var")
        return (y, y_var, *(t for k in gk for t in (gk[k], var[k])))


def _run_variant(cls):
    """Both runs of cls on every rank; returns the per-rank outputs and their names (y, then each cache)."""
    from vllm_neuron.envs import get_compile_backend_name

    if WORLD != N:
        pytest.skip(f"needs one row per rank (N {N}, world {WORLD})")
    x, st, dn, at = _stacks()
    _, w_out0 = tdn._dn_tensors()
    _, w_o0 = tat._attn_tensors()
    w_out0 = w_out0 / WORLD
    dn_w_outs = [torch.stack([w_out0 * (1.0 + r / WORLD), w_out0 * (1.0 - r / (2 * WORLD))]) for r in range(WORLD)]
    at_os = [torch.stack([(w_o0.float() * (1.0 + r / WORLD) / G).to(torch.bfloat16),
                          (w_o0.float() * (1.0 - r / (2 * WORLD)) / G).to(torch.bfloat16)]) for r in range(WORLD)]
    group = [torch.tensor([[r // (WORLD // G)]], dtype=torch.int32) for r in range(WORLD)]
    local_ids = [(torch.arange(tar.E_L, dtype=torch.float32) + r * tar.E_L).reshape(1, tar.E_L) for r in range(WORLD)]
    rows = [torch.tensor([[r]], dtype=torch.int32) for r in range(WORLD)]
    load = lambda: torch.compile(cls(st, dn, at).to("neuron:0"), fullgraph=True,  # noqa: E731
                                 backend=get_compile_backend_name())
    outs = tdn._run(load, [(x, local_ids[r], dn_w_outs[r], at_os[r], group[r], rows[r]) for r in range(WORLD)])
    return outs, ["y"] + [f"{k}{i}" for k in ("conv", "rec", "k", "v") for i in range(2)]


class _GkStateVk(_GkVariant):
    VARIANT = dict(state_vk=True)
    VK = True


def test_giga_kernel_state_vk_matches_the_giga_kernel():
    """state_vk (the DeltaNet recurrent-state caches hold S^T; VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK) vs the HF state
    layout: the same math with the sums over k read contiguously (the same reduction order on trn3), so y and every
    cache are expected bit-identical (the S^T caches transposed back)."""
    outs, names = _run_variant(_GkStateVk)
    for r, o in enumerate(outs):
        for i, name in enumerate(names):
            ref, var = o[2 * i], o[2 * i + 1]
            if name.startswith("rec"):  # S^T bytes in the declared shape -> S
                var = var.reshape(*var.shape[:-2], var.shape[-1], var.shape[-2]).transpose(-1, -2)
            same = torch.equal(ref, var)
            if r == 0 or not same:
                d = (ref.float() - var.float()).abs().max().item()
                print(f"rank {r} {name}: identical {same} (max |diff| {d:.3e})")
            assert same, f"rank {r}: the state_vk giga kernel's {name} differs"
