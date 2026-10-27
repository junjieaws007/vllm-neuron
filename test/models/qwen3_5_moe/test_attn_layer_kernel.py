# SPDX-License-Identifier: Apache-2.0
"""qwen35_attn_layer_kernel (one full-attention decoder layer as one kernel, decode row groups, in-kernel K/V write and
all-reduces) on the LNC1 ranks vs the layer composed from the model's own pieces.

TP128 layout: G = 4 row groups of R = 32 rows; rank r is in group r // 32 and holds 1 q head and 1 kv head
(d = 256, partial RoPE over 64 dims). The ranks hold different o_proj weights (scaled per rank) and local experts.
Each rank runs in one graph:
  the kernel with zero MoE down weights (its y is its own h1) and with the real ones, on copies of the caches;
  the reference mixer partial of its group's rows as Qwen3_5MoeAttention._decode_attention_rows computes it
  (NF.attention_decode with the same arguments, sigmoid gate, o_proj in bf16), on the host-normed input;
  the reference cache K/V of all rows as forward_decode computes them (bf16 projection, k_norm, apply_rotary_pos_emb).
Host: h1_ref = x + bf16(sum of the placed partials); y_ref = h1_k + bf16(sum of the MoE kernel's partials on the
kernel's h1) (phase 2). Checks: h1, y, and the cache rows the kernel wrote at the slots (the others unchanged).
Needs trn3: NEURON_PLATFORM_TARGET_OVERRIDE=trn3 NEURON_LOGICAL_NC_CONFIG=1 NEURON_RT_VIRTUAL_CORE_SIZE=1, runtime 2.35.
ATTN_LAYER_WORLD sets the rank count (default 128; groups of WORLD // 4 ranks).
"""
import os
import sys
from functools import partial

import torch

sys.path.insert(0, os.path.dirname(__file__))
import test_dn_layer_kernel as tdn  # noqa: E402
import test_mxfp4_moe_block as tb  # noqa: E402
import test_mxfp4_moe_block_ar as tar  # noqa: E402

WORLD = int(os.environ.get("ATTN_LAYER_WORLD", "128"))
N, G = tar.T, 4
R = N // G
H, D, RD, BLK, NBLK = tb.H, 256, 64, 128, 2  # S_ctx = NBLK * BLK
NB = N * NBLK + 4
THETA = 10_000_000.0
EPS = 1e-6


def _attn_tensors():
    from vllm_neuron.model.qwen3_5_moe.mxfp4_moe_block import split_gamma_bf16x3

    g = torch.Generator().manual_seed(31)
    bf = torch.bfloat16
    bt = torch.randperm(NB, generator=g)[: N * NBLK].reshape(N, NBLK).to(torch.int32)
    pos = torch.randint(1, NBLK * BLK, (N,), generator=g)
    slots = (bt[torch.arange(N), pos // BLK].long() * BLK + pos % BLK).to(torch.int32).reshape(N, 1)
    slots[0, 0] = slots[-1, 0] = NB * BLK  # pad rows: out of range, not written
    inv_freq = 1.0 / (THETA ** (torch.arange(0, RD, 2, dtype=torch.float32) / RD))
    freqs = pos.float()[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    qn_w, kn_w = (torch.randn(D, generator=g) * 0.1).to(bf), (torch.randn(D, generator=g) * 0.1).to(bf)
    return dict(
        in_gamma3=split_gamma_bf16x3(1.0 + (torch.randn(H, generator=g) * 0.1).to(bf).float()),
        w_qkv=(torch.randn(H, 3 * D, generator=g) * H ** -0.5).to(bf),
        w_gate=(torch.randn(H, D, generator=g) * H ** -0.5).to(bf),
        qn_w=qn_w, kn_w=kn_w,
        cos_hf=emb.cos().to(bf), sin_hf=emb.sin().to(bf),
        bt=bt, pos=pos.to(torch.int32), slots=slots,
        k_cache=(torch.randn(NB, BLK, D, generator=g) * 0.5).to(bf),
        v_cache=(torch.randn(NB, BLK, D, generator=g) * 0.5).to(bf),
    ), (torch.randn(D, H, generator=g) * D ** -0.5).to(bf)


def _rmsnorm_1p(t, w):  # Qwen3_5MoeRMSNorm on the last dim (fp32 inside, (1 + w))
    tf = t.float()
    tf = tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + EPS)
    return ((1.0 + w.float()) * tf).to(t.dtype)


class _Layer(torch.nn.Module):
    def __init__(self, at, moe):
        super().__init__()
        for k, v in {**at, **moe}.items():
            self.register_buffer(k, v, persistent=False)
        for k in ("k", "v"):  # [nb, 1, blk, D], as the model holds them (one kv head); the other calls take 3-D
            self.register_buffer(f"{k}_cache_h1", at[f"{k}_cache"].clone().unsqueeze(1).contiguous(), persistent=False)
            self.register_buffer(f"{k}_cache_st", at[f"{k}_cache"].clone(), persistent=False)
            self.register_buffer(f"{k}_cache_bf", at[f"{k}_cache"].clone(), persistent=False)
        # GK stacks: [2, ...] with the real tensor in row 1 and zeros in row 0, built on the host (as at load)
        qn1, kn1 = (1.0 + at["qn_w"]).view(D, 1), (1.0 + at["kn_w"]).view(D, 1)
        for k, v in {**moe, "in_gamma3": at["in_gamma3"], "w_qkv": at["w_qkv"], "w_gate": at["w_gate"],
                     "qn1": qn1, "kn1": kn1, "kn_w": at["kn_w"].reshape(1, D)}.items():
            self.register_buffer(f"st_{k}", torch.stack([torch.zeros_like(v), v]), persistent=False)
        self.register_buffer("wd0", torch.zeros_like(moe["wd"]), persistent=False)
        self.register_buffer("sh_d0", torch.zeros_like(moe["sh_d"]), persistent=False)
        self.mesh = (tuple(range(WORLD)),)

    def forward(self, x, hn, g, w_o, local_ids):
        import vllm_neuron.functional as NF
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.model.qwen3_5_moe.attn_layer_kernel import qwen35_attn_layer_kernel
        from vllm_neuron.model.qwen3_5_moe.model_bf16 import apply_rotary_pos_emb, decode_rope_tables

        gi = g.reshape(-1)[:1].to(torch.int64)
        rows = lambda t: t.reshape(G, R, *t.shape[1:]).index_select(0, gi).reshape(R, *t.shape[1:])  # noqa: E731
        pos_g = rows(self.pos.reshape(N, 1)).reshape(1, R)
        cos_g, sin_g = rows(self.cos_hf), rows(self.sin_hf)
        cos_k, sin_k = decode_rope_tables(cos_g, sin_g, R, 1, torch.bfloat16)
        mask = NF.gen_attention_decode_mask(pos_ids=pos_g.to(torch.float32), bs=R, q_head=1, s_active=1,
                                            s_prior=NBLK * BLK, start_pos=None, block_len=BLK)
        bt_g = rows(self.bt)
        qn1 = (1.0 + self.qn_w).view(D, 1)
        kn1 = (1.0 + self.kn_w).view(D, 1)
        args = (self.in_gamma3, self.w_qkv, self.w_gate, w_o, qn1, kn1, self.kn_w.reshape(1, D), self.cos_hf,
                self.sin_hf, cos_k, sin_k, bt_g, mask)
        def kernel(kc, vc, wd, sh_d, ar_bf16=False):
            return wrap_nki(qwen35_attn_layer_kernel)[1](
                x, *args, kc, vc, self.slots, g, self.gamma3, self.router_w, local_ids, self.wg, self.sg, wd,
                self.sd, self.sh_gu, sh_d, self.sh_g, tp_mesh=self.mesh, softmax_scale=D ** -0.5, ar_bf16=ar_bf16)

        h1, kc1, vc1 = kernel(self.k_cache_h1, self.v_cache_h1, self.wd0, self.sh_d0)  # zero MoE: y = h1
        y, _, _ = kernel(self.k_cache, self.v_cache, self.wd, self.sh_d)
        y_bf, _, _ = kernel(self.k_cache_bf, self.v_cache_bf, self.wd, self.sh_d, ar_bf16=True)  # bf16 all-reduces
        # GK stacks: the same weights in row 1 of [2, ...] stacks, li = lt = 1 (w_o is per rank: an input)
        w_o_st = torch.cat([torch.zeros_like(w_o).unsqueeze(0), w_o.unsqueeze(0)])
        y_st, _, _ = wrap_nki(qwen35_attn_layer_kernel)[1](
            x, self.st_in_gamma3, self.st_w_qkv, self.st_w_gate, w_o_st, self.st_qn1, self.st_kn1, self.st_kn_w,
            self.cos_hf, self.sin_hf, cos_k, sin_k, bt_g, mask, self.k_cache_st, self.v_cache_st, self.slots, g,
            self.st_gamma3, self.st_router_w, local_ids, self.st_wg, self.st_sg, self.st_wd, self.st_sd,
            self.st_sh_gu, self.st_sh_d, self.st_sh_g, tp_mesh=self.mesh, softmax_scale=D ** -0.5, li=1, lt=1)

        # reference mixer partial of the group's rows (Qwen3_5MoeAttention._decode_attention_rows)
        X_g = rows(hn).reshape(R, 1, H)
        out, _, _ = NF.attention_decode(
            X=X_g, W_qkv=self.w_qkv, rmsnorm_X_enabled=False, rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_W_Q=qn1, rmsnorm_QK_pre_rope_W_K=kn1, cos=cos_k, sin=sin_k,
            rope_contiguous_layout=True, K_cache_transposed=False, active_blocks_table=bt_g,
            K_cache=self.k_cache_ref, V_cache=self.v_cache_ref, attention_mask=mask, softmax_scale=D ** -0.5,
            update_cache=False, W_out=None, transposed_out=False, out_in_sb=False)
        gate = torch.sigmoid(X_g.reshape(R, H) @ self.w_gate)
        part = ((out.reshape(R, D) * gate) @ w_o).reshape(R, H)
        # reference cache K/V of all rows (forward_decode with row groups)
        kv = hn @ self.w_qkv[:, D:]
        k, v = torch.tensor_split(kv, [D], dim=-1)
        k = _rmsnorm_1p(k.view(1, N, D), self.kn_w)
        _, k = apply_rotary_pos_emb(k, k, self.cos_hf, self.sin_hf)
        return h1, y, kc1, vc1, part, k.reshape(N, D), v, y_st, y_bf


def _load(at, moe):
    from vllm_neuron.envs import get_compile_backend_name

    m = _Layer(at, moe)
    m.register_buffer("k_cache_ref", at["k_cache"].clone(), persistent=False)
    m.register_buffer("v_cache_ref", at["v_cache"].clone(), persistent=False)
    return torch.compile(m.to("neuron:0"), fullgraph=True, backend=get_compile_backend_name())


def _rel_cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return ((a - b).abs().max() / b.abs().max()).item(), torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def test_attn_layer_kernel_matches_the_composed_layer():
    x, moe = tar._tensors()
    at, w_o0 = _attn_tensors()
    w_os = [(w_o0.float() * (1.0 + r / WORLD) / G).to(torch.bfloat16) for r in range(WORLD)]
    hn = tb._rmsnorm(x, at["in_gamma3"].float().sum(0) - 1.0)
    group = [torch.tensor([[r // (WORLD // G)]], dtype=torch.int32) for r in range(WORLD)]
    local_ids = [(torch.arange(tar.E_L, dtype=torch.float32) + r * tar.E_L).reshape(1, tar.E_L) for r in range(WORLD)]
    outs = tdn._run(partial(_load, at, moe), [(x, hn, group[r], w_os[r], local_ids[r]) for r in range(WORLD)])

    assert all(torch.equal(o[7], o[1]) for o in outs), "the stacked-weights call (li = lt = 1) differs"
    h1_k = outs[0][0]
    assert all(torch.equal(o[0], h1_k) for o in outs) and all(torch.equal(o[1], outs[0][1]) for o in outs)
    mix = torch.zeros(N, H, dtype=torch.float64)
    for r, o in enumerate(outs):
        gi = int(group[r])
        mix[gi * R:(gi + 1) * R] += o[4].double()
    h1_ref = x + mix.float().to(torch.bfloat16)
    rel, cos = _rel_cos(h1_k.float(), h1_ref.float())
    print(f"WORLD={WORLD} h1 (attention mixer): rel {rel:.3e} cos {cos:.8f}")
    assert cos > 0.99999 and rel < 2e-2

    # cache rows written at the slots (kernel) vs forward_decode's K/V; the other rows unchanged
    valid = at["slots"].reshape(-1) < NB * BLK
    sl = at["slots"].reshape(-1)[valid].long()
    for name, idx, ref_idx in (("k", 2, 5), ("v", 3, 6)):
        flat = outs[0][idx].reshape(NB * BLK, D)
        rel, cos = _rel_cos(flat[sl].float(), outs[0][ref_idx][valid].float())
        untouched = torch.ones(NB * BLK, dtype=torch.bool)
        untouched[sl] = False
        same = torch.equal(flat[untouched], at[f"{name}_cache"].reshape(NB * BLK, D)[untouched])
        print(f"{name} cache rows: rel {rel:.3e} cos {cos:.8f}; other rows unchanged {same}")
        assert cos > 0.99999 and same

    parts = tdn._run(partial(tdn._load_moe, moe), [(h1_k, local_ids[r]) for r in range(WORLD)])
    y_ref = (h1_k + torch.stack([p.double() for p in parts]).sum(0).float().to(torch.bfloat16)).float()
    rel, cos = _rel_cos(outs[0][1].float(), y_ref)
    print(f"WORLD={WORLD} y (full layer, MoE on the kernel's h1): rel {rel:.3e} cos {cos:.8f}")
    assert cos > 0.9999 and rel < 2e-2
    # bf16 all-reduces: the same layer, the sums rounded in bf16 (vs the fp32-AR reference on the fp32-AR h1)
    assert all(torch.equal(o[8], outs[0][8]) for o in outs), "the bf16-AR y differs between ranks"
    rel_b, cos_b = _rel_cos(outs[0][8].float(), y_ref)
    # the same error size from the sums alone: the MoE partials rounded to bf16 and summed in bf16 in rank order
    acc = torch.zeros_like(h1_k)
    for p_ in parts:
        acc = (acc.float() + p_.float().to(torch.bfloat16).float()).to(torch.bfloat16)
    rel_e, _ = _rel_cos((h1_k + acc).float(), y_ref)
    print(f"WORLD={WORLD} y with bf16 all-reduces: rel {rel_b:.3e} cos {cos_b:.8f}; equal to the fp32-AR y "
          f"{int((outs[0][8] == outs[0][1]).sum())} of {outs[0][1].numel()}; host emulation (bf16 partials, "
          f"sequential bf16 sum) rel {rel_e:.3e}")
    assert cos_b > 0.998 and rel_b < 3 * max(rel_e, 1e-2)  # the error of bf16 sums, not a wrong layer

