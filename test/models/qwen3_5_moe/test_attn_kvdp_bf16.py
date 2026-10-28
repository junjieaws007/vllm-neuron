# SPDX-License-Identifier: Apache-2.0
"""KV data parallel decode attention (attn_mixer_rows kvdp) vs the row-group attention, in qwen35_attn_layer_kernel_bf16
on the LNC1 ranks with zero MoE down weights (y = h1: the attention mixer alone). The bf16 (trn2) twin of
test_attn_kvdp.py.

TP128 layout as test_attn_layer_kernel_bf16: G = 4 row groups of R = 32 rows, rank r in group r // 32 holds q head
r % 32; q heads 16 j .. 16 j + 15 share kv head j. With KVDP the 16 ranks of a group that share a kv head (a kv_mesh
tuple) all-to-all their q heads; rank r runs the attention of rows (r % 16) * 2 .. + 1 of its group with the 16 q
heads, and the outputs go back by a second all-to-all. Each rank has its own q weights (the q columns of w_qkv scaled
per rank), so a q-head mix-up shows; K / V weights and caches are the same on all ranks, as for the ranks of one kv
head. Checks: h1 with KVDP vs h1 without, per rank (the same math per (row, q head): expected equal or within bf16
rounding of the summation order), and the cache rows written (the K / V write is unchanged).
Needs trn2 at LNC-1 (NEURON_LOGICAL_NC_CONFIG=1 NEURON_RT_VIRTUAL_CORE_SIZE=1 NEURON_RT_NUM_CORES=128) and nkilib with
KVDP for d_head > 128 (78abdb30).
"""
import os
import sys
from functools import partial

import torch

sys.path.insert(0, os.path.dirname(__file__))
import test_attn_layer_kernel_bf16 as tal  # noqa: E402
import test_dn_layer_kernel_bf16 as tdn  # noqa: E402

WORLD = tal.WORLD
N, G, R, H, D, BLK, NBLK, NB = tal.N, tal.G, tal.R, tal.H, tal.D, tal.BLK, tal.NBLK, tal.NB
KV = 16  # q heads per kv head (Qwen3.5: 32 q heads, 2 kv heads per row group of 32 ranks)
B_A = R // KV  # rows per rank in the KVDP attention
A2A = os.environ.get("KVDP_A2A", "1") == "1"  # all_to_all collectives (0: all_gather + slice)


class _Layer(torch.nn.Module):
    def __init__(self, at, moe):
        super().__init__()
        for k, v in {**at, **moe}.items():
            if k != "w_qkv":  # per rank: a forward input
                self.register_buffer(k, v, persistent=False)
        for k in ("k", "v"):
            for arm in ("rg", "kv"):
                self.register_buffer(f"{k}_cache_{arm}", at[f"{k}_cache"].clone(), persistent=False)
        self.register_buffer("wd0", torch.zeros_like(moe["wd"]), persistent=False)
        self.register_buffer("sh_d0", torch.zeros_like(moe["sh_d"]), persistent=False)
        self.mesh = (tuple(range(WORLD)),)
        self.kv_mesh = tuple(tuple(range(s, s + KV)) for s in range(0, WORLD, KV))

    def forward(self, x, g, w_qkv, w_o, local_ids, rank):
        import vllm_neuron.functional as NF
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from vllm_neuron.model.qwen3_5_moe.attn_layer_kernel import qwen35_attn_layer_kernel_bf16
        from vllm_neuron.model.qwen3_5_moe.model_bf16 import decode_rope_tables

        gi = g.reshape(-1)[:1].to(torch.int64)
        rows = lambda t: t.reshape(G, R, *t.shape[1:]).index_select(0, gi).reshape(R, *t.shape[1:])  # noqa: E731
        pos_g = rows(self.pos.reshape(N, 1)).reshape(1, R)
        cos_k, sin_k = decode_rope_tables(rows(self.cos_hf), rows(self.sin_hf), R, 1, torch.bfloat16)
        mask = NF.gen_attention_decode_mask(pos_ids=pos_g.to(torch.float32), bs=R, q_head=1, s_active=1,
                                            s_prior=NBLK * BLK, start_pos=None, block_len=BLK)
        bt_g = rows(self.bt)
        # this rank's KVDP slice of the group: rows kr * B_A .. of the group
        kr = rank.reshape(-1)[:1].to(torch.int64) % KV
        sub = lambda t: t.reshape(KV, B_A, *t.shape[1:]).index_select(0, kr).reshape(B_A, *t.shape[1:])  # noqa: E731
        bt_kv = sub(bt_g)
        mask_kv = NF.gen_attention_decode_mask(pos_ids=sub(pos_g.reshape(R, 1)).reshape(1, B_A).to(torch.float32),
                                               bs=B_A, q_head=KV, s_active=1, s_prior=NBLK * BLK, start_pos=None,
                                               block_len=BLK)
        kvdp_rank = kr.to(torch.uint32).reshape(1)
        qn1 = (1.0 + self.qn_w).view(D, 1)
        kn1 = (1.0 + self.kn_w).view(D, 1)
        args = (self.in_gamma3, w_qkv, self.w_gate, w_o, qn1, kn1, self.kn_w.reshape(1, D), self.cos_hf, self.sin_hf,
                cos_k, sin_k, bt_g, mask)

        def kernel(kc, vc, **kw):
            return wrap_nki(qwen35_attn_layer_kernel_bf16)[1](
                x, *args, kc, vc, self.slots, g, self.gamma3, self.router_w, local_ids, self.wgu, self.wd0,
                self.sh_gu, self.sh_d0, self.sh_g, tp_mesh=self.mesh, softmax_scale=D ** -0.5, top_k=tdn.TOP_K, **kw)

        h1_rg, kc_rg, vc_rg = kernel(self.k_cache_rg, self.v_cache_rg)
        h1_kv, kc_kv, vc_kv = kernel(self.k_cache_kv, self.v_cache_kv, kv_mesh=self.kv_mesh, kvdp_rank=kvdp_rank,
                                     bt_kv=bt_kv, mask_kv=mask_kv, kv_a2a=A2A)
        return h1_rg, h1_kv, kc_rg, kc_kv, vc_rg, vc_kv


def _load(at, moe):
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(_Layer(at, moe).to("neuron:0"), fullgraph=True, backend=get_compile_backend_name())


def test_attn_kvdp_bf16_matches_the_row_group_attention():
    assert WORLD % (G * KV) == 0 and WORLD // G == 2 * KV, "row groups of 2 kv heads x 16 q heads"
    x, moe = tdn._moe_tensors()
    at, w_o0 = tal._attn_tensors()
    w_os = [(w_o0.float() * (1.0 + r / WORLD) / G).to(torch.bfloat16) for r in range(WORLD)]
    w_qkvs = []
    for r in range(WORLD):  # distinct q head per rank, shared K / V
        w = at["w_qkv"].clone()
        w[:, :D] = (w[:, :D].float() * (0.5 + (r % (WORLD // G)) / (WORLD // G))).to(torch.bfloat16)
        w_qkvs.append(w)
    group = [torch.tensor([[r // (WORLD // G)]], dtype=torch.int32) for r in range(WORLD)]
    local_ids = tdn._local_ids()
    ranks = [torch.tensor([r], dtype=torch.int32) for r in range(WORLD)]
    outs = tdn._run(partial(_load, at, moe),
                    [(x, group[r], w_qkvs[r], w_os[r], local_ids[r], ranks[r]) for r in range(WORLD)])

    h1_rg, h1_kv = outs[0][0], outs[0][1]
    assert all(torch.equal(o[0], h1_rg) and torch.equal(o[1], h1_kv) for o in outs), "h1 differs between ranks"
    same = int((h1_kv == h1_rg).sum())
    rel, cos = tal._rel_cos(h1_kv.float(), h1_rg.float())
    print(f"WORLD={WORLD} KVDP{KV} a2a={A2A} h1 vs row groups: equal {same} of {h1_rg.numel()}; rel {rel:.3e} cos {cos:.8f}")
    assert cos > 0.99999 and rel < 1e-2
    for name, i in (("k", 2), ("v", 4)):
        eq = all(torch.equal(o[i], o[i + 1]) for o in outs)
        print(f"{name} cache after the step, KVDP vs row groups: equal on every rank {eq}")
        assert eq
