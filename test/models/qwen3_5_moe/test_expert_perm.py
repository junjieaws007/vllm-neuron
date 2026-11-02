# SPDX-License-Identifier: Apache-2.0
"""Expert permutation for the bf16 MoE (VLLM_NEURON_BACKEND_QWEN35_EXPERT_PERM_MAP, eplb_static.load_perm_map), CPU:
- load_perm_map accepts a permutation per layer (or null) and rejects anything else; the shipped map is valid and covers
  exactly the layers the shipped 8-layer static EPLB map leaves out;
- the LPT packing (eplb_place with no replicas) places every expert once, 4 per rank, and lowers the max load per rank;
- the model's loaders under a permutation (built under the meta device, as the model builds them): the router keeps the
  checkpoint's column order, rank r's expert tensors are experts perm[4r:4r+4], and expert_local_ids holds their ids;
- routing equivalence: the routing is the contiguous placement's exactly (HF's tie order: the router is not permuted), each
  rank's local affinities (forward_prefill's get_local_expert_affinities by id) are the routing's columns of its experts,
  every routed (token, expert) pair lands on exactly one rank, and the MoE output summed over the ranks equals the
  contiguous placement's at every position (up to fp32 summation order);
- the decode side: the decoder layer's _local_expert_ids gives the permuted ids, and forward_decode (contiguous expert
  columns) refuses a permuted layer.

Run:
    pytest test/models/qwen3_5_moe/test_expert_perm.py -v
"""
import json
import os

import pytest
import torch
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.eplb_static import eplb_place, load_map, load_perm_map

R, E, H, I, K = 16, 64, 32, 8, 4  # ranks, experts (4 per rank), hidden, intermediate, top-k
EL = E // R
MAPS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "vllm_neuron", "model", "qwen3_5_moe", "eplb_maps")


def _counts(seed=0):
    g = torch.Generator().manual_seed(seed)
    c = (torch.rand(E, generator=g) * 100).tolist()
    for e in (0, 1, 2, 3):  # hot experts all on rank 0 in the contiguous placement
        c[e] = 2000.0
    return c


def _perm(seed=0):
    return eplb_place(_counts(seed), R, 0)


def test_lpt_permutation_balances():
    counts = _counts()
    p = _perm()
    assert sorted(p) == list(range(E)) and len(p) == R * EL
    load = lambda slots: max(sum(counts[e] for e in slots[r * EL:(r + 1) * EL]) for r in range(R))  # noqa: E731
    assert load(p) < load(list(range(E))) / 3
    assert sum(1 for r in range(R) if set(p[r * EL:(r + 1) * EL]) & {0, 1, 2, 3}) == 4, "hot experts on 4 ranks"


def test_load_perm_map(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"num_ranks": R, "num_experts": E, "slots_per_rank": EL, "layers": [None, _perm()]}))
    m = load_perm_map(str(f))
    assert m["layers"][0] is None and m["layers"][1] == _perm()
    bad = _perm()
    bad[0], bad[1] = bad[1], bad[1]  # an expert twice, one missing
    f.write_text(json.dumps({"num_ranks": R, "num_experts": E, "slots_per_rank": EL, "layers": [bad]}))
    with pytest.raises(AssertionError):
        load_perm_map(str(f))
    f.write_text(json.dumps({"num_ranks": R, "num_experts": E, "slots_per_rank": EL + 1,
                             "layers": [eplb_place(_counts(), R, R)]}))  # a replica map is not a permutation
    with pytest.raises(AssertionError):
        load_perm_map(str(f))


def test_shipped_perm_map_complements_the_eplb_map():
    p = load_perm_map(os.path.join(MAPS, "qwen3_5_397b_a17b_bf16_perm52_calib_long_r128.json"))
    q = load_map(os.path.join(MAPS, "qwen3_5_397b_a17b_bf16_keep8_calib_long_r128.json"))
    assert (p["num_ranks"], p["num_experts"], p["slots_per_rank"], len(p["layers"])) == (128, 512, 4, 60)
    perm_layers = {l for l, s in enumerate(p["layers"]) if s is not None}
    eplb_layers = {l for l, s in enumerate(q["layers"]) if s is not None}
    assert len(perm_layers) == 52 and perm_layers.isdisjoint(eplb_layers) and perm_layers | eplb_layers == set(range(60))


class _TP:
    world_size = R


def _experts_standin(perm, rank):
    """Qwen3_5MoeExperts with what _setup_weight_loaders reads (the real __init__ needs a process group)."""
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeExperts, Qwen3_5MoeRMSNorm

    ex = Qwen3_5MoeExperts.__new__(Qwen3_5MoeExperts)
    nn.Module.__init__(ex)
    ex.expert_perm, ex.eplb_slots, ex.shared_dp = perm, 0, False
    ex.ep_rank, ex.ep_degree, ex.tp_degree, ex.tp_group = rank, R, 1, _TP()
    ex.total_num_experts, ex.num_local_experts, ex.hidden_size, ex.intermediate_size_per_rank = E, EL, H, I
    ex.shared_intermediate_size_per_rank = 2
    ex.post_attention_layernorm = Qwen3_5MoeRMSNorm(H, 1e-6, torch.bfloat16)
    ex.router_weight = nn.Parameter(torch.empty(H, E, dtype=torch.bfloat16))
    ex.gate_up_proj_weight = nn.Parameter(torch.empty(EL, H, 2 * I))
    ex.down_proj_weight = nn.Parameter(torch.empty(EL, I, H))
    if perm is not None:
        ex.expert_local_ids = nn.Parameter(torch.empty(EL, dtype=torch.int32), requires_grad=False)
    ex.shared_gate_up_proj_weight = nn.Parameter(torch.empty(H, 4))
    ex.shared_down_proj_weight = nn.Parameter(torch.empty(2, H))
    with torch.device("meta"):  # as the model is built: the loaders must still give real values
        ex._setup_weight_loaders()
    return ex


def _checkpoint(seed=0):
    g = torch.Generator().manual_seed(seed)
    router = (torch.randn(E, H, generator=g) * 0.5).to(torch.bfloat16)  # mlp.gate.weight [E, H]
    gu = torch.randn(E, 2 * I, H, generator=g) * 0.1  # fused experts.gate_up_proj [E, 2I, H]
    dn = torch.randn(E, H, I, generator=g) * 0.1  # fused experts.down_proj [E, H, I]
    return router, gu, dn


def _load(ex, ckpt):
    from vllm_neuron.utils.weight_loader import get_weight_loader

    router, gu, dn = ckpt
    return (get_weight_loader(ex.router_weight).load([router], ex.ep_rank),
            get_weight_loader(ex.gate_up_proj_weight).load([gu], ex.ep_rank),
            get_weight_loader(ex.down_proj_weight).load([dn], ex.ep_rank))


@pytest.mark.parametrize("rank", [0, 5, 15])
def test_loaders_under_a_permutation(rank):
    from vllm_neuron.utils.weight_loader import get_weight_loader

    ckpt = _checkpoint()
    p = _perm()
    w0, gu0, dn0 = _load(_experts_standin(None, rank), ckpt)
    ex = _experts_standin(p, rank)
    w, gu, dn = _load(ex, ckpt)
    assert torch.equal(w, ckpt[0].T.contiguous()) and torch.equal(w, w0), "the router keeps the checkpoint's columns"
    ids = p[rank * EL:(rank + 1) * EL]
    assert get_weight_loader(ex.expert_local_ids).load([ckpt[0]], rank).tolist() == ids
    for j, e in enumerate(ids):  # local expert j = global expert ids[j], as the contiguous loader of rank e // EL gives it
        _, gu_e, dn_e = _load(_experts_standin(None, e // EL), ckpt)
        assert torch.equal(gu[j], gu_e[e % EL]) and torch.equal(dn[j], dn_e[e % EL])
    assert torch.equal(gu0, _load(_experts_standin(list(range(E)), rank), ckpt)[1]), "identity perm = contiguous"


def _route(x, router_w):
    """NF.router as the model calls it (bf16, softmax before top-k), scattered [T, E] affinities."""
    import vllm_neuron.functional as NF
    from vllm_neuron.functional.moe.router import RouterComputationOrder

    return NF.router(hidden_states=x, router_weights=router_w, top_k=K, activation="softmax",
                     computation_dtype=torch.bfloat16,
                     router_computation_order=RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER).float()


def _moe(x, aff_local, rank_weights):
    """Each rank's local experts on its local affinities [T, E_L] (fp32), summed over the ranks (the MoE reduce)."""
    out = torch.zeros(x.shape[0], H)
    for (gu, dn), a in zip(rank_weights, aff_local):
        for j in range(EL):
            h = x.float() @ gu[j]
            out += ((torch.nn.functional.silu(h[:, :I]) * h[:, I:]) @ dn[j]) * a[:, j:j + 1]
    return out


def test_routing_and_output_equal_the_contiguous_placement():
    import vllm_neuron.functional as NF
    from vllm_neuron.utils.weight_loader import get_weight_loader

    ckpt = _checkpoint(1)
    p = _perm(1)
    x = torch.randn(512, H, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    ref_ranks, perm_ranks, ref_aff, perm_aff = [], [], [], []
    seen = torch.zeros(x.shape[0], E)
    for r in range(R):
        w0, gu, dn = _load(_experts_standin(None, r), ckpt)
        ref_ranks.append((gu, dn))
        ex = _experts_standin(p, r)
        w, gu, dn = _load(ex, ckpt)
        perm_ranks.append((gu, dn))
        aff = _route(x, w)
        ref_aff.append(_route(x, w0)[:, r * EL:(r + 1) * EL])
        ids = get_weight_loader(ex.expert_local_ids).load([ckpt[0]], r)
        loc = NF.get_local_expert_affinities(aff, ids)  # forward_prefill's selection for a permuted layer
        perm_aff.append(loc)
        assert torch.equal(loc, aff[:, ids.long()])
        seen[:, ids.long()] += (loc != 0).float()
    full = _route(x, _load(_experts_standin(None, 0), ckpt)[0])
    assert torch.equal(seen, (full != 0).float()), "every routed (token, expert) pair on exactly one rank"
    out_ref, out_perm = _moe(x, ref_aff, ref_ranks), _moe(x, perm_aff, perm_ranks)
    torch.testing.assert_close(out_perm, out_ref, rtol=1e-5, atol=1e-6)  # every position (fp32 summation order only)


def test_decode_side_takes_the_permuted_ids():
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeDecoderLayer, Qwen3_5MoeExperts
    from vllm_neuron.utils.weight_loader import get_weight_loader

    p = _perm()
    ex = _experts_standin(p, 5)
    ex.expert_local_ids = nn.Parameter(get_weight_loader(ex.expert_local_ids).load([_checkpoint()[0]], 5),
                                       requires_grad=False)
    layer = Qwen3_5MoeDecoderLayer.__new__(Qwen3_5MoeDecoderLayer)
    nn.Module.__init__(layer)
    layer.mlp = nn.Module()
    layer.mlp.experts = ex
    got = layer._local_expert_ids(torch.tensor([5]), "cpu")
    assert got.dtype == torch.float32 and got.tolist() == [[float(e) for e in p[5 * EL:6 * EL]]]
    with pytest.raises(AssertionError, match="contiguous expert columns"):
        Qwen3_5MoeExperts.forward_decode(ex, torch.zeros(1, H, dtype=torch.bfloat16), torch.tensor([5]))
