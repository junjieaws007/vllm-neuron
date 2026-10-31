# SPDX-License-Identifier: Apache-2.0
"""DeltaNet value-head column split at TP128 (LNC-1 on trn2.48xlarge) (CPU).

Qwen3.5 has 64 value heads and 16 key heads. At TP128 the head_v_dim columns of each value head
are split across 2 consecutive ranks. Rank 2j + i holds columns [i * Dv / 2, (i + 1) * Dv / 2)
of head j: its V channels of in_proj_qkv and conv1d, its rows of in_proj_z, its columns of
out_proj and of the gated-norm weight. Both ranks load the per-head in_proj_a/b, dt_bias and
A_log of head j. The gated norm all-reduces the sum of squares over the 2 ranks of the head.
The tests drive the real Qwen3_5MoeGatedDeltaNet._init_projections, _setup_weight_loaders, _in_proj, _out_proj
and _gated_norm. The 4 input projections load into one w_in [H, conv_dim + Dv + 2] per rank and out_proj into
w_out [Dv, H]; each block of w_in / w_out must be the shard that the separate parameter held.

Run:
    pytest test/models/qwen3_5_moe/test_deltanet_v_split.py -v
"""
import operator

import pytest
import torch
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet, Qwen3_5MoeRMSNormGated
from vllm_neuron.utils.weight_loader import get_weight_loader

NK, NV, DK, DV, H, KS = 16, 64, 4, 8, 8, 4  # real head counts, small dims
EPS = 1e-6
PER_HEAD = ["in_proj_b", "in_proj_a", "dt_bias", "A_log"]


def _deltanet(world_size, head_v_dim=DV):
    """A GatedDeltaNet with the attributes that __init__ derives, built by the same rules."""
    la = Qwen3_5MoeGatedDeltaNet.__new__(Qwen3_5MoeGatedDeltaNet)
    nn.Module.__init__(la)
    la.num_k_heads, la.num_v_heads, la.head_k_dim = NK, NV, DK
    la.world_size = world_size
    la.key_dim, la.value_dim = NK * DK, NV * head_v_dim
    la.head_v_dim_full = head_v_dim
    if world_size <= NV:
        la.num_v_heads_per_rank, la.num_v_splits = NV // world_size, 1
        la.head_v_dim = head_v_dim
    else:
        la.num_v_heads_per_rank, la.num_v_splits = 1, world_size // NV
        la.head_v_dim = head_v_dim // la.num_v_splits
    la.value_dim_per_rank = la.num_v_heads_per_rank * la.head_v_dim
    la.num_k_heads_per_rank = max(1, NK // world_size)
    la.key_dim_per_rank = la.num_k_heads_per_rank * DK
    la.v_split_group = None
    conv_dim = la.key_dim_per_rank * 2 + la.value_dim_per_rank
    la.hidden_size, la.conv_dim_per_rank = H, conv_dim
    la._init_projections(torch.float32)
    la.conv1d = nn.Conv1d(conv_dim, conv_dim, KS, groups=conv_dim, bias=False)
    la.dt_bias = nn.Parameter(torch.ones(la.num_v_heads_per_rank))
    la.A_log = nn.Parameter(torch.zeros(la.num_v_heads_per_rank))
    la.norm = Qwen3_5MoeRMSNormGated(la.head_v_dim, eps=EPS, dtype=torch.bfloat16)
    la._setup_weight_loaders()
    return la


@pytest.fixture(scope="module")
def ckpt():
    torch.manual_seed(42)
    conv_dim = 2 * NK * DK + NV * DV
    return {
        "in_proj_qkv": torch.randn(conv_dim, H),
        "conv1d": torch.randn(conv_dim, 1, KS),
        "in_proj_z": torch.randn(NV * DV, H),
        "in_proj_b": torch.randn(NV, H),
        "in_proj_a": torch.randn(NV, H),
        "dt_bias": torch.randn(NV),
        "A_log": torch.randn(NV),
        "out_proj": torch.randn(H, NV * DV),
        "norm": torch.randn(DV),
    }


class _Slice:
    """Minimal stand-in for a safetensors PySafeSlice: get_shape() and indexing."""

    def __init__(self, t):
        self.t = t

    def get_shape(self):
        return list(self.t.shape)

    def __getitem__(self, idx):
        return self.t[idx]


IN_PROJ = Qwen3_5MoeGatedDeltaNet.CHECKPOINT_KEYS["w_in"]


def _load_fused(la, ckpt, rank):
    """w_in and w_out of rank, from the checkpoint tensors that load_weights maps to them."""
    return {name: get_weight_loader(getattr(la, name)).load([_Slice(ckpt[k.removesuffix(".weight")]) for k in keys],
                                                            rank)
            for name, keys in Qwen3_5MoeGatedDeltaNet.CHECKPOINT_KEYS.items()}


def _load(la, name, ckpt, rank):
    """The rank's shard of a checkpoint tensor; for the 4 input projections and out_proj, the block of w_in / w_out
    that holds it, in the [out, in] layout of the separate nn.Linear weight."""
    if f"{name}.weight" in IN_PROJ:
        w_in = _load_fused(la, ckpt, rank)["w_in"]
        i = IN_PROJ.index(f"{name}.weight")
        c0 = sum(la.in_proj_cols[:i])
        return w_in[:, c0:c0 + la.in_proj_cols[i]].t()
    if name == "out_proj":
        return _load_fused(la, ckpt, rank)["w_out"].t()
    param = getattr(la, name)
    param = param.weight if isinstance(param, nn.Module) else param
    # A parameter without a loader (the TP64 norm weight) gets the identity loader: the full tensor.
    return get_weight_loader(param).load([_Slice(ckpt[name])], rank)


def _half(i):
    return slice(i * DV // 2, (i + 1) * DV // 2)


def test_tp64_has_no_v_split():
    la = _deltanet(64)
    assert (la.num_v_heads_per_rank, la.num_v_splits, la.head_v_dim) == (1, 1, DV)


@pytest.mark.parametrize("name", PER_HEAD)
def test_tp128_per_head_params_are_the_tp64_shard(ckpt, name):
    la64, la128 = _deltanet(64), _deltanet(128)
    assert (la128.num_v_heads_per_rank, la128.num_v_splits, la128.head_v_dim) == (1, 2, DV // 2)
    for j in (0, 1, 31, 63):
        ref = _load(la64, name, ckpt, j)
        for i in (0, 1):
            assert torch.equal(_load(la128, name, ckpt, 2 * j + i), ref), (name, j, i)


@pytest.mark.parametrize("name", ["in_proj_qkv", "conv1d"])
def test_tp128_qkv_and_conv_hold_the_q_k_and_v_columns(ckpt, name):
    """Q and K are the TP64 shard. V is the rank's half of the TP64 V shard."""
    la64, la128 = _deltanet(64), _deltanet(128)
    for j in (0, 1, 31, 63):
        ref = _load(la64, name, ckpt, j)
        q_k, v = ref[:2 * DK], ref[2 * DK:]
        for i in (0, 1):
            got = _load(la128, name, ckpt, 2 * j + i)
            assert torch.equal(got, torch.cat([q_k, v[_half(i)]])), (name, j, i)


@pytest.mark.parametrize("name,dim", [("in_proj_z", 0), ("out_proj", 1), ("norm", 0)])
def test_tp128_split_params_are_half_of_the_tp64_shard(ckpt, name, dim):
    la64, la128 = _deltanet(64), _deltanet(128)
    for j in (0, 1, 31, 63):
        ref = _load(la64, name, ckpt, j)
        for i in (0, 1):
            got = _load(la128, name, ckpt, 2 * j + i)
            assert torch.equal(got, ref.narrow(dim, i * DV // 2, DV // 2)), (name, j, i)


def test_out_proj_sum_over_ranks_is_unchanged(ckpt):
    """sum_r out_proj_r(o_r) at TP128 equals the TP64 sum, so the all-reduce result does not change."""
    torch.manual_seed(42)
    o = torch.randn(NV, DV)  # per-head outputs; rank 2j + i holds the half i of head j
    la64, la128 = _deltanet(64), _deltanet(128)
    s64 = sum(_load(la64, "out_proj", ckpt, r) @ o[r] for r in range(64))
    s128 = sum(_load(la128, "out_proj", ckpt, r) @ o[r // 2, _half(r % 2)] for r in range(128))
    assert torch.allclose(s64, s128, atol=1e-4)


class _PairSum:
    """A 2-rank v_split_group stand-in: all_reduce adds the partner's tensor."""

    def __init__(self, partner):
        self.partner = partner

    def all_reduce(self, x):
        return x + self.partner


@pytest.mark.parametrize("use_kernel_sumsq", [False, True], ids=["xla_sumsq", "kernel_sumsq"])
def test_gated_norm_split_matches_full_head_norm(use_kernel_sumsq):
    """The 2 split halves of _gated_norm give Qwen3_5MoeRMSNormGated of the full head (Dv 128, bf16)."""
    torch.manual_seed(42)
    dv, n = 128, 64
    o = (torch.randn(n, dv) * 3).to(torch.bfloat16)
    z = torch.randn(n, dv).to(torch.bfloat16)
    weight = (1 + 0.1 * torch.randn(dv)).to(torch.bfloat16)
    full = Qwen3_5MoeRMSNormGated(dv, eps=EPS, dtype=torch.bfloat16)
    full.weight.data.copy_(weight)
    ref = full(o, z)

    # The decode kernel computes the local sum of squares from fp32(bf16 o), as _gated_norm does.
    sumsq = [o[:, h * dv // 2:(h + 1) * dv // 2].float().pow(2).sum(-1, keepdim=True) for h in (0, 1)]
    halves = []
    for i in (0, 1):
        la = _deltanet(128, head_v_dim=dv)
        cols = slice(i * dv // 2, (i + 1) * dv // 2)
        la.norm.weight.data.copy_(weight[cols])
        la.v_split_group = _PairSum(sumsq[1 - i])
        local = sumsq[i] if use_kernel_sumsq else None
        halves.append(la._gated_norm(o[:, cols], z[:, cols], local_sumsq=local))
    got = torch.cat(halves, dim=-1)
    assert got.dtype == torch.bfloat16
    # Only the fp32 summation order differs from the full-head norm: allow a 1-ulp bf16 change.
    torch.testing.assert_close(got.float(), ref.float(), rtol=8e-3, atol=1e-5)
    assert (got == ref).float().mean() > 0.99


def test_gated_norm_without_split_is_the_module_norm():
    torch.manual_seed(42)
    la = _deltanet(64)
    o = torch.randn(4, DV).to(torch.bfloat16)
    z = torch.randn(4, DV).to(torch.bfloat16)
    assert torch.equal(la._gated_norm(o, z), la.norm(o, z))


@pytest.mark.parametrize("tp", [32, 64, 128])
def test_fused_projections_match_the_separate_linears(ckpt, tp):
    """w_in / w_out have the parameter shapes and bytes of the 4 in_proj nn.Linear weights and out_proj, and
    _in_proj / _out_proj give their outputs on the same shards."""
    la = _deltanet(tp)
    conv_dim, dv, nv = la.conv_dim_per_rank, la.value_dim_per_rank, la.num_v_heads_per_rank
    assert la.w_in.shape == (H, conv_dim + dv + 2 * nv) and la.w_out.shape == (dv, H)
    assert la.w_in.numel() == H * (conv_dim + dv + 2 * nv) and la.w_out.numel() == dv * H
    x = torch.randn(3, 2, H)
    o = torch.randn(3, 2, dv)
    for r in (0, 1, tp - 1):
        fused = _load_fused(la, ckpt, r)
        la.w_in.data, la.w_out.data = fused["w_in"], fused["w_out"]
        got = la._in_proj(x)
        for i, name in enumerate(n.removesuffix(".weight") for n in IN_PROJ):
            ref = torch.nn.functional.linear(x, _load(la, name, ckpt, r))
            assert torch.allclose(got[i], ref, rtol=1e-5, atol=1e-5), (tp, r, name)
        ref = torch.nn.functional.linear(o.float(), _load(la, "out_proj", ckpt, r))
        assert torch.allclose(la._out_proj(o), ref, rtol=1e-5, atol=1e-5), (tp, r)


def test_in_proj_runs_one_matmul_per_projection_on_weight_slices():
    """_in_proj multiplies x by each projection's column block of w_in (4 matmuls). One matmul on the whole w_in
    followed by slices of its output columns lost accuracy on trn2 for Qwen3.6-35B-A3B at TP32 (514 output columns
    per rank, 1-column b and a): teacher-forced top-1 vs CPU fp32 98.6% -> 90.2% (bisected to dd949a4042)."""
    la = _deltanet(64)

    class InProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.la = la

        def forward(self, x):
            return self.la._in_proj(x)

    gm = torch.fx.symbolic_trace(InProj())
    matmuls = [
        n
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target is torch.matmul
    ]
    assert len(matmuls) == 4
    # Each matmul's right operand is a column slice of w_in, not the whole weight.
    for n in matmuls:
        assert n.args[1].op == "call_function" and n.args[1].target is operator.getitem
