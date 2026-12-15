# SPDX-License-Identifier: Apache-2.0
"""
Qwen3.5 MoE BF16 Implementation
======================================

Differences from Qwen3 MoE:
- 512 routed experts (10 active per token) + 1 shared expert per layer
- Hybrid attention (layer_types): full_attention layers use standard GQA,
  linear_attention layers use Gated DeltaNet (TODO: implement when Neuron supports it;
  currently falls back to full attention for all layers)
- Larger vocabulary (248320)
- shared_expert_intermediate_size field

Supported parallelism: TP, SP, EP.
"""

import logging
import math

import nki.language as nl
import torch
from torch import nn
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn

from vllm_neuron.model.interfaces import SupportsEncoderWarmup, SupportsMRoPE
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec, paged_slot_indices
from vllm_neuron.model.qwen3_5_moe.deltanet_state_cache import DeltaNetStateSpec, DeltaNetStateLayerSpec
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    get_weight_loader,
    last_dim_padding_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from transformers import PretrainedConfig
from vllm_neuron.model.neuron_config import NeuronConfig, EncoderNeuronConfig
from vllm_neuron.model.qwen3_vl.vision_encoder_bf16 import Qwen3VLVisionModel
from vllm_neuron.model.qwen3_vl.model_common import Qwen3VLGenerationMixin, _vision_pack_buffers
# The Qwen3-VL vision helpers above build the packed encoder inputs.

from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    RouterActFnType,
)
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation

import os

from vllm_neuron import envs
_DEBUG_DELTANET = os.environ.get("DEBUG_DELTANET", "")
_DEBUG_DECODE = os.environ.get("DEBUG_DECODE", "")
_DEBUG_DIR = "/home/hnchn/debug_tensors"


def _dbg(label, tensor, rank=None):
    """Save tensor stats and dump rank 0 tensors to disk for comparison."""
    if not _DEBUG_DELTANET:
        return
    t = tensor.float()
    prefix = f"[rank={rank}] " if rank is not None else ""
    print(f"  {prefix}{label}: shape={list(tensor.shape)} mean={t.mean():.6f} std={t.std():.6f} max={t.abs().max():.6f}")
    if rank == 0:
        os.makedirs(_DEBUG_DIR, exist_ok=True)
        torch.save(tensor.detach().cpu().clone(), os.path.join(_DEBUG_DIR, f"rank0_{label}.pt"))
    # Save all ranks' out_proj for all_reduce verification
    if "out_proj" in label or "norm" in label or "delta_rule" in label:
        os.makedirs(_DEBUG_DIR, exist_ok=True)
        torch.save(tensor.detach().cpu().clone(), os.path.join(_DEBUG_DIR, f"rank{rank}_{label}.pt"))

from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.parallel.neuron_parallel_state import (
    get_neuron_ep_degree,
    get_neuron_ep_rank,
    get_neuron_ep_tp_group,
    shard_select,
)

from .config import Qwen3_5MoeConfig
from .weight_loaders_bf16 import (
    deltanet_conv_weight_loader,
    deltanet_qkv_weight_loader,
    expert_gate_up_weight_loader,
    expert_down_weight_loader,
    shared_expert_gate_up_weight_loader,
    shared_expert_down_weight_loader,
)
from vllm_neuron.functional.moe.router import RouterComputationOrder
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

# The fp8 KV cache clamp is the largest finite value of the fp8 type of the target: 240 on trn2 (e4m3), 448 on
# trn3 (e4m3fn). A value above 240 does not fit in the trn2 e4m3 type.
FP8_KV_MAX = FP8_CLAMP_MAX
# The fp8 KV cache has one static K / V scale of 1.0. The XLA cache write only clamps and casts, the decode kernels get
# k_scale = v_scale = 1.0, and the prefill reads cast the e4m3 values to bf16. These are exact only at scale 1.0, so
# check_fp8_kv_scale refuses any other scale.
FP8_KV_SCALE = 1.0
_KV_SCALE_SUFFIXES = (".k_scale", ".v_scale", ".kv_scale")

logger = logging.getLogger(__name__)


def check_fp8_kv_scale(checkpoint_path: str | None, calculate_kv_scales: bool = False) -> None:
    """Make sure that an fp8 KV cache can use the static scale FP8_KV_SCALE (1.0). Raise ValueError if
    --calculate-kv-scales is set, if the checkpoint config.json declares a kv_cache_scheme, or if the checkpoint has a
    k_scale / v_scale / kv_scale tensor with a value other than 1.0. A path without config.json or safetensors is
    not examined."""
    if calculate_kv_scales:
        raise ValueError(
            "Qwen3.5 fp8 KV cache has only a static K / V scale of 1.0, but calculate_kv_scales is set. "
            "Remove --calculate-kv-scales.")
    if not checkpoint_path or not os.path.isdir(checkpoint_path):
        return
    import json

    from safetensors import safe_open

    cfg_path = os.path.join(checkpoint_path, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path) as fh:
            cfg = json.load(fh)
        for c in (cfg, cfg.get("text_config") or {}):
            scheme = (c.get("quantization_config") or {}).get("kv_cache_scheme")
            if scheme:
                raise ValueError(
                    f"The checkpoint declares kv_cache_scheme {scheme}. Qwen3.5 fp8 KV cache has only a static scale "
                    f"of 1.0. Use --kv-cache-dtype auto with this checkpoint.")
    index = os.path.join(checkpoint_path, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as fh:
            weight_map = json.load(fh)["weight_map"]
    else:
        files = sorted(f for f in os.listdir(checkpoint_path) if f.endswith(".safetensors"))
        weight_map = {}
        for f in files:
            with safe_open(os.path.join(checkpoint_path, f), framework="pt", device="cpu") as st:
                weight_map.update({k: f for k in st.keys()})
    for name, f in sorted(weight_map.items()):
        if not name.endswith(_KV_SCALE_SUFFIXES):
            continue
        with safe_open(os.path.join(checkpoint_path, f), framework="pt", device="cpu") as st:
            value = st.get_tensor(name).float()
        if not bool((value == FP8_KV_SCALE).all()):
            raise ValueError(
                f"The checkpoint has the KV cache scale {name} = {value.flatten()[:4].tolist()}. Qwen3.5 fp8 KV cache "
                f"has only a static scale of {FP8_KV_SCALE}. Use --kv-cache-dtype auto with this checkpoint.")


# =============================================================================
# Section 1: RMS Normalization
# =============================================================================


class Qwen3_5MoeRMSNorm(nn.Module):
    """RMS Normalization."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        out = (1.0 + self.weight.float()) * hidden_states
        # out_fp32: the final norm before an fp32 LM head (VLLM_NEURON_BACKEND_QWEN35_LM_HEAD_FP32) keeps fp32 rows.
        return out if getattr(self, "out_fp32", False) else out.to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding
# =============================================================================


def apply_mask_to_padding_states(hidden_states, attention_mask):
    """Zero out hidden states at padding positions.

    Prevents padding tokens from corrupting DeltaNet conv/recurrent state during prefill.
    attention_mask: [batch, seq] with 1 for real tokens, 0 for padding.

    NOTE: HF guards this with `attention_mask.shape[0] > 1` because on GPU only
    multi-sequence batches are padded (a single sequence runs at its exact length).
    Neuron pads a *single* sequence to a static-shape bucket (batch=1), so we drop the
    batch>1 guard to also mask batch=1 padding — a deliberate, Neuron-specific deviation.
    """
    if attention_mask is not None and attention_mask.shape[1] > 1:
        dtype = hidden_states.dtype
        hidden_states = hidden_states * attention_mask[:, :, None].to(dtype)
    return hidden_states


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(0)
    sin = sin.unsqueeze(0)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_rot = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_rot = (k_rot * cos) + (rotate_half(k_rot) * sin)
    q_embed = torch.cat([q_rot, q_pass], dim=-1)
    k_embed = torch.cat([k_rot, k_pass], dim=-1)
    return q_embed, k_embed


def replicated_shard_loader(base: SafetensorsWeightLoader, num_replicas: int) -> SafetensorsWeightLoader:
    # Ranks r * num_replicas .. (r + 1) * num_replicas - 1 load shard r of base.
    if num_replicas == 1:
        return base
    return SafetensorsWeightLoader(transform=lambda slices, rank: base.load(slices, rank // num_replicas))


def split_column_loader(cols: int, num_splits: int) -> SafetensorsWeightLoader:
    # Load columns [i * cols, (i + 1) * cols) of a 1D tensor on rank r, with i = r % num_splits.
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: slices[0][(rank % num_splits) * cols:(rank % num_splits + 1) * cols]
    )


def split_qkv_gate_loader(
    base: SafetensorsWeightLoader, heads_per_rank: int, head_dim: int, part: str
) -> SafetensorsWeightLoader:
    # base loads this rank's fused [H, Q | K | V] with Q = [query | gate] per head (the HF q_proj layout).
    # part "qkv" gives the contiguous [H, query | K | V] (the decode kernel's W_qkv), "gate" the [H, gate].
    # The two parameters together hold the same bytes as the fused one.
    q_size = heads_per_rank * head_dim

    def transform(slices: list, rank: int) -> torch.Tensor:
        full = base.load(slices, rank)
        qg = full[:, :2 * q_size].reshape(full.shape[0], heads_per_rank, 2, head_dim)
        if part == "gate":
            return qg[:, :, 1, :].reshape(full.shape[0], q_size).contiguous()
        return torch.cat([qg[:, :, 0, :].reshape(full.shape[0], q_size), full[:, 2 * q_size:]], dim=1).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def modulo_shard_loader(base: SafetensorsWeightLoader, num_shards: int) -> SafetensorsWeightLoader:
    # Rank r loads shard r % num_shards of base: the attention replica groups hold the same heads.
    return SafetensorsWeightLoader(transform=lambda slices, rank: base.load(slices, rank % num_shards))


_V_SPLIT_GROUPS: dict = {}


def _get_v_split_group(tp_group, num_splits: int):
    # Group of the num_splits consecutive TP ranks that hold one DeltaNet V head with a Dv split.
    # All ranks build the model in the same order, so the collective group creation matches.
    if num_splits == 1:
        return None
    key = (tp_group.world_size, num_splits)
    if key not in _V_SPLIT_GROUPS:
        from vllm_neuron.parallel.neuron_parallel_state import init_model_parallel_group

        ranks = tp_group.ranks
        groups = [ranks[i:i + num_splits] for i in range(0, len(ranks), num_splits)]
        _V_SPLIT_GROUPS[key] = init_model_parallel_group(
            groups,
            tp_group.local_rank,
            "gloo",  # as the other Neuron sub-groups (neuron_parallel_state)
            group_name="qwen35_deltanet_v_split",
        )
    return _V_SPLIT_GROUPS[key]

_PREFILL_ROW_GROUPS: dict = {}


def _get_prefill_row_group(tp_group, group_size: int):
    """The prefill row group of this rank (L1 prefill row groups, reports/research/l1-implementation-sketch.md): the
    group_size consecutive TP ranks (rank // group_size), as the decode attention row groups. Consecutive ranks keep a
    group on 4 chips: four concurrent 32-rank reduce-scatters of 32 MiB take 142 us on trn3 vs 502 us for the world one
    of 128 MiB (nccom, 10-29); strided groups are ~3x slower (10-27)."""
    key = (tp_group.world_size, group_size)
    if key not in _PREFILL_ROW_GROUPS:
        from vllm_neuron.parallel.neuron_parallel_state import init_model_parallel_group

        ranks = tp_group.ranks
        groups = [ranks[i:i + group_size] for i in range(0, len(ranks), group_size)]
        _PREFILL_ROW_GROUPS[key] = init_model_parallel_group(
            groups,
            tp_group.local_rank,
            "gloo",  # as the other Neuron sub-groups (neuron_parallel_state)
            group_name="qwen35_prefill_row_group",
        )
    return _PREFILL_ROW_GROUPS[key]


def router_weight_loader(hidden_size: int) -> SafetensorsWeightLoader:
    # Load the checkpoint router weight [E, H] as [H, E]: pad H to hidden_size, then transpose
    # once at load time.
    padding_loader = last_dim_padding_weight_loader(hidden_size)
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: padding_loader.load(slices, rank).T.contiguous()
    )


def expert_runs_loader(ids, make) -> SafetensorsWeightLoader:
    """A loader for the experts ids (in order) from the fused checkpoint tensors: one expert-range loader make(a, b) per
    run of consecutive ids, concatenated on the expert dim."""
    runs = []
    for e in ids:
        if runs and runs[-1][1] == e:
            runs[-1][1] = e + 1
        else:
            runs.append([e, e + 1])
    loaders = [make(a, b) for a, b in runs]
    return SafetensorsWeightLoader(
        transform=lambda slices, rank: torch.cat([ld.load(slices, rank) for ld in loaders], dim=0))


def layer_kernel_switch(value: bool | None, mxfp4: bool) -> bool:
    """A decode layer kernel switch (VLLM_NEURON_BACKEND_QWEN35_DN_LAYER_KERNEL, _ATTN_LAYER_KERNEL): an explicit
    value wins; unset
    (None) means on for the bf16 checkpoint (it is faster on trn2) and off for MXFP4 W4A4 (no gain on trn3 yet)."""
    return (not mxfp4) if value is None else value


# The checkpoint of the Qwen3.5 model being built (set first thing in Qwen3_5MoeModel.__init__, from
# config.neuron_config.quantization): unset switches of the trn2 bf16 stack
# (bf16_switch) are on for the bf16 checkpoint and off for MXFP4 W4A4.
_BF16_CHECKPOINT = False


# The DN prologue's bf16 default covers the shape it was scored on: Qwen3.5-397B-A17B, (hidden size, DeltaNet key heads,
# value heads) = (4096, 16, 64), on trn2 at TP128 and on its 32-rank prefill row groups (paired CPU teacher-forced score
# -0.44 +- 0.30 pp, B300 neutral). Other bf16 models served by this file (e.g. Qwen3.6-35B-A3B, 16 / 32 heads) keep the
# torch prologue unless the flag is set: their accuracy gate has not run with it.
_DN_PROLOGUE_DEFAULT_SHAPES = frozenset({(4096, 16, 64)})


def dn_prologue_switch(hidden_size: int, num_k_heads: int, num_v_heads: int) -> bool:
    """VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE: an explicit value wins; unset, on for the bf16 checkpoint of a
    shape in _DN_PROLOGUE_DEFAULT_SHAPES, off otherwise (and for MXFP4 W4A4)."""
    value = envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE
    if value is not None:
        return bool(value)
    return _BF16_CHECKPOINT and (hidden_size, num_k_heads, num_v_heads) in _DN_PROLOGUE_DEFAULT_SHAPES


def gdn_prefill_min_t() -> int:
    """The shortest prefill row length that takes the GDN prefill kernel: VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_MIN_T,
    or unset 64 for the bf16 checkpoint (the 64-token rows of a batched short-prompt prefill, accuracy-neutral in the GPU
    teacher-forced score) and 129 for MXFP4 W4A4 (not measured on short rows)."""
    v = envs.VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_MIN_T
    return v if v is not None else (64 if _BF16_CHECKPOINT else 129)


# Block size of the block-wise FP8 expert weights (Qwen3.5 FP8 checkpoints: 128 x 128 weight_scale_inv blocks).
FP8_BLOCK = 128


def fp8_block_dequant(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """bf16 weights from FP8 expert weights w [E, R, C] and their block scales s [E, R/128, C/128] (fp32). A fp8 value
    (4 significant bits) times a bf16 scale is exact in 12 bits, so the bf16 product rounds once, as the fp32 product
    rounded to bf16 does (the HF reference checkpoint's dequantization)."""
    E, R, C = w.shape
    wb = w.to(torch.bfloat16).reshape(E, R // FP8_BLOCK, FP8_BLOCK, C // FP8_BLOCK, FP8_BLOCK)
    return (wb * s.to(torch.bfloat16)[:, :, None, :, None]).reshape(E, R, C)


def unloaded_parameters(module: nn.Module) -> list[str]:
    """Names of module's parameters still on the meta device: not loaded. load_weights loads with strict=False, which drops
    unmapped checkpoint keys and missing parameters silently (a checkpoint under another key prefix would load nothing)."""
    return [n for n, p in module.named_parameters() if p.device.type == "meta"]


# VLLM_NEURON_BACKEND_QWEN35_DN_HANDOFF_AG applies to row-group prefill steps of at most this many sequences per row group
DN_HANDOFF_AG_MAX_BG = 8


def dn_state_vk_switch(num_k_heads_per_rank: int, num_v_heads_per_rank: int) -> bool:
    """VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK (the S^T recurrent-state cache layout): an explicit value wins; unset, on for
    the bf16 checkpoint only where decode reads S^T natively: the DeltaNet decode layer kernel (the v4 body, also inside
    the giga kernel), which needs LNC 1, its switch (VLLM_NEURON_BACKEND_QWEN35_DN_LAYER_KERNEL) on and one key and one
    value head per rank. Elsewhere decode runs the v1 / v2 kernels or the per-op path, which transpose the fp32 state in
    XLA every step, and the v3 kernel is off under the flag: Qwen3.6-35B-A3B at TP32 LNC2, b128 decode 19.9 -> 35.6 ms per
    step with the flag on (Sriram's same-session bisect on trn3, 11-11). The 397B at LNC1 TP128 keeps it (-0.6 ms)."""
    value = envs.VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK
    if value is not None:
        return bool(value)
    return bool(_BF16_CHECKPOINT and get_logical_nc_config() == 1
                and layer_kernel_switch(envs.VLLM_NEURON_BACKEND_QWEN35_DN_LAYER_KERNEL, False)
                and num_k_heads_per_rank == 1 and num_v_heads_per_rank == 1)


def bf16_switch(value: bool | None) -> bool:
    """A switch of the trn2 bf16 stack (decode: the giga kernel, its sequence-parallel residual, bf16 layer all-reduces;
    prefill: the GDN kernel, bf16 all-reduces and matmuls, the norm kernel, router sharding, the fused MoE all-reduce,
    sequence-parallel prefill, the data-parallel shared expert): an explicit value wins; unset (None) means on for the bf16 checkpoint (accuracy-neutral in
    the GPU teacher-forced score) and off for MXFP4 W4A4 (trn3 has its own defaults)."""
    if value is None and envs.VLLM_NEURON_BACKEND_QWEN35_BF16_STACK is not None:
        return bool(envs.VLLM_NEURON_BACKEND_QWEN35_BF16_STACK) and _BF16_CHECKPOINT
    if value is None and envs.VLLM_NEURON_CPU_MODE and not os.environ.get("NKI_SIMULATOR"):
        return False  # CPU mode without the NKI simulator: the torch reference path (several switches select NKI kernels)
    return _BF16_CHECKPOINT if value is None else value


_ROUTER_AFTER_MIX_LOGGED: set = set()


def gk_router_after_mix() -> bool:
    """VLLM_NEURON_BACKEND_QWEN35_GK_ROUTER_AFTER_MIX for the bf16 giga kernel: an explicit value wins; unset, on for
    the bf16 checkpoint when the installed nkilib router_topk takes the router weight in SBUF, else off. Logs the
    decision and its reason once, so a slower run on an older nkilib is explainable. Call it outside compiled code
    (Qwen3_5MoeModel.__init__): Dynamo can't trace the probe."""
    from vllm_neuron.model.qwen3_5_moe.moe_block_common import router_topk_takes_sbuf_w

    value = envs.VLLM_NEURON_BACKEND_QWEN35_GK_ROUTER_AFTER_MIX
    if value is not None:
        on, why = bool(value), f"VLLM_NEURON_BACKEND_QWEN35_GK_ROUTER_AFTER_MIX={int(bool(value))}"
    elif not _BF16_CHECKPOINT:
        on, why = False, "not the bf16 checkpoint"
    elif router_topk_takes_sbuf_w():
        on, why = True, "bf16 default; nkilib router_topk takes an SBUF weight"
    else:
        on, why = False, "nkilib router_topk lacks SBUF weight"
    if (on, why) not in _ROUTER_AFTER_MIX_LOGGED:
        _ROUTER_AFTER_MIX_LOGGED.add((on, why))
        logger.info("bf16 giga kernel router-after-mix %s (%s)", "on" if on else "off", why)
    return on


def _prefill_rows(t: torch.Tensor) -> bool:
    """t holds more than 128 token rows (a prefill; decode batches have at most 128)."""
    return t.numel() // t.shape[-1] > 128


# Prefill router sharding pays from here: trn3 TP128, 60L: b128 4 x 2048-token steps TTFT 47.1 -> 42.4 s, but a
# 2176-token b1 prefill 474 -> 484 ms (17 rows per rank: the affinity all-gathers cost more than the routing saves).
ROUTER_SP_MIN_ROWS = 2048

_EPLB_MAPS = {}


def _placement_map(path, loader):
    if not path:
        return None
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eplb_maps", path)
    key = (path, loader.__name__)
    if key not in _EPLB_MAPS:
        _EPLB_MAPS[key] = loader(path)
    return _EPLB_MAPS[key]


def prefill_eplb_map():
    """The static EPLB map of VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MAP (eplb_static.py), or None (loaded once)."""
    from .eplb_static import load_map
    return _placement_map(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MAP, load_map)


def expert_perm_map():
    """The expert permutation map of VLLM_NEURON_BACKEND_QWEN35_EXPERT_PERM_MAP (eplb_static.load_perm_map), or None."""
    from .eplb_static import load_perm_map
    return _placement_map(envs.VLLM_NEURON_BACKEND_QWEN35_EXPERT_PERM_MAP, load_perm_map)


def prefill_ar_input(t: torch.Tensor) -> torch.Tensor:
    """The partial a Qwen3.5 prefill all-reduce sums: rounded to bf16 under VLLM_NEURON_BACKEND_QWEN35_PREFILL_AR_BF16
    for prefill-size inputs (more than 128 tokens), else unchanged. Decode-size inputs keep their dtype."""
    if bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_AR_BF16) and _prefill_rows(t):
        return t.to(torch.bfloat16)
    return t


# Sequence-parallel prefill (VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP): set by Qwen3_5MoeModel.forward while it traces a
# prefill whose residual stream is sharded over the TP ranks by rows (each rank holds T / TP rows between the layers).
_PREFILL_SP = False


def prefill_sp_num_rows(rows: int, world_size: int) -> bool:
    """prefill_sp_rows for a prefill of `rows` rows (an int: the runner decides with it before the step)."""
    return (bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP) and world_size > 1
            and envs.VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR and bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL)
            and rows >= envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP_MIN_ROWS and rows % world_size == 0)


def dn_row_group_prefill_step(rows: int, num_seqs: int, world_size: int, group_size: int) -> bool:
    """Whether a prefill step of `rows` (padded) rows and `num_seqs` sequences runs the row-group DeltaNet
    (Qwen3_5MoeDecoderLayer._dn_row_groups, for a model that has linear_attn_rg): the same conditions, as plain ints, so
    the runner knows before the step (VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF's staging)."""
    if envs.VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE or group_size <= 0 or world_size <= group_size:
        return False
    G = world_size // group_size
    return (prefill_sp_num_rows(rows, world_size) and num_seqs % G == 0
            and rows >= envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_MIN_ROWS)


def prefill_sp_rows(t: torch.Tensor, world_size: int) -> bool:
    """VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP for a prefill of t's rows over world_size TP ranks: at least
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP_MIN_ROWS rows, a multiple of world_size, with the fused MoE all-reduce in prefill
    (VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR and ..._MOE_FUSED_AR_PREFILL: the unfused MoE's separate routed and shared
    all-reduces would stay full-T)."""
    return prefill_sp_num_rows(t.numel() // t.shape[-1], world_size)


def _after(x: torch.Tensor, dep: torch.Tensor) -> torch.Tensor:
    """x unchanged, but computed from dep too, so a collective on the result waits for dep (an ordering edge XLA keeps:
    the same multiply-by-zero pattern held a fresh zero buffer per layer before). The zero is nan_to_num'd (a NaN or inf
    in dep can't leak), made +0 by abs (a negative dep gives -0), and subtracted (x - (+0) keeps x's negative zeros;
    integer rows take an integer 0)."""
    zero = torch.nan_to_num(dep.reshape(-1)[:1].to(torch.float32) * 0.0, nan=0.0, posinf=0.0, neginf=0.0).abs()
    return x - zero.to(x.dtype)


def prefill_all_reduce(group, t: torch.Tensor) -> torch.Tensor:
    """group.all_reduce(t) for a mixer / MoE output partial t; in a sequence-parallel prefill, the reduce-scatter of
    t's rows instead: this rank's T / TP rows of the sum."""
    if _PREFILL_SP:
        return group.reduce_scatter(t.reshape(-1, t.shape[-1]), dim=0)
    return group.all_reduce(t)


def prefill_bf16_mm(t: torch.Tensor) -> bool:
    """VLLM_NEURON_BACKEND_QWEN35_PREFILL_BF16_MM for a prefill-size input t (more than 128 tokens): the DeltaNet
    out_proj and the shared expert run as bf16 matmuls, as the HF modules do, instead of fp32 matmuls."""
    return bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_BF16_MM) and _prefill_rows(t)


def _d256_kernel_len(S: int) -> bool:
    """VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_KERNEL (unset: on for the bf16 checkpoint) for a prefill attention over
    sequences of S (padded) tokens:
    at least VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_MIN_TPAD (default 2048) of them. Shorter sequences
    keep the torch path: there the kernel was slower (trn3 60L b128 TTFT 612 -> 1096 ms at T_pad 64, 2119 -> 2163 ms at
    512) and was never accuracy-gated."""
    return bool(bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_KERNEL)
                and S >= envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_MIN_TPAD)


def prefill_rms_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """norm(x) (a Qwen3_5MoeRMSNorm). Under VLLM_NEURON_BACKEND_QWEN35_PREFILL_NORM_KERNEL, a bf16 x of more than 128
    rows runs the same norm as the NKI kernel rms_norm_prefill_kernel (it sums the squares in another order: at most one
    bf16 ulp apart), which keeps the reduction over H off XLA's full-activation transposes."""
    if bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_NORM_KERNEL) and x.dtype == torch.bfloat16 and (_prefill_rows(x) or _PREFILL_SP):
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .moe_block_common import split_gamma_bf16x3
        from .prefill_norm_kernel import rms_norm_prefill_kernel

        g3 = split_gamma_bf16x3(1.0 + norm.weight.float(), check=False)
        return wrap_nki(rms_norm_prefill_kernel)[get_logical_nc_config()](x.reshape(-1, x.shape[-1]), g3).reshape(x.shape)
    return norm(x)


# KV data parallel decode attention (VLLM_NEURON_BACKEND_QWEN35_ATTN_KVDP) only for decode buckets whose context holds
# at least this many tokens: it trades 1 - 1/16 of each rank's prior K/V loads and K transposes for two 16-rank
# all_to_alls (~26 us each, trn3). At 2 KV blocks of 128 the kernel saves ~44 us per attention layer and 60L b128 TPOT
# got ~1.0 ms slower; at 17 blocks it saves ~190 us and TPOT 2.4 ms faster (trn3, 10-28/29).
KVDP_MIN_CTX = 1024


DECODE_ROW_META_KEYS = ("slot_mapping", "block_table_tensor", "full_block_table_tensor", "raw_block_table_tensor",
                        "swa_kv_pos_offset", "state_slots")
# Every key the runner puts in an attn_metadata dict (attention and DeltaNet layers). to_decode_rows rebuilds the dicts
# from this fixed tuple instead of iterating them: Dynamo guards on the order of a dict's keys once compiled code
# iterates it, and the warmup's and the runtime's dicts need not be built in the same order.
ATTN_META_KEYS = ("block_table_tensor", "slot_mapping", "max_query_len", "block_size", "max_blocks_per_seq",
                  "decode_token_threshold", "cached_seq_len", "kv_segment_size", "prefill_num_seqs",
                  "full_block_table_tensor", "raw_block_table_tensor", "swa_kv_pos_offset", "tok_row_groups",
                  "state_slots", "state_has_prior")


def to_decode_rows(perm, input_ids, positions, attn_metadata):
    """Row-group pinning (VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV, vllm/worker/row_group_rows.py): the runner
    keeps the decode inputs in its compact InputBatch order and passes perm [B] (decode row r <- compact row
    perm[r]; a row without a request takes a padding row). Returns the decode step's per-row model inputs in decode-row
    order: input_ids and positions (one token per row) and each attn_metadata dict with its per-row entries
    (DECODE_ROW_META_KEYS) gathered. The LM head and the sampler stay in the compact order: the forward picks the
    hidden state of compact row i at decode row inv[i] (sampling_positions = inv), so the sampling inputs and outputs
    are not permuted. Each tensor is gathered once (the layers of one KV cache group, and all DeltaNet layers, share
    a dict): every gather is a runtime-index index_select."""
    B = perm.shape[0]
    assert input_ids.shape[0] == B, f"one token per decode row: {tuple(input_ids.shape)} for {B} rows"
    done = []  # (tensor, its rows)

    def rows(t, dim=0):
        for src, out in done:
            if src is t:
                return out
        out = torch.index_select(t, dim, perm)
        done.append((t, out))
        return out

    def layer_rows(m):  # by ATTN_META_KEYS, not by iterating m (no guard on m's key order)
        out = {k: rows(m[k]) if k in DECODE_ROW_META_KEYS and isinstance(m[k], torch.Tensor) else m[k]
               for k in ATTN_META_KEYS if k in m}
        assert len(out) == len(m), "to_decode_rows: an attn_metadata key outside ATTN_META_KEYS"
        return out

    # The layer names come in the same order at warmup and at runtime (attention groups, then DeltaNet layers).
    meta = {name: layer_rows(m) for name, m in attn_metadata.items()}
    return rows(input_ids), rows(positions, positions.dim() - 1), meta


def row_group_pinning_active() -> bool:
    """Whether every request stays in the row group of its decode row (row // 32) for its whole life, as row-group-local
    KV needs: the runner pins each request's decode row (vllm/worker/row_group_rows.py) under the flag."""
    return True


def check_row_group_local_kv(num_attn_row_groups: int) -> None:
    """Startup guard for VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV. A rank then writes and reads the KV of its own
    row group's rows only, so a request that moves to another group (the persistent batch condenses its rows when a
    request finishes) would read KV its new ranks never wrote: wrong tokens, no error. So the flag needs the decode row
    groups and row pinning, or VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV_UNPINNED (no request ever leaves its
    row). Per-group KV block pools (VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS: group-local block ids) also need
    the prefill K/V write masked by request group: a rank writing every prefill sequence's K/V would overwrite its own
    group's blocks with the other groups' tokens."""
    if envs.VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS:
        if not envs.VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV:
            raise ValueError("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS needs "
                             "VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV")
        if "_prefill_slots_for_row_group" not in globals():
            raise ValueError("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS needs the prefill K/V write masked by "
                             "request group (_prefill_slots_for_row_group), which this build doesn't have")
    if not envs.VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV:
        return
    if num_attn_row_groups <= 1:
        raise ValueError("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV needs the decode attention row groups "
                         f"(TP > 32 heads at LNC-1 with ATTN_ROW_GROUPS), got {num_attn_row_groups} group(s)")
    if not (row_group_pinning_active() or envs.VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV_UNPINNED):
        raise ValueError("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV needs requests pinned to their row group, "
                         "which this build doesn't do: a request moved to another group would read KV its ranks never "
                         "wrote. Set VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV_UNPINNED=1 only when no request "
                         "leaves its decode row (e.g. ignore_eos runs).")


def decode_rope_tables(
    cos: torch.Tensor,
    sin: torch.Tensor,
    batch_size: int,
    seq_len: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Convert the HF tables [B * S, rotary_dim] into the NF.attention_decode tables
    # [rotary_half, B, S]. The HF tables hold cat(freqs, freqs), so keep the first half.
    # NF.attention_decode rotates 2 * rotary_half dims and pairs dim i with dim i + rotary_half.
    # The full HF table makes it rotate 2 * rotary_dim dims with a different pairing.
    rotary_dim = cos.shape[-1]
    rotary_half = rotary_dim // 2
    cos_kernel = (
        cos.view(batch_size, seq_len, rotary_dim)[..., :rotary_half].permute(2, 0, 1).contiguous().to(dtype)
    )
    sin_kernel = (
        sin.view(batch_size, seq_len, rotary_dim)[..., :rotary_half].permute(2, 0, 1).contiguous().to(dtype)
    )
    return cos_kernel, sin_kernel


class Qwen3_5MoeRotaryEmbedding(nn.Module):
    """Rotary Position Embedding with MRoPE (multimodal) and partial rotary factor."""

    def __init__(self, config: Qwen3_5MoeConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
        dim = int(self.head_dim * partial_rotary_factor)
        self.mrope_section = getattr(config, "mrope_section", None) or [11, 11, 10]

        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, dim, 2, dtype=torch.float, device="cpu")
                / dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # For text-only: position_ids is [T] — expand to (3, 1, T) for MRoPE
        if position_ids.ndim == 1:
            position_ids = position_ids[None, :].expand(3, -1)  # [3, T]
        if position_ids.ndim == 2:
            position_ids = position_ids[:, None, :]  # [3, 1, T]

        # inv_freq: [dim/2] → [3, 1, dim/2, 1]
        inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(
            3, position_ids.shape[1], -1, 1
        )
        # position_ids: [3, bs, T] → [3, bs, 1, T]
        position_ids_expanded = position_ids[:, :, None, :].float()

        # freqs: [3, bs, T, dim/2]
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)

        # Apply interleaved MRoPE
        freqs = self._apply_interleaved_mrope(freqs, self.mrope_section)

        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        return cos.squeeze(0).to(dtype=dtype), sin.squeeze(0).to(dtype=dtype)

    @staticmethod
    def _apply_interleaved_mrope(freqs, mrope_section):
        """Interleave 3D frequencies: [TTT...HHH...WWW] → [THWTHW...TT]."""
        freqs_t = freqs[0].clone()
        for dim_idx, offset in enumerate((1, 2), start=1):
            length = mrope_section[dim_idx] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim_idx, ..., idx]
        return freqs_t


# =============================================================================
# Section 3a: Gated DeltaNet (Linear Attention)
# Pure PyTorch implementation — no causal_conv1d or fla kernels needed.
# =============================================================================


def _row_group_rows(x: torch.Tensor, g: torch.Tensor, G: int, dim: int = 0) -> torch.Tensor:
    """Block g (a [1] int64 tensor: the row group, one graph for all ranks) of G equal blocks of x along dim."""
    shape = list(x.shape)
    blocks = x.reshape(shape[:dim] + [G, shape[dim] // G] + shape[dim + 1:])
    return blocks.index_select(dim, g).reshape(shape[:dim] + [shape[dim] // G] + shape[dim + 1:])


def _place_row_group(y: torch.Tensor, g: torch.Tensor, G: int) -> torch.Tensor:
    """[G * R, ...] zeros with y [R, ...] as block g: this row group's rows of a sum over the groups."""
    out = torch.zeros((G,) + tuple(y.shape), dtype=y.dtype, device=y.device).index_copy(0, g, y.unsqueeze(0))
    return out.reshape((G * y.shape[0],) + tuple(y.shape[1:]))


def _prefill_slots_for_row_group(slot_mapping: torch.Tensor, tok_row_groups: torch.Tensor, rank: torch.Tensor,
                                 group_size: int, mine: torch.Tensor | None = None) -> torch.Tensor:
    """Row-group-local KV (VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV; the runner passes tok_row_groups on prefill
    steps only then): this rank keeps the K/V of its own row group's requests only, so with per-group block pools
    (group-local block ids) no other group's tokens land in its blocks. slot_mapping [T] -> -1 (paged_slot_indices sends
    it to the null block) where the token's request is pinned to another group than rank // group_size. tok_row_groups
    [T] int32 is each token's request's group (-1 for a padding sequence), built once per step by the runner: repeating
    per-sequence groups in the graph (repeat_interleave) cost ~185 ms per 128-sequence prefill step on trn3."""
    assert tok_row_groups.shape == slot_mapping.shape, (tuple(tok_row_groups.shape), tuple(slot_mapping.shape))
    if mine is None:  # KVDP-local KV passes the rank's pool (Qwen3_5MoeAttention._kv_pool)
        mine = rank.reshape(-1)[:1].to(torch.int64) // group_size
    return torch.where(tok_row_groups.to(torch.int64) == mine, slot_mapping, torch.full_like(slot_mapping, -1))


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _torch_causal_conv1d(hidden_states: torch.Tensor, weight: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Causal conv1d: depthwise conv with SiLU, returns last seq_len outputs."""
    out = torch.nn.functional.conv1d(
        hidden_states, weight.unsqueeze(1), padding=weight.shape[-1] - 1, groups=hidden_states.shape[1]
    )
    return torch.nn.functional.silu(out[:, :, :seq_len])


def _gdn_prefill_chunk(T: int) -> int:
    """The GDN prefill kernel's chunk size for T tokens: 128 (tokens on the 128 partitions, full PE tiles), or HF's 64
    under VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_C64 (torch_chunk_gated_delta_rule and FLA chunk at 64; at b128S's
    64-token sequences a 128 chunk is half padding) while the chunk count fits the partitions: the kernel's [N, C]
    g-chain load puts one chunk per partition, so ceil(T / 64) <= 128 (T <= 8192), else 128."""
    return 64 if envs.VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_C64 and -(-T // 64) <= 128 else 128


def _causal_conv1d_shift(x: torch.Tensor, weight: torch.Tensor, seq_len: int) -> torch.Tensor:
    """The last seq_len outputs of _torch_causal_conv1d, token-major (VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT).
    x [B, K - 1 + seq_len, C]: the conv state, then the new tokens; weight [C, K]. Output [B, seq_len, C] =
    silu(sum_j weight[:, j] * x[:, t + j]), as K shifted multiply-adds in fp32 and one rounding to x's dtype (nn.Conv1d
    is a cross-correlation). Deviates from HF's nn.Conv1d for a Neuron reason: XLA lowers the depthwise conv to
    transposes and per-channel matmuls, ~600 us per DeltaNet layer at 8192 rows on trn3."""
    w = weight.float()
    acc = x[:, 0:seq_len].float() * w[:, 0]
    for j in range(1, weight.shape[-1]):
        acc = acc + x[:, j:j + seq_len].float() * w[:, j]
    return torch.nn.functional.silu(acc.to(x.dtype))


def _torch_chunk_gated_delta_rule(
    query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
    return_chunk0_state=False,
):
    """Chunked gated delta rule — masked approach (matches HF exactly, Neuron-compilable)."""
    from .delta_rule_chunked import torch_chunk_gated_delta_rule_masked
    return torch_chunk_gated_delta_rule_masked(
        query, key, value, g, beta,
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
        return_chunk0_state=return_chunk0_state,
    )


class Qwen3_5MoeRMSNormGated(nn.Module):
    """RMSNorm with output gating: norm(x) * silu(gate)."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)  # bf16 (matches HF)
        hidden_states = hidden_states.float() * torch.nn.functional.silu(gate.float())  # f32
        return hidden_states.to(input_dtype)


class Qwen3_5MoeGatedDeltaNet(nn.Module):
    """Gated DeltaNet linear attention — pure PyTorch implementation with decode caching."""

    def __init__(self, config: Qwen3_5MoeConfig, layer_idx: int, tp_group=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim

        # TP sharding. tp_group: a prefill row group (VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN, the row-group
        # prefill), whose ranks shard the heads as a TP world of its size; None: the TP world.
        self.row_group_instance = tp_group is not None
        self.tp_group = tp_group if tp_group is not None else get_tp_group()
        self.world_size = self.tp_group.world_size

        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        # Per-rank dimensions
        # V heads: divided across ranks. When world_size > num_v_heads (TP128 at LNC1), split the
        # head_v_dim columns of each V head across num_v_splits consecutive ranks. The recurrence,
        # the conv of the V channels, z and the out_proj input rows are column-local, so each rank
        # computes only its columns. The gated RMSNorm needs the sum of squares over the full head:
        # _gated_norm all-reduces it over the ranks of the head (v_split_group).
        self.head_v_dim_full = self.head_v_dim
        if self.world_size <= self.num_v_heads:
            assert self.num_v_heads % self.world_size == 0, (self.num_v_heads, self.world_size)
            self.num_v_heads_per_rank = self.num_v_heads // self.world_size
            self.num_v_splits = 1
        else:
            assert self.world_size % self.num_v_heads == 0, (self.num_v_heads, self.world_size)
            self.num_v_heads_per_rank = 1
            self.num_v_splits = self.world_size // self.num_v_heads
            assert self.head_v_dim_full % self.num_v_splits == 0, (self.head_v_dim_full, self.num_v_splits)
            self.head_v_dim = self.head_v_dim_full // self.num_v_splits
        self.v_split_index = self.tp_group.rank_in_group % self.num_v_splits
        self.v_split_group = _get_v_split_group(self.tp_group, self.num_v_splits)
        self.value_dim_per_rank = self.num_v_heads_per_rank * self.head_v_dim

        # K heads: replicate when world_size > num_k_heads
        if self.world_size <= self.num_k_heads:
            self.num_k_heads_per_rank = self.num_k_heads // self.world_size
            self.num_k_replicas = 1
        else:
            self.num_k_heads_per_rank = 1
            self.num_k_replicas = self.world_size // self.num_k_heads

        self.key_dim_per_rank = self.num_k_heads_per_rank * self.head_k_dim
        # conv_dim_per_rank: Q and K are replicated (same size as key_dim_per_rank each), V is sharded
        self.conv_dim_per_rank = self.key_dim_per_rank * 2 + self.value_dim_per_rank

        # Projections
        dtype = config.torch_dtype
        self._init_projections(dtype)

        # Conv1d (depthwise, sharded)
        self.conv1d = nn.Conv1d(
            self.conv_dim_per_rank, self.conv_dim_per_rank, kernel_size=self.conv_kernel_size,
            groups=self.conv_dim_per_rank, padding=self.conv_kernel_size - 1, bias=False,
            dtype=dtype,
        )

        # DeltaNet parameters (per-rank)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads_per_rank, dtype=dtype))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads_per_rank, dtype=dtype))

        # Output norm (gated, per-rank)
        self.norm = Qwen3_5MoeRMSNormGated(
            self.head_v_dim, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )

        # Decode cache (initialized on first use)
        if _DEBUG_DECODE:
            # Register as buffers for torch.compile compatibility in decode tests
            self.register_buffer("conv_state", None, persistent=False)
            self.register_buffer("recurrent_state", None, persistent=False)
        else:
            self.conv_state: torch.Tensor | None = None  # [B, conv_dim, kernel_size-1]
            self.recurrent_state: torch.Tensor | None = None  # [B, num_v_heads, head_k_dim, head_v_dim]

        # S^T LAYOUT (VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK): recurrent_state_cache holds the bytes of S^T
        # [.., head_v_dim, head_k_dim] (k innermost) in HF's declared [.., head_k_dim, head_v_dim] shape: the decode
        # kernel's sums over k are then contiguous (see envs.py). The layer's recurrent_state after a kernel prefill is
        # in the cache layout too; decode reads the cache (asserted in _forward_decode).
        # A row-group instance keeps its final states in the HF layout: dn_state_handoff moves them into the TP128 decode
        # caches (and their layout). Unset: on for the bf16 checkpoint where decode reads S^T natively (dn_state_vk_switch).
        self.state_vk = dn_state_vk_switch(self.num_k_heads_per_rank, self.num_v_heads_per_rank) and not self.row_group_instance
        self._setup_weight_loaders()
        if self.row_group_instance:
            # load_weights passes the TP world rank: the row group's rank j = rank % group size loads shard j
            for param in (self.w_in, self.w_out, self.conv1d.weight, self.dt_bias, self.A_log):
                set_weight_loader(param, modulo_shard_loader(get_weight_loader(param), self.world_size))

    def _rec_to_cache(self, state: torch.Tensor) -> torch.Tensor:
        """A recurrent state [.., head_k_dim, head_v_dim] in the cache layout: with state_vk the bytes of S^T, viewed
        in the cache's declared shape [.., head_k_dim, head_v_dim]."""
        if not self.state_vk:
            return state
        return state.transpose(-1, -2).contiguous().reshape(state.shape)

    def _rec_from_cache(self, state: torch.Tensor) -> torch.Tensor:
        """A state read from recurrent_state_cache back in the HF layout [.., head_k_dim, head_v_dim]."""
        if not self.state_vk:
            return state
        return state.reshape(*state.shape[:-2], state.shape[-1], state.shape[-2]).transpose(-1, -2)

    def _init_projections(self, dtype):
        """w_in [hidden, conv_dim + value_dim + 2 * num_v_heads] per rank: the column-sharded in_proj_qkv, in_proj_z,
        in_proj_b and in_proj_a weights, transposed and concatenated (CHECKPOINT_KEYS["w_in"] order). w_out
        [value_dim, hidden] fp32 per rank: the row-sharded out_proj weight, transposed. The decode kernel streams both
        as contiguous blocks. The paths compute x @ w_in and slice the output columns (_in_proj), never the weights.
        Initialized as the nn.Linear weights."""
        nv = self.num_v_heads_per_rank
        self.in_proj_cols = (self.conv_dim_per_rank, self.value_dim_per_rank, nv, nv)
        w_in = torch.empty(sum(self.in_proj_cols), self.hidden_size, dtype=dtype)
        w_out = torch.empty(self.hidden_size, self.value_dim_per_rank, dtype=torch.float32)
        for w in (w_in, w_out):
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        self.w_in = nn.Parameter(w_in.t().contiguous())
        self.w_out = nn.Parameter(w_out.t().contiguous())

    # Checkpoint tensors of the fused parameters (suffixes after "<layer>.linear_attn."), in load order.
    CHECKPOINT_KEYS = {
        "w_in": ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight"),
        "w_out": ("out_proj.weight",),
    }

    def _in_proj(self, x: torch.Tensor):
        """in_proj_qkv(x), in_proj_z(x), in_proj_b(x), in_proj_a(x) as one matmul with w_in."""
        # One matmul per projection on column slices of w_in (not one fused matmul with sliced outputs): with the
        # fused form, Qwen3.6-35B-A3B at TP32 (514 output columns per rank, 1-column b and a) loses accuracy on trn2
        # (teacher-forced top-1 98.6% -> 90.2%, bisected to dd949a4042).
        c0 = self.in_proj_cols[0]
        c1 = c0 + self.in_proj_cols[1]
        c2 = c1 + self.in_proj_cols[2]
        w = self.w_in
        return (
            torch.matmul(x, w[:, :c0]),
            torch.matmul(x, w[:, c0:c1]),
            torch.matmul(x, w[:, c1:c2]),
            torch.matmul(x, w[:, c2:]),
        )

    def _split_in_proj(self, p: torch.Tensor):
        """The in_proj_qkv, in_proj_z, in_proj_b and in_proj_a outputs: column slices of p = x @ w_in."""
        c0 = self.in_proj_cols[0]
        c1 = c0 + self.in_proj_cols[1]
        c2 = c1 + self.in_proj_cols[2]
        return p[..., :c0], p[..., c0:c1], p[..., c1:c2], p[..., c2:]

    def _out_proj(self, o: torch.Tensor) -> torch.Tensor:
        """out_proj(o) on fp32(o): this rank's fp32 partial of the output. A prefill-size o under
        VLLM_NEURON_BACKEND_QWEN35_PREFILL_BF16_MM: HF's bf16 out_proj (w_out holds the bf16 checkpoint values), whose
        bf16 partial is returned in fp32."""
        if prefill_bf16_mm(o):
            return torch.matmul(o.to(torch.bfloat16), self.w_out.to(torch.bfloat16)).float()
        return torch.matmul(o.float(), self.w_out)

    def load_fused_params(self, model_path: str, weight_map: dict, ckpt_prefix: str, rank: int) -> dict:
        """For tests that load the parameters by checkpoint name: w_in and w_out from the checkpoint tensors
        <ckpt_prefix>.<CHECKPOINT_KEYS> through their weight loaders, as load_weights does."""
        from safetensors import safe_open

        params = {}
        for name, keys in self.CHECKPOINT_KEYS.items():
            keys = [f"{ckpt_prefix}.{k}" for k in keys]
            files = [safe_open(os.path.join(model_path, weight_map[k]), framework="pt", device="cpu") for k in keys]
            params[name] = get_weight_loader(getattr(self, name)).load(
                [f.get_slice(k) for f, k in zip(files, keys)], rank)
        return params

    def _setup_weight_loaders(self):
        """Register sharding weight loaders for TP-parallel checkpoint loading."""
        tp = self.world_size
        # Per-head parameters (in_proj_a/b, dt_bias, A_log): the num_v_splits ranks of a head load
        # the same head.
        rep_v = self.num_v_splits
        tp_heads = self.world_size // rep_v
        # Column-parallel projections: checkpoint [out, in], param [out/TP, in] → shard dim=0
        # in_proj_qkv: Q and K replicated across ranks sharing same K head, V sharded
        in_proj_qkv = deltanet_qkv_weight_loader(
            key_dim=self.key_dim,
            num_k_heads=self.num_k_heads,
            head_k_dim=self.head_k_dim,
            value_dim_per_rank=self.value_dim_per_rank,
        )
        in_proj_z = sharding_weight_loader(shard_dim=0, shard_size=self.value_dim_per_rank, num_shards=tp)
        in_proj_ba = replicated_shard_loader(
            sharding_weight_loader(shard_dim=0, shard_size=self.num_v_heads_per_rank, num_shards=tp_heads), rep_v
        )
        # w_in: the 4 shards [out/TP, hidden] concatenated, transposed (CHECKPOINT_KEYS["w_in"] order)
        in_loaders = (in_proj_qkv, in_proj_z, in_proj_ba, in_proj_ba)
        set_weight_loader(
            self.w_in,
            SafetensorsWeightLoader(transform=lambda slices, rank: torch.cat(
                [loader.load([s], rank) for loader, s in zip(in_loaders, slices, strict=True)], dim=0).t()),
        )
        # Row-parallel output: checkpoint [hidden, value_dim], shard [hidden, value_dim/TP] → shard dim=1, transposed
        out_proj = sharding_weight_loader(shard_dim=1, shard_size=self.value_dim_per_rank, num_shards=tp)
        set_weight_loader(
            self.w_out, SafetensorsWeightLoader(transform=lambda slices, rank: out_proj.load(slices, rank).t())
        )
        # Conv1d weight: same replication logic as in_proj_qkv
        set_weight_loader(
            self.conv1d.weight,
            deltanet_conv_weight_loader(
                key_dim=self.key_dim,
                num_k_heads=self.num_k_heads,
                head_k_dim=self.head_k_dim,
                value_dim_per_rank=self.value_dim_per_rank,
            ),
        )
        # 1D parameters: checkpoint [num_v_heads], param [num_v_heads/TP] → shard dim=0
        set_weight_loader(
            self.dt_bias,
            replicated_shard_loader(
                sharding_weight_loader(shard_dim=0, shard_size=self.num_v_heads_per_rank, num_shards=tp_heads), rep_v
            ),
        )
        set_weight_loader(
            self.A_log,
            replicated_shard_loader(
                sharding_weight_loader(shard_dim=0, shard_size=self.num_v_heads_per_rank, num_shards=tp_heads), rep_v
            ),
        )
        # Gated-norm weight [head_v_dim], shared by all heads: with a Dv split, this rank's columns.
        if rep_v > 1:
            set_weight_loader(self.norm.weight, split_column_loader(self.head_v_dim, rep_v))

    def _gated_norm(
        self, hidden_states: torch.Tensor, gate: torch.Tensor, local_sumsq: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Qwen3_5MoeRMSNormGated over the full V head. With a Dv split this rank holds head_v_dim of
        # the head's head_v_dim_full columns: all-reduce the sum of squares over v_split_group, then
        # apply the same ops as Qwen3_5MoeRMSNormGated.forward. local_sumsq (from the decode kernel)
        # is the sum over this rank's columns of fp32(hidden_states)^2.
        if self.num_v_splits == 1:
            return self.norm(hidden_states, gate)
        input_dtype = hidden_states.dtype
        hs = hidden_states.to(torch.float32)
        if local_sumsq is None:
            local_sumsq = hs.pow(2).sum(-1, keepdim=True)
        sumsq = self.v_split_group.all_reduce(local_sumsq)
        hs = hs * torch.rsqrt(sumsq / self.head_v_dim_full + self.norm.variance_epsilon)
        hs = self.norm.weight * hs.to(input_dtype)
        hs = hs.float() * torch.nn.functional.silu(gate.float())
        return hs.to(input_dtype)

    def _init_states(self, batch_size: int, device: torch.device, dtype: torch.dtype):
        """Initialize decode states if not already set for this batch size."""
        if _DEBUG_DECODE and self.conv_state is not None and self.conv_state.shape[0] == batch_size:
            return  # Already initialized (e.g., from loaded prefill states)
        self.conv_state = torch.zeros(
            batch_size, self.conv_dim_per_rank, self.conv_kernel_size - 1, device=device, dtype=dtype
        )
        self.recurrent_state = torch.zeros(
            batch_size, self.num_v_heads_per_rank, self.head_k_dim, self.head_v_dim, device=device, dtype=dtype
        )

    def forward(self, hidden_states: torch.Tensor, is_decode: bool = False, attention_mask: torch.Tensor | None = None, state_slots: torch.Tensor | None = None, num_prefill_seqs: int = 1, return_states: bool = False, has_prior: torch.Tensor | None = None):
        input_2d = hidden_states.dim() == 2
        if input_2d:
            if (not is_decode) and num_prefill_seqs > 1:
                # Batched prefill: flat [N=B_seq*T_pad, H] -> [B_seq, T_pad, H] so the causal
                # conv and recurrent scan run per-sequence (each row's padding is masked via
                # attention_mask; conv_state/recurrent_state are written per-row to state_slots).
                _n, _h = hidden_states.shape
                hidden_states = hidden_states.reshape(num_prefill_seqs, _n // num_prefill_seqs, _h)
            else:
                hidden_states = hidden_states.unsqueeze(0)
        B, T, _ = hidden_states.shape

        if is_decode:
            out = self._forward_decode(hidden_states, state_slots=state_slots)
        else:
            out = self._forward_prefill(hidden_states, attention_mask=attention_mask, state_slots=state_slots,
                                        return_states=return_states, has_prior=has_prior)
        states = None
        if return_states and not is_decode:
            out, states = out[0], out[1:]
        if input_2d:
            # Restore flat token layout [N, H_out] to match the residual add in the decoder
            # layer (equals squeeze(0) when B_seq==1; flattens [B_seq,T_pad,H] otherwise).
            out = out.reshape(-1, out.shape[-1])
        return (out, *states) if states is not None else out

    def _prefill_dn_prologue(self, T: int, attention_mask: torch.Tensor | None) -> bool:
        """VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE (dn_prologue_switch): conv, gates and l2norm in
        gdn_prefill_prologue_kernel. Only where the GDN prefill kernel runs (zero or seeded initial states; no chunk-0 or conv debug
        captures), with T a multiple of 128 and one key head per rank (one value head at TP128, two on a prefill row
        group's linear_attn_rg)."""
        # PREFILL_DN_PROLOGUE_ANY_T: also T not a multiple of 128 (e.g. b128S's 64-token sequences), wherever the GDN prefill
        # kernel runs (T >= GDN_PREFILL_MIN_T); the kernel zero-pads its outputs to whole chunks
        t_ok = (T > 128 and T % 128 == 0) or (envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE_ANY_T
                                             and T >= gdn_prefill_min_t())
        return bool(dn_prologue_switch(self.hidden_size, self.num_k_heads, self.num_v_heads)
                    and bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL) and t_ok and not _DEBUG_DECODE
                    and self.num_k_heads_per_rank == 1 and self.num_v_heads_per_rank in (1, 2, 4)
                    and getattr(self, "recurrent_chunk0_cache", None) is None
                    and getattr(self, "qkv_conv_debug", None) is None
                    and (attention_mask is None or attention_mask.shape[1] == T))


    @staticmethod
    def _conv_state_select(T: int) -> bool:
        """VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT for sequences padded to fewer than
        ..._PREFILL_CONV_STATE_SELECT_MAX_TPAD tokens (default 1024): the masked max holds B x T x conv_dim per state
        position, which at 60L b128 x ~1.5k (T 2048) left too little HBM for the decode graph on trn2, where the gather
        it replaces costs <= 0.1 ms per 12 layers anyway."""
        return bool(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT) and \
            T < envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT_MAX_TPAD
    def _forward_prefill(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, state_slots: torch.Tensor | None = None, return_states: bool = False, has_prior: torch.Tensor | None = None):
        """Multi-token forward (prefill). Updates conv_state and recurrent_state (the bound caches at state_slots; the
        module attributes only outside a compiled graph, without caches, or on the TP-world instance with
        VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_STATE_LOCALS off). return_states: (out, final state, conv state).
        has_prior [B] (VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE, chunked prefill): nonzero for a sequence whose chunk
        continues earlier tokens; it starts from the conv and recurrent states in the bound caches at its slot (the
        others from zero)."""
        # Zero padding positions so they don't corrupt conv/recurrent state (matches HF)
        # apply_mask OFF: test delta_mask fix alone (g/beta masking + conv-gather do the masking)
        # hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        B, T, _ = hidden_states.shape
        _rank = getattr(self.tp_group, 'rank', None) if hasattr(self, 'tp_group') and self.tp_group else None

        _dbg("input", hidden_states, _rank)

        # Project (the DN prologue kernel reads the whole in_proj output)
        dn_prologue = self._prefill_dn_prologue(T, attention_mask)
        p = torch.matmul(hidden_states, self.w_in) if dn_prologue else None
        mixed_qkv, z, b, a = self._in_proj(hidden_states) if p is None else self._split_in_proj(p)
        z = z.reshape(B, T, self.num_v_heads_per_rank, self.head_v_dim)

        _dbg("after_proj_qkv", mixed_qkv, _rank)
        _dbg("after_proj_z", z, _rank)

        # Causal conv1d (prepend conv_state if available)
        mixed_qkv_t = mixed_qkv.transpose(1, 2)  # [B, conv_dim, T]
        state_len = self.conv_kernel_size - 1
        # Always init states (Dynamo can't handle None→Tensor guard changes)
        # In a compiled graph the states stay locals where they can: a module attribute written in the graph is a fresh
        # NEFF output allocated on every prefill call (2 per DeltaNet layer). A row-group instance always keeps them
        # local (they leave through return_states). The TP-world instance does so with
        # VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_STATE_LOCALS and bound caches (decode reads the caches; trn2 b1 / b32 /
        # b128 tokens identical). Eager runs, debug runs and runs without caches keep the attribute writes.
        row_group = getattr(self, "row_group_instance", False)
        keep_attrs = (bool(_DEBUG_DECODE) or not torch.compiler.is_compiling()
                      or (not row_group and (not bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_STATE_LOCALS)
                                             or state_slots is None
                                             or getattr(self, "recurrent_state_cache", None) is None
                                             or getattr(self, "conv_state_cache", None) is None)))
        if keep_attrs:
            self._init_states(B, hidden_states.device, hidden_states.dtype)
            conv_state0, rec_state0 = self.conv_state, self.recurrent_state
        else:
            conv_state0 = torch.zeros(B, self.conv_dim_per_rank, self.conv_kernel_size - 1, device=hidden_states.device,
                                      dtype=hidden_states.dtype)
            rec_state0 = torch.zeros(B, self.num_v_heads_per_rank, self.head_k_dim, self.head_v_dim,
                                     device=hidden_states.device, dtype=hidden_states.dtype)
        # A continued chunk starts from its sequence's caches; torch.where (not a multiply) so that a slot's stale or
        # non-finite state can't leak into a new sequence. The GDN kernel reads the recurrent state in the cache layout.
        seeded = (has_prior is not None and state_slots is not None
                  and getattr(self, "conv_state_cache", None) is not None
                  and getattr(self, "recurrent_state_cache", None) is not None)
        rec_state0_cache = None
        if seeded:
            sl = state_slots[:B].to(torch.long)
            hp = has_prior.reshape(-1)[:B].to(torch.bool)
            conv_c = self.conv_state_cache.index_select(0, sl).to(conv_state0.dtype)
            conv_state0 = torch.where(hp[:, None, None], conv_c, torch.zeros_like(conv_c))
            rec_c = self.recurrent_state_cache.index_select(0, sl).to(torch.float32)
            rec_state0_cache = torch.where(hp[:, None, None, None], rec_c, torch.zeros_like(rec_c))
            rec_state0 = self._rec_from_cache(rec_state0_cache)
            if self.state_vk:  # S^T [B, H, Dv, Dk]: the bytes of the cache's declared [B, H, Dk, Dv]
                rec_state0_cache = rec_state0_cache.reshape(B, self.num_v_heads_per_rank, self.head_v_dim,
                                                            self.head_k_dim)
        conv_shift = envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT
        if conv_shift:  # token-major [B, state_len + T, conv_dim], with the conv state before this prefill's update
            mixed_qkv_x = torch.cat([conv_state0.transpose(1, 2), mixed_qkv], dim=1)
        else:
            mixed_qkv_t = torch.cat([conv_state0, mixed_qkv_t], dim=-1)
        # Update conv_state with the last kernel_size-1 positions.
        # With a padding mask (Neuron static-shape bucket), the real tokens may not be at the
        # tail of the padded tensor, so gather the last `state_len` REAL positions instead of
        # the raw trailing positions — otherwise conv_state would capture padding.
        mixed_qkv_raw = mixed_qkv.transpose(1, 2)  # [B, conv_dim, T]
        if seeded:
            # the last state_len positions of (the conv state before this chunk, the chunk's real tokens): the same
            # positions as below when the chunk has >= state_len real tokens, the prior state's tail when it has fewer
            ext = torch.cat([conv_state0.to(mixed_qkv_raw.dtype), mixed_qkv_raw], dim=-1)  # [B, conv_dim, state_len + T]
            if attention_mask is not None and attention_mask.shape[1] == T:
                real_len = attention_mask.to(torch.long).sum(dim=1)  # [B]
                idx = real_len[:, None] + torch.arange(state_len, device=ext.device)[None, :]  # [B, state_len]
                conv_state_new = torch.gather(ext, 2, idx[:, None, :].expand(B, ext.shape[1], state_len))
            else:
                conv_state_new = ext[:, :, -state_len:]
        elif attention_mask is not None and attention_mask.shape[1] == T:
            real_len = attention_mask.to(torch.long).sum(dim=1)  # [B]
            offs = torch.arange(state_len, device=mixed_qkv_raw.device)  # [state_len]
            # indices of the last `state_len` real positions per batch, clamped to >= 0
            idx = (real_len[:, None] - state_len + offs[None, :]).clamp(min=0)  # [B, state_len]
            if self._conv_state_select(T):
                # each conv state position as a masked max over the token rows (the selected row, -inf elsewhere) instead
                # of a row gather (~1.24 ms of GpSimd indirect DMAs per DeltaNet layer at b128S's 4096 rows on trn2); the
                # same values bit for bit (max(-inf, x) = x, -0.0 too), and padding rows never enter
                pos = torch.arange(T, device=mixed_qkv.device)  # [T]
                conv_state_new = torch.stack([
                    torch.where((pos[None, :] == idx[:, j:j + 1])[:, :, None], mixed_qkv, float("-inf")).amax(dim=1)
                    for j in range(state_len)], dim=2)  # [B, conv_dim, state_len]
            elif envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_ROWS:
                # whole token rows of the token-major in_proj output (B * state_len rows of conv_dim) instead of an
                # element gather on the channel-major view (~1.25 ms of GpSimd indirect DMAs per DeltaNet layer at
                # b128S's 128 x 64 rows on trn2); the same elements
                bidx = torch.arange(B, device=mixed_qkv.device)[:, None].expand(B, state_len)
                conv_state_new = mixed_qkv[bidx, idx].transpose(1, 2)  # [B, state_len, conv_dim] -> [B, conv_dim, state_len]
            else:
                idx_exp = idx[:, None, :].expand(B, mixed_qkv_raw.shape[1], state_len)  # [B, conv_dim, state_len]
                conv_state_new = torch.gather(mixed_qkv_raw, 2, idx_exp)  # [B, conv_dim, state_len]
        else:
            conv_state_new = (
                torch.nn.functional.pad(mixed_qkv_raw, (state_len - T, 0))[:, :, -state_len:]
                if T < state_len else mixed_qkv_raw[:, :, -state_len:]
            )
        conv_state_new = conv_state_new.to(conv_state0.dtype)
        if keep_attrs:
            self.conv_state.copy_(conv_state_new)
        # Persist the conv window into the bound state cache at this batch's slots so decode
        # continues from it (in-place scatter -> survives the prefill->decode graph boundary).
        if state_slots is not None and getattr(self, "conv_state_cache", None) is not None:
            self.conv_state_cache.index_copy_(0, state_slots[:B].to(torch.long), conv_state_new.to(self.conv_state_cache.dtype))
        if dn_prologue:
            from .gdn_prefill_kernel import chunk_gated_delta_rule_nki_from_proj

            mask = (attention_mask.reshape(B, T).to(torch.float32) if attention_mask is not None
                    else torch.ones(B, T, dtype=torch.float32, device=p.device))
            gate_params = torch.stack([-self.A_log.float().exp(), self.dt_bias.float()], dim=-1)  # [Hv, 2]: A, dt_bias
            # S^T LAYOUT: with state_vk the kernel stores the final state in the cache layout (no transpose here); the
            # layer's own recurrent_state then holds that layout too (decode reads the cache, see _forward_decode)
            seed = {} if not seeded else dict(conv_state=conv_state0,
                                              initial_state=rec_state0_cache if self.state_vk else rec_state0)
            out, final_state = chunk_gated_delta_rule_nki_from_proj(
                p, self.conv1d.weight.squeeze(1), mask, gate_params, self.head_k_dim, self.head_v_dim,
                chunk_size=_gdn_prefill_chunk(T), state_vk=self.state_vk, HV=self.num_v_heads_per_rank,
                pack=envs.VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK, **seed)
            if self.state_vk:  # S^T [B, H, Dv, Dk] as the bytes of the cache's declared [B, H, Dk, Dv] (a view)
                final_state = final_state.reshape(B, self.num_v_heads_per_rank, self.head_k_dim, self.head_v_dim)
            if keep_attrs:
                self.recurrent_state = final_state.detach()
            if state_slots is not None and getattr(self, "recurrent_state_cache", None) is not None:
                (self._write_recurrent_state if hasattr(self, "_write_recurrent_state") else lambda s, x: self.recurrent_state_cache.index_copy_(0, s.to(torch.long), x.to(self.recurrent_state_cache.dtype)))(state_slots[:B], final_state.detach())
            out = self._prefill_out(out, z, B, T, _rank)
            return (out, final_state.detach(), conv_state_new) if return_states else out
        if conv_shift:
            mixed_qkv_conv = _causal_conv1d_shift(mixed_qkv_x, self.conv1d.weight.squeeze(1), T)
        else:
            mixed_qkv_t = _torch_causal_conv1d(mixed_qkv_t, self.conv1d.weight.squeeze(1), T + state_len)
            # Take only last T outputs
            mixed_qkv_conv = mixed_qkv_t[:, :, -T:].transpose(1, 2)
        # Zero the conv OUTPUT at padding positions. The inter-chunk recurrent-state update
        # (state += k^T @ v_new) uses k and v, which the g/beta masking does NOT zero — so
        # nonzero padding q/k/v (padding token embed(0) -> in_proj -> conv, incl. the causal
        # boundary positions) leak into the recurrent state and drift with padding length.
        # Zeroing q/k/v here makes padded prefill match the no-padding case (delta rule F.pad zeros).
        if attention_mask is not None and attention_mask.shape[1] == T:
            _cm = attention_mask if attention_mask.dim() == 3 else attention_mask[:, :, None]  # [B, T, 1]
            mixed_qkv_conv = mixed_qkv_conv * _cm.to(mixed_qkv_conv.dtype)
        # DEBUG: capture the post-conv q/k/v (the actual delta-rule input) for the first N
        # positions, to compare across paddings and localize the rec diff (inputs vs delta numerics).
        if getattr(self, "qkv_conv_debug", None) is not None:
            _n = self.qkv_conv_debug.shape[1]
            self.qkv_conv_debug.copy_(mixed_qkv_conv[:, :_n, :].detach().to(self.qkv_conv_debug.dtype))

        _dbg("after_conv", mixed_qkv_conv, _rank)

        # Split Q, K, V (per-rank sizes)
        query = mixed_qkv_conv[:, :, :self.key_dim_per_rank]
        key = mixed_qkv_conv[:, :, self.key_dim_per_rank:self.key_dim_per_rank * 2]
        value = mixed_qkv_conv[:, :, self.key_dim_per_rank * 2:]
        query = query.reshape(B, T, self.num_k_heads_per_rank, self.head_k_dim)
        key = key.reshape(B, T, self.num_k_heads_per_rank, self.head_k_dim)
        value = value.reshape(B, T, self.num_v_heads_per_rank, self.head_v_dim)

        # Compute gate and beta
        A = -self.A_log.float().exp()
        g = A * torch.nn.functional.softplus(a.float() + self.dt_bias)
        beta = torch.sigmoid(b)

        # cu_seqlens-equivalent: neutralize padding steps in the recurrent scan.
        # Cast the mask per-target so g (float32) and beta (bf16) keep their original dtypes
        # (the delta rule casts beta to float32 internally, so numerics are unchanged).
        if attention_mask is not None and attention_mask.shape[1] == T:
            mbase = attention_mask if attention_mask.dim() == 3 else attention_mask[:, :, None]
            g = g * mbase.to(g.dtype)
            beta = beta * mbase.to(beta.dtype)

        # Expand K heads to match V heads
        if self.num_v_heads_per_rank > self.num_k_heads_per_rank:
            rep = self.num_v_heads_per_rank // self.num_k_heads_per_rank
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)

        # Pass bf16 to delta rule (L2 norm applied inside in float32, matching HF)
        # Pass [B, T, H, D] — HF's function transposes internally
        _want_chunk0 = getattr(self, "recurrent_chunk0_cache", None) is not None
        state_in_cache_layout = False  # the GDN kernel stores the final state in the cache layout itself
        if _want_chunk0:
            out, final_state, chunk0_state = _torch_chunk_gated_delta_rule(
                query, key, value, g, beta, chunk_size=64,
                initial_state=rec_state0, output_final_state=True,
                return_chunk0_state=True,
            )
        elif (bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL)
              and T >= gdn_prefill_min_t() and not _DEBUG_DECODE):
            # The NKI kernel starts from zero, or (a continued chunk, seeded) from the cached state; the zeroed
            # self.recurrent_state of _init_states is not read (it keeps the state only under DEBUG_DECODE, which
            # takes the torch path).
            from .gdn_prefill_kernel import chunk_gated_delta_rule_nki

            out, final_state = chunk_gated_delta_rule_nki(
                query, key, value, g, beta, chunk_size=_gdn_prefill_chunk(T), state_vk=self.state_vk,
                initial_state=(rec_state0_cache if self.state_vk else rec_state0) if seeded else None,
                pack=envs.VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK)
            state_in_cache_layout = self.state_vk
            if self.state_vk:  # S^T [B, H, Dv, Dk] as the bytes of the cache's declared [B, H, Dk, Dv] (a view)
                final_state = final_state.reshape(B, final_state.shape[1], self.head_k_dim, self.head_v_dim)
        else:
            out, final_state = _torch_chunk_gated_delta_rule(
                query, key, value, g, beta, chunk_size=64,
                initial_state=rec_state0, output_final_state=True,
            )
        if keep_attrs:
            self.recurrent_state = final_state.detach()
        # Persist the recurrent state into the bound cache at this batch's slots (float32).
        if state_slots is not None and getattr(self, "recurrent_state_cache", None) is not None:
            # S^T LAYOUT: the kernel's final state is already in the cache layout, the torch path's is HF
            st = final_state.detach() if state_in_cache_layout else self._rec_to_cache(final_state.detach())
            self.recurrent_state_cache.index_copy_(0, state_slots[:B].to(torch.long), st.to(self.recurrent_state_cache.dtype))
        # DEBUG: persist the state AFTER CHUNK 0 (real tokens only) to localize padding leak.
        if _want_chunk0 and state_slots is not None:
            self.recurrent_chunk0_cache.index_copy_(0, state_slots[:B].to(torch.long), chunk0_state.detach().to(self.recurrent_chunk0_cache.dtype))
        out = self._prefill_out(out, z, B, T, _rank)
        return (out, final_state.detach(), conv_state_new) if return_states else out

    def _prefill_out(self, out: torch.Tensor, z: torch.Tensor, B: int, T: int, _rank) -> torch.Tensor:
        """The prefill mixer after the delta rule: gated norm of out [B, T, Hv, Dv] with z, out_proj, all-reduce."""
        _dbg("after_delta_rule", out, _rank)

        # Gated output norm
        out = out.reshape(B * T, self.num_v_heads_per_rank, self.head_v_dim)
        z_flat = z.reshape(B * T, self.num_v_heads_per_rank, self.head_v_dim)
        # Inject HF's delta rule output for verification
        if _DEBUG_DELTANET and os.environ.get("INJECT_HF_DELTA") and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            inject_path = os.path.join(_DEBUG_DIR, f"hf_delta_h{rank}.pt")
            if os.path.exists(inject_path):
                hf_delta = torch.load(inject_path)  # [8, 128] bf16
                out[:, 0] = hf_delta
        if _DEBUG_DELTANET and torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
            torch.save(out[:, 0].clone(), os.path.join(_DEBUG_DIR, "norm_input_hidden.pt"))
            torch.save(z_flat[:, 0].clone(), os.path.join(_DEBUG_DIR, "norm_input_gate.pt"))
        normed = []
        for h in range(self.num_v_heads_per_rank):
            normed.append(self._gated_norm(out[:, h], z_flat[:, h]))
        out = torch.stack(normed, dim=1).reshape(B, T, self.value_dim_per_rank)

        _dbg("after_norm", out, _rank)
        out = self._out_proj(out)
        _dbg("after_out_proj", out, _rank)
        if self.world_size > 1:
            out = prefill_all_reduce(self.tp_group, prefill_ar_input(out)).to(torch.bfloat16)
        else:
            out = out.to(torch.bfloat16)
        _dbg("after_all_reduce", out, _rank)
        return out

    def _forward_decode(self, hidden_states: torch.Tensor, state_slots: torch.Tensor | None = None) -> torch.Tensor:
        """Single-token decode using cached conv_state and recurrent_state."""
        B, T, _ = hidden_states.shape
        # Reshape to [B*T, 1, H] — each token is a separate sequence for recurrent state
        N = B * T  # number of decode tokens
        hidden_states = hidden_states.reshape(N, 1, -1)

        # Gather this batch's state from the bound cache (one slot per sequence). Reading from
        # the externally-bound cache is what carries prefill's state into decode. The kernel path
        # keeps the gathered state in locals: a tensor assigned to a module attribute in the
        # compiled graph becomes one more graph output, which each rank allocates on every step.
        has_cache = state_slots is not None and getattr(self, "conv_state_cache", None) is not None
        # state_vk: a kernel prefill leaves self.recurrent_state in the cache layout; decode must read the cache
        assert has_cache or not self.state_vk, "VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK needs the bound state caches"
        if has_cache and self._use_deltanet_decode_v3(hidden_states, N):
            # v3 gathers and scatters the states at the slots itself
            slots = state_slots[:N].to(torch.long)
            conv_state = rec_state = None
        elif has_cache:
            slots = state_slots[:N].to(torch.long)
            conv_state = self.conv_state_cache.index_select(0, slots).to(hidden_states.dtype)
            # S^T LAYOUT: back to HF [.., head_k_dim, head_v_dim] for the torch recurrence / per-op kernel
            rec_state = self._rec_from_cache(self.recurrent_state_cache.index_select(0, slots))
        else:
            slots = None
            self._init_states(N, hidden_states.device, hidden_states.dtype)
            conv_state, rec_state = self.conv_state, self.recurrent_state

        # Project
        mixed_qkv, z, b, a = self._in_proj(hidden_states)  # mixed_qkv [N, 1, conv_dim]
        z = z.reshape(N, self.num_v_heads_per_rank, self.head_v_dim)
        b = b.reshape(N, self.num_v_heads_per_rank)
        a = a.reshape(N, self.num_v_heads_per_rank)

        if slots is not None and conv_state is None:
            return self._forward_decode_kernel_v3(mixed_qkv, z, b, a, N, B, T, slots)
        if self._can_use_nki_deltanet_decode(mixed_qkv, N):
            return self._forward_decode_kernel(mixed_qkv, z, b, a, N, B, T, conv_state, rec_state, slots)
        self._decode_slots, self.conv_state, self.recurrent_state = slots, conv_state, rec_state

        # Conv1d update: prepend conv_state, take output at last position
        mixed_qkv_t = mixed_qkv.squeeze(1).unsqueeze(-1)  # [N, conv_dim, 1]
        conv_input = torch.cat([self.conv_state, mixed_qkv_t], dim=-1)  # [N, conv_dim, kernel_size]
        self.conv_state.copy_(conv_input[:, :, 1:])  # shift state
        # Write the updated conv window back into the bound cache at this batch's slots.
        if self._decode_slots is not None:
            self.conv_state_cache.index_copy_(0, self._decode_slots, self.conv_state.to(self.conv_state_cache.dtype))
        # Depthwise conv: weight is [conv_dim, 1, kernel_size]
        weight = self.conv1d.weight.squeeze(1)  # [conv_dim, kernel_size]
        conv_out = (conv_input * weight.unsqueeze(0)).sum(dim=-1)  # [N, conv_dim]
        conv_out = torch.nn.functional.silu(conv_out)

        # Split Q, K, V
        query = conv_out[:, :self.key_dim_per_rank]
        key = conv_out[:, self.key_dim_per_rank:self.key_dim_per_rank * 2]
        value = conv_out[:, self.key_dim_per_rank * 2:]
        query = query.reshape(N, self.num_k_heads_per_rank, self.head_k_dim)
        key = key.reshape(N, self.num_k_heads_per_rank, self.head_k_dim)
        value = value.reshape(N, self.num_v_heads_per_rank, self.head_v_dim)

        # Compute gate and beta
        A = -self.A_log.float().exp()
        g = A * torch.nn.functional.softplus(a.float() + self.dt_bias)
        beta = torch.sigmoid(b)

        # Expand K heads
        if self.num_v_heads_per_rank > self.num_k_heads_per_rank:
            rep = self.num_v_heads_per_rank // self.num_k_heads_per_rank
            query = query.repeat_interleave(rep, dim=1)
            key = key.repeat_interleave(rep, dim=1)

        # L2 normalize (in float32 for precision, cast back to model dtype)
        query = _l2norm(query.float(), dim=-1).to(hidden_states.dtype)
        key = _l2norm(key.float(), dim=-1).to(hidden_states.dtype)

        # Recurrent delta rule step (single token) — float32 internally
        scale = self.head_k_dim ** -0.5
        q_f = query.float() * scale
        k_f = key.float()
        v_f = value.float()
        g_f = g.float()
        b_f = beta.float()
        g_exp = g_f.unsqueeze(-1).unsqueeze(-1).exp()
        self.recurrent_state = self.recurrent_state * g_exp
        kv_mem = (self.recurrent_state * k_f.unsqueeze(-1)).sum(dim=-2)
        delta = (v_f - kv_mem) * b_f.unsqueeze(-1)
        self.recurrent_state = self.recurrent_state + k_f.unsqueeze(-1) * delta.unsqueeze(-2)
        # Write the updated recurrent state back into the bound cache (float32; S^T LAYOUT: HF -> cache layout).
        if self._decode_slots is not None:
            self.recurrent_state_cache.index_copy_(0, self._decode_slots, self._rec_to_cache(self.recurrent_state).to(self.recurrent_state_cache.dtype))
        out = (self.recurrent_state * q_f.unsqueeze(-1)).sum(dim=-2)
        out = out.to(hidden_states.dtype)

        # Gated output norm
        normed = []
        for h in range(self.num_v_heads_per_rank):
            normed.append(self._gated_norm(out[:, h], z[:, h]))
        out = torch.stack(normed, dim=1).reshape(N, 1, self.value_dim_per_rank)

        out = self._out_proj(out)
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out).to(torch.bfloat16)
        else:
            out = out.to(torch.bfloat16)
        return out.reshape(B, T, -1)

    def _can_use_nki_deltanet_decode(self, x: torch.Tensor, num_rows: int) -> bool:
        # deltanet_decode_kernel puts the rows and the head dims on the 128 partitions. It
        # supports one key head and one value head per rank. Other cases use the XLA path.
        if not can_run_kernel(x):
            return False
        return (
            envs.VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_KERNEL
            and self.num_k_heads_per_rank == 1
            and self.num_v_heads_per_rank == 1
            and self.head_k_dim <= 128
            and self.head_v_dim <= 128
            and num_rows <= 128
        )

    def _use_deltanet_decode_v3(self, x: torch.Tensor, num_rows: int) -> bool:
        # deltanet_decode_kernel_v3: one program (LNC-1), and the shapes of the v1/v2 kernels.
        return (
            envs.VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_V3
            and not self.state_vk  # S^T LAYOUT: the v3 kernel reads and writes the cache in the HF layout
            and get_logical_nc_config() == 1
            and self._can_use_nki_deltanet_decode(x, num_rows)
        )

    def _forward_decode_kernel_v3(self, mixed_qkv, z, b, a, N, B, T, slots):
        """VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_V3: _forward_decode_kernel with the slot-cache gather and
        scatter inside the kernel (deltanet_decode_kernel_v3 updates conv_state_cache / recurrent_state_cache in
        place; a pad row, slot PAD_SLOT_ID, reads zeros and is not written)."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .deltanet_decode import deltanet_decode_kernel_v3

        Dv = self.head_v_dim
        A = -self.A_log.float().exp()
        gate_params = torch.stack([A[0], self.dt_bias.float()[0]]).reshape(1, 2)
        ab = torch.cat([a.reshape(N, 1), b.reshape(N, 1)], dim=1)
        assert self.conv_state_cache.dtype == torch.bfloat16 and self.recurrent_state_cache.dtype == torch.float32, \
            "deltanet_decode_kernel_v3: bf16 conv cache, fp32 recurrent cache"
        n_slots = self.conv_state_cache.shape[0]
        slots_k = torch.where(slots >= 0, slots, torch.full_like(slots, n_slots)).to(torch.int32).reshape(N, 1)
        kernel_out = wrap_nki(deltanet_decode_kernel_v3)[1](
            mixed_qkv.reshape(N, self.conv_dim_per_rank), z.reshape(N, Dv), ab, self.conv_state_cache,
            self.recurrent_state_cache, slots_k, self.conv1d.weight.squeeze(1), gate_params,
            self.norm.weight.reshape(1, Dv), norm_external=self.num_v_splits > 1)
        if self.num_v_splits > 1:
            o = self._gated_norm(kernel_out[0], z.reshape(N, Dv), local_sumsq=kernel_out[3])
        else:
            o = kernel_out[0]
        out = self._out_proj(o.reshape(N, 1, self.value_dim_per_rank))
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out).to(torch.bfloat16)
        else:
            out = out.to(torch.bfloat16)
        return out.reshape(B, T, -1)

    def _forward_decode_kernel(self, mixed_qkv, z, b, a, N, B, T, conv_state, rec_state, slots):
        """VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_KERNEL (on by default): conv update, gates, l2norm, recurrent step and gated norm of
        _forward_decode as one NKI kernel (deltanet_decode.py; same op order). Projections, the state gather/scatter
        at the batch's slots and out_proj + all-reduce stay as in _forward_decode."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .deltanet_decode import deltanet_decode_kernel, deltanet_decode_kernel_v2

        # LNC-1 runs all rows in one program: v2 (recurrence on the Vector engine, rows on partitions) is faster
        # there. At LNC-2 each program has half the rows on 64 partitions, and v1 (PE) is faster.
        kernel = deltanet_decode_kernel_v2 if get_logical_nc_config() == 1 else deltanet_decode_kernel
        assert self.num_v_heads_per_rank == 1 and self.num_k_heads_per_rank == 1, "kernel: one k and one v head/rank"
        Dk, Dv = self.head_k_dim, self.head_v_dim
        A = -self.A_log.float().exp()
        gate_params = torch.stack([A[0], self.dt_bias.float()[0]]).reshape(1, 2)
        ab = torch.cat([a.reshape(N, 1), b.reshape(N, 1)], dim=1)
        kernel_out = wrap_nki(kernel)[get_logical_nc_config()](
            mixed_qkv.reshape(N, self.conv_dim_per_rank), z.reshape(N, Dv), ab, conv_state,
            rec_state.reshape(N, Dk, Dv).float(), self.conv1d.weight.squeeze(1), gate_params,
            self.norm.weight.reshape(1, Dv), norm_external=self.num_v_splits > 1)
        if self.num_v_splits > 1:
            # Dv split: the kernel returns the un-normed o and its local sum of squares.
            o_raw, conv_new, rec_new, sumsq = kernel_out
            o = self._gated_norm(o_raw, z.reshape(N, Dv), local_sumsq=sumsq)
        else:
            o, conv_new, rec_new = kernel_out
        if slots is not None:
            self.conv_state_cache.index_copy_(0, slots, conv_new.to(self.conv_state_cache.dtype))
            self.recurrent_state_cache.index_copy_(  # S^T LAYOUT: rec_new is HF [N, Dk, Dv]
                0, slots, self._rec_to_cache(rec_new.reshape(N, 1, Dk, Dv)).to(self.recurrent_state_cache.dtype))
        else:
            self._decode_slots = None
            self.conv_state = conv_new
            self.recurrent_state = rec_new.reshape(N, 1, Dk, Dv)
        out = self._out_proj(o.reshape(N, 1, self.value_dim_per_rank))
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out).to(torch.bfloat16)
        else:
            out = out.to(torch.bfloat16)
        return out.reshape(B, T, -1)


# =============================================================================
# Section 3b: Full Attention (Gated Attention — same as Qwen3 MoE + output gate)
# =============================================================================


class Qwen3_5MoeAttention(nn.Module):
    """Multi-head attention with TP head sharding and QK-norm."""

    def __init__(self, config: Qwen3_5MoeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.rms_norm_eps = config.rms_norm_eps
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # When world_size > num_heads, replicate attention weights across groups
        # (e.g., TP=64 with 32 heads → 2 groups of 32, each computing identically)
        self.attn_tp_size = min(self.world_size, self.num_attention_heads)
        self.rank = self.tp_group.rank_in_group

        # Attention collective group: only attn_tp_size ranks participate
        if self.world_size > self.attn_tp_size:
            self.attn_group = self.tp_group  # TODO: create proper sub-group of size attn_tp_size
            self.is_replica = self.rank >= self.attn_tp_size
        else:
            self.attn_group = self.tp_group
            self.is_replica = False
        # Decode row groups (LNC-1 with replicas): the world_size // attn_tp_size replica groups
        # load the real weights, and each group runs the decode attention for its own slice of the
        # rows (forward_decode). With one group, the replicas hold zero weights.
        self.num_attn_row_groups = (
            self.world_size // self.attn_tp_size
            if self.world_size > self.attn_tp_size and get_logical_nc_config() == 1
            and envs.VLLM_NEURON_BACKEND_QWEN35_ATTN_ROW_GROUPS
            else 1
        )
        # VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUP_RS (L1 step 0): the split prefill attention reduce-scatters its
        # row group's o_proj partial over that group (attn_tp_size consecutive ranks) instead of over the world.
        self.prefill_row_group = (
            _get_prefill_row_group(self.tp_group, self.attn_tp_size)
            if envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUP_RS and self.num_attn_row_groups > 1 else None
        )

        self.num_attention_heads_per_rank = self.num_attention_heads // self.attn_tp_size
        if self.attn_tp_size >= self.num_key_value_heads:
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.attn_tp_size // self.num_key_value_heads
        else:
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.attn_tp_size
            )
            self.num_kv_replicas = 1

        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )
        # KV block pools (row-group-local KV): one per row group, or with KVDP-local KV one per (row group, KVDP
        # slice): rank r keeps the K/V of the rows its KVDP attention reads only (_kv_pool).
        self.kvdp_local_kv = bool(envs.VLLM_NEURON_BACKEND_QWEN35_KVDP_LOCAL_KV)
        self.num_kv_pool_groups = self.num_attn_row_groups * (self.num_kv_replicas if self.kvdp_local_kv else 1)
        if self.kvdp_local_kv:
            assert envs.VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV and \
                envs.VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS, (
                    "KVDP-local KV needs ROW_GROUP_LOCAL_KV and ROW_GROUP_KV_POOLS")
            assert self.num_kv_replicas > 1 and self.num_attention_heads_per_rank == 1 and \
                self.num_key_value_heads_per_rank == 1, ("KVDP-local KV: one q and one kv head per rank")
        check_row_group_local_kv(self.num_attn_row_groups)

        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        # Q projection is doubled: first half = query, second half = output gate
        q_gate_size = q_size * 2
        o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.attn_tp_size

        # The checkpoint q_proj holds [query | gate] per head. The loaders split it at load time into
        # qkv_weight [H, query | K | V] (the decode kernel's W_qkv) and gate_weight [H, gate], so no step
        # copies a strided weight slice (the gate slice cost 119 us of GpSimd DMA per layer on trn2).
        self.qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size + 2 * kv_size, dtype=self.dtype)
        )
        self.gate_weight = nn.Parameter(
            torch.empty(self.hidden_size, q_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_layernorm = Qwen3_5MoeRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )
        self.k_layernorm = Qwen3_5MoeRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )

        self.q_size = q_size
        self.q_gate_size = q_gate_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        self.k_cache = None
        self.v_cache = None

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        qkv_loader = fused_qkv_weight_loader(
            q_size=self.q_gate_size,
            kv_size=self.kv_size,
            shard_dim=1,
            num_shards=self.attn_tp_size,
            is_storage_transposed=True,
            num_kv_replicas=self.num_kv_replicas,
        )
        o_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=(self.num_attention_heads * self.head_dim)
            // self.attn_tp_size,
            num_shards=self.attn_tp_size,
            is_storage_transposed=True,
        )
        if self.num_attn_row_groups > 1:
            qkv_loader = modulo_shard_loader(qkv_loader, self.attn_tp_size)
            o_loader = modulo_shard_loader(o_loader, self.attn_tp_size)
        hpr, d = self.num_attention_heads_per_rank, self.head_dim
        set_weight_loader(self.qkv_weight, split_qkv_gate_loader(qkv_loader, hpr, d, "qkv"))
        set_weight_loader(self.gate_weight, split_qkv_gate_loader(qkv_loader, hpr, d, "gate"))
        set_weight_loader(self.o_proj_weight, o_loader)

    def _write_kv_cache(
        self,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
        num_kv_heads: int,
    ) -> None:
        # k_flat and v_flat are [num_kv_heads * num_tokens, head_dim], head-major.
        # paged_slot_indices sends a PAD_SLOT_ID (-1) slot to the null block.
        # A raw -1 // block_size gives block -1, which is the last block of a live sequence.
        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )
        head_indices_for_put = torch.arange(
            num_kv_heads, dtype=torch.long, device=slot_mapping.device,
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(num_kv_heads)
        position_indices_for_put = position_indices.repeat(num_kv_heads)

        if self.k_cache.dtype == torch.float8_e4m3fn:
            # fp8 KV cache (--kv-cache-dtype fp8): static scale 1.0 (no checkpoint k/v scales, vLLM's default), so
            # quantize = clamp to the e4m3 range + cast, as attention_block_tkg quantizes the active K/V
            k_flat = k_flat.float().clamp(-FP8_KV_MAX, FP8_KV_MAX)
            v_flat = v_flat.float().clamp(-FP8_KV_MAX, FP8_KV_MAX)
        self.k_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            k_flat.to(self.k_cache.dtype),
        )
        self.v_cache.index_put_(
            (block_indices_for_put, head_indices_for_put, position_indices_for_put),
            v_flat.to(self.v_cache.dtype),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ):
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata, rank=rank,
            )
        else:
            # No all_gather needed — all ranks have full T (no SP)
            return self.forward_prefill(
                hidden_states, positions, position_embeddings, attn_metadata, rank=rank,
            )

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_weight,
        ).squeeze(0)

        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        gate = hidden_states @ self.gate_weight  # [T, num_heads_per_rank * head_dim]

        layer_name = f"layers.{self.layer_idx}.self_attn"
        # VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT_Q: the split attention reads q of its row group's rows only, so q's
        # norm and rope run on those T / G rows; K / V keep all rows (the cache write). Per row the same ops, but on device the
        # smaller shape lowers differently and rounding moves (b128 short prompts: 35/128 rows equal; CPU score neutral).
        q_split = (envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT_Q and not attn_metadata[layer_name].get("kv_segment_size")
                   and self._prefill_attn_split(attn_metadata[layer_name].get("prefill_num_seqs", 1), rank))
        cos, sin = position_embeddings
        cos_q, sin_q = cos, sin
        if q_split:
            g_q, G_q = self._row_group(rank), self.num_attn_row_groups
            q, cos_q, sin_q = (_row_group_rows(x, g_q, G_q) for x in (q, cos, sin))

        q = q.view(q.shape[0], self.num_attention_heads_per_rank, self.head_dim)
        q = q.transpose(0, 1)  # [H, T (or T / G), D]
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(0, 1)
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(0, 1)

        q = self.q_layernorm(q)
        k = self.k_layernorm(k)

        if q_split:
            q, _ = apply_rotary_pos_emb(q, q, cos_q, sin_q)
            _, k = apply_rotary_pos_emb(k, k, cos, sin)
        else:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        tok_row_groups = attn_metadata[layer_name].get("tok_row_groups")
        if tok_row_groups is not None and rank is not None:  # row-group-local KV: this group's requests only
            slot_mapping = _prefill_slots_for_row_group(slot_mapping, tok_row_groups, rank, self.attn_tp_size,
                                                        mine=self._kv_pool(rank))
        k_flat = k.reshape(-1, self.head_dim)
        v_flat = v.reshape(-1, self.head_dim)
        self._write_kv_cache(
            k_flat, v_flat, slot_mapping, block_size, self.num_key_value_heads_per_rank,
        )

        num_prefill_seqs = attn_metadata[layer_name].get("prefill_num_seqs", 1)

        if kv_segment_size:
            if num_prefill_seqs > 1:
                raise NotImplementedError(
                    "Batched prefill (prefill_num_seqs > 1) is not supported with "
                    "segmented/prefix-cached attention yet; only the plain flash path is."
                )
            attn_output = NF.segmented_attention(
                q, k_cache=self.k_cache, v_cache=self.v_cache,
                block_tables=block_table, prior_tokens=cached_seq_len,
                block_size=block_size, kv_segment_size=kv_segment_size,
                scale=self.scaling, tp_q=True, tp_out=True,
            )
            # [H, D, T] -> [T, H*D]
            attn_flat = attn_output.permute(2, 0, 1).reshape(
                -1, self.num_attention_heads_per_rank * self.head_dim
            )
        elif self._prefill_attn_split(num_prefill_seqs, rank):
            # VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT: this replica group's sequences only (the batched branch
            # below for B_seq / G sequences), then its rows of the reduce input; the other groups fill the rest.
            G = self.num_attn_row_groups
            g = self._row_group(rank)
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)
            H_pr, D, B_seq = self.num_attention_heads_per_rank, self.head_dim, num_prefill_seqs
            T_pad, S = tokens // B_seq, num_prefill_seqs // G
            k_g, v_g = (_row_group_rows(x.reshape(H_pr, B_seq, T_pad, D), g, G, dim=1) for x in (k, v))
            q_g = (q.reshape(H_pr, S, T_pad, D) if q_split
                   else _row_group_rows(q.reshape(H_pr, B_seq, T_pad, D), g, G, dim=1))
            q_f = q_g.permute(1, 0, 3, 2).reshape(S * H_pr, D, T_pad)
            k_f = k_g.permute(1, 0, 3, 2).reshape(S * H_pr, D, T_pad)
            v_f = v_g.permute(1, 0, 2, 3).reshape(S * H_pr, T_pad, D)
            chunk_outs = [
                self._prefill_flash(q_f[i:i + 16], k_f[i:i + 16], v_f[i:i + 16])
                for i in range(0, S * H_pr, 16)
            ]
            attn_g = torch.cat(chunk_outs, dim=0).reshape(S, H_pr, D, T_pad).permute(0, 3, 1, 2).reshape(
                S * T_pad, H_pr * D)
            x_g = _row_group_rows(hidden_states, g, G)
            attn_g = attn_g * torch.sigmoid(x_g @ self.gate_weight)
            o_g = NF.o_proj(attn_g.unsqueeze(0), self.o_proj_weight).squeeze(0)
            if _PREFILL_SP and getattr(self, "prefill_row_group", None) is not None:
                # L1 step 0: the sum of this group's rows [T / G, H] over its attn_tp_size ranks, scattered by rows. Rank
                # r = g * attn_tp_size + j gets rows j * T / TP of block g, i.e. global rows r * T / TP: the rows the world
                # reduce-scatter of the zero-padded [T, H] below gives it, without moving the other groups' zeros.
                return self.prefill_row_group.reduce_scatter(o_g.reshape(-1, o_g.shape[-1]), dim=0).contiguous()
            attn_output = _place_row_group(o_g, g, G)
            if self.attn_tp_size > 1:
                attn_output = prefill_all_reduce(self.attn_group, attn_output)
            return attn_output.contiguous()
        elif num_prefill_seqs > 1:
            # Batched prefill: fold B_seq into the flash batch dim so each sequence attends
            # only within its own T_pad tokens (right-pad + causal masks intra-row padding;
            # separate flash batch rows cannot leak across sequences). The attention_cte
            # flash kernel caps batch at 16, so chunk the folded [B_seq*H_pr] batch into
            # <=16-row calls (unrolls statically since B_seq/H_pr are Python ints).
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)
            H_pr = self.num_attention_heads_per_rank
            D = self.head_dim
            B_seq = num_prefill_seqs
            T_pad = tokens // B_seq
            # q,k: [H_pr, N, D] -> [B_seq*H_pr, D, T_pad] (tp_q/tp_k=False layout).
            # Token n = s*T_pad + t, so reshape(H_pr,B_seq,T_pad,D) then fold seq into batch.
            q_f = q.reshape(H_pr, B_seq, T_pad, D).permute(1, 0, 3, 2).reshape(B_seq * H_pr, D, T_pad)
            k_f = k.reshape(H_pr, B_seq, T_pad, D).permute(1, 0, 3, 2).reshape(B_seq * H_pr, D, T_pad)
            # v is always [B, S, D]
            v_f = v.reshape(H_pr, B_seq, T_pad, D).permute(1, 0, 2, 3).reshape(B_seq * H_pr, T_pad, D)
            rows = B_seq * H_pr
            MAX_FLASH_BATCH = 16
            chunk_outs = []
            for _start in range(0, rows, MAX_FLASH_BATCH):
                _end = min(_start + MAX_FLASH_BATCH, rows)
                chunk_outs.append(self._prefill_flash(q_f[_start:_end], k_f[_start:_end], v_f[_start:_end]))
            # each chunk: [chunk, D, T_pad]; concat -> [B_seq*H_pr, D, T_pad]
            attn_output = torch.cat(chunk_outs, dim=0)
            # unfold to flat [N, H_pr*D] with token order n = s*T_pad + t, feature = h*D + d
            attn_flat = (
                attn_output.reshape(B_seq, H_pr, D, T_pad)
                .permute(0, 3, 1, 2)
                .reshape(tokens, H_pr * D)
            )
        else:
            k = k.repeat_interleave(self.num_key_value_groups, dim=0)
            v = v.repeat_interleave(self.num_key_value_groups, dim=0)
            q_flash = q.transpose(1, 2)
            k_flash = k.transpose(1, 2)
            v_flash = v
            attn_output = self._prefill_flash(q_flash, k_flash, v_flash)
            # [H, D, T] -> [T, H*D]
            attn_flat = attn_output.permute(2, 0, 1).reshape(
                -1, self.num_attention_heads_per_rank * self.head_dim
            )

        # Apply output gate: sigmoid(gate) * attn_output, then o_proj
        attn_output = attn_flat * torch.sigmoid(gate)
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight)
        attn_output = attn_output.squeeze(0)
        if self.num_attn_row_groups > 1:
            # The replicas hold the real weights: keep only the first group's output in the sum.
            attn_output = attn_output * self._first_group_mask(rank, attn_output.dtype)

        if self.attn_tp_size > 1:
            attn_output = prefill_all_reduce(self.attn_group, attn_output)

        return attn_output.contiguous()

    def _prefill_flash(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Causal attention of a prefill, q, k [B, D, S], v [B, S, D] -> [B, D, S]: NF.flash_attention, or under
        VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_KERNEL the nkilib attention_cte kernel itself, as NF.flash_attention's
        kernel branch calls it. The kernel takes head_dim <= 512 (d tiled by 128), but NF.flash_attention caps D at 128,
        so Qwen3.5's head_dim 256 otherwise runs its torch fallback in XLA (trn3 16384-row steps: ~18.6 ms per step).
        Only for sequences of at least VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_MIN_TPAD tokens (_d256_kernel_len)."""
        if _d256_kernel_len(q.shape[2]) and can_run_kernel(v) and v.shape[2] <= 512:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from vllm_neuron.functional.attention.attention_cte import jitted_attention_cte
            return wrap_nki(jitted_attention_cte)[get_logical_nc_config()](
                q=q * self.scaling, k=k, v=v, scale=1.0, causal_mask=True, sliding_window=0, tp_q=False, tp_k=False,
                tp_out=True, cache_softmax=False, softmax_dtype=torch.float32)
        return NF.flash_attention(q, k, v, scale=self.scaling, tp_q=False, tp_out=True)

    def _prefill_attn_split(self, num_prefill_seqs: int, rank: torch.Tensor | None) -> bool:
        return bool(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT and self.num_attn_row_groups > 1
                    and rank is not None and num_prefill_seqs % self.num_attn_row_groups == 0)

    def _row_group(self, rank: torch.Tensor) -> torch.Tensor:
        # Replica group of this rank, [1] int64. A tensor, because all ranks share one graph.
        return (rank.reshape(-1)[:1].to(torch.int64) // self.attn_tp_size)

    def _first_group_mask(self, rank: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return (self._row_group(rank) == 0).to(dtype)

    def _group_local_slots(self, slots: torch.Tensor, rank: torch.Tensor, pad: int) -> torch.Tensor:
        """Row-group-local KV (VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV): this rank's pool holds only its row
        group's blocks, so the rows of the other groups (rows [g N / G, (g + 1) N / G) are group g's) get slot `pad`
        and are not written here. slots: [N] group-local slot ids."""
        P = self.num_kv_pool_groups
        rows = torch.arange(slots.shape[0], device=slots.device) // (slots.shape[0] // P)
        return torch.where(rows == self._kv_pool(rank), slots, torch.full_like(slots, pad))

    def _kv_pool(self, rank: torch.Tensor) -> torch.Tensor:
        """[1] int64: the KV block pool of this rank: its row group, or with KVDP-local KV row group * K + its
        KVDP slice (rank % K: the K ranks sharing a kv head in a row group are consecutive)."""
        if not self.kvdp_local_kv:
            return self._row_group(rank)
        K = self.num_kv_replicas
        return self._row_group(rank) * K + rank.reshape(-1)[:1].to(torch.int64) % K

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
        rank: torch.Tensor | None = None,
    ):
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        nkh = self.num_key_value_heads_per_rank
        X = hidden_states.view(B, S_decode, hidden)
        cos, sin = position_embeddings

        G = self.num_attn_row_groups
        if G > 1 and B % G == 0:
            # Row split: replica group g runs the attention for rows [g * B / G, (g + 1) * B / G)
            # and puts its o_proj partial in those rows of a zero [B * S, H] output. The all-reduce
            # over all ranks then sums each row once. The group's rows are one contiguous block of a
            # [G, ...] view at a runtime offset: row_block_kernel copies it with one hardware-DGE DMA at a
            # register offset. A torch index_select with the runtime g lowers to GpSimd software-DGE
            # gathers (~270 us per attention layer on trn3).
            Bs = B // G
            g = self._row_group(rank)
            g_i32 = g.to(torch.int32).reshape(1, 1)

            def group_rows(t):
                rest = t.shape[1:]
                t3 = t.reshape(G, t.shape[0] // G, -1)
                if can_run_kernel(t):
                    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

                    from .row_block import row_block_kernel

                    blk = wrap_nki(row_block_kernel)[1](t3, g_i32)
                else:
                    blk = t3.index_select(0, g)
                return blk.reshape(-1, *rest)

            output_g, _, _ = self._decode_attention_rows(
                group_rows(X), group_rows(positions.reshape(B * S_decode)), group_rows(cos),
                group_rows(sin), group_rows(block_table), Bs, S_decode, S_ctx, block_size,
            )
            one_hot = (torch.arange(G, device=hidden_states.device) == g).to(output_g.dtype)
            output = (one_hot.view(G, 1, 1) * output_g.view(1, Bs * S_decode, hidden)).reshape(tokens, hidden)
            # Every rank keeps the K/V of all rows: the runner can move a sequence to another row (and
            # group) on the next step. With row-group-local KV a sequence stays in its group, and a rank
            # writes only its group's rows. Compute them as forward_prefill does. The zero term makes the cache
            # write depend on the kernel output, so it runs after the kernel reads the cache. Without it,
            # XLA copies the full K/V cache to keep the kernel's read of the old values (60L TPOT +35 ms).
            order_after_kernel = (output_g.reshape(-1)[:1] * 0).to(hidden_states.dtype)
            kv = ((hidden_states + order_after_kernel) @ self.qkv_weight)[:, self.q_size:]
            k, v = torch.tensor_split(kv, [self.kv_size], dim=-1)
            k = self.k_layernorm(k.view(tokens, nkh, self.head_dim).transpose(0, 1))
            v = v.view(tokens, nkh, self.head_dim).transpose(0, 1)
            _, k = apply_rotary_pos_emb(k, k, cos, sin)
            if envs.VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV:
                assert not self.kvdp_local_kv, "KVDP-local KV: decode runs in the GK (KVDP attention) only"
                slot_mapping = self._group_local_slots(slot_mapping, rank, -1)  # PAD_SLOT_ID: the null block
            self._write_kv_cache(
                k.reshape(-1, self.head_dim), v.reshape(-1, self.head_dim), slot_mapping, block_size, nkh,
            )
        else:
            assert not envs.VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV, (
                f"row-group-local KV needs the decode row groups (G={G} > 1, B={B} divisible by G)")
            output, K_new, V_new = self._decode_attention_rows(
                X, positions, cos, sin, block_table, B, S_decode, S_ctx, block_size,
            )
            # Manual KV cache update
            k_new = (
                K_new.permute(1, 2, 0).reshape(B, nkh, S_decode, self.head_dim)
                .transpose(0, 1).reshape(nkh, B * S_decode, self.head_dim)
            )
            k_new_flat = k_new.reshape(-1, self.head_dim)
            v_new_flat = V_new.transpose(0, 1).reshape(-1, self.head_dim)
            self._write_kv_cache(k_new_flat, v_new_flat, slot_mapping, block_size, nkh)
            if G > 1:
                # The replicas hold the real weights: keep only the first group's output in the sum.
                output = output * self._first_group_mask(rank, output.dtype)

        if self.attn_tp_size > 1:
            output = self.attn_group.all_reduce(output.to(self.dtype) if envs.VLLM_NEURON_BACKEND_QWEN35_DECODE_AR_BF16 else output.float()).to(self.dtype)

        return output

    def _decode_attention_rows(self, X, positions, cos, sin, block_table, B, S_decode, S_ctx, block_size):
        """Decode attention (kernel) + output gate + o_proj for the B rows of X [B, S_decode, H].

        Returns the o_proj partial [B * S_decode, H] (before the all-reduce) and the kernel's new K and V.
        """
        nkh = self.num_key_value_heads_per_rank
        cos_kernel, sin_kernel = decode_rope_tables(cos, sin, B, S_decode, self.dtype)

        pos_ids = positions.view(1, B * S_decode)
        attention_mask = NF.gen_attention_decode_mask(
            pos_ids=pos_ids.to(torch.float32),
            bs=B, q_head=self.num_attention_heads_per_rank,
            s_active=S_decode, s_prior=S_ctx, start_pos=None, block_len=block_size,
        )

        k_cache = self.k_cache.squeeze(1) if self.k_cache.dim() == 4 and nkh else self.k_cache
        v_cache = self.v_cache.squeeze(1) if self.v_cache.dim() == 4 and nkh else self.v_cache

        W_q_norm = (1.0 + self.q_layernorm.weight).view(self.head_dim, 1)
        W_k_norm = (1.0 + self.k_layernorm.weight).view(self.head_dim, 1)

        # Compute gate: [B, S, H] @ [H, q_size] -> [B, S, q_size]
        gate = torch.sigmoid((X @ self.gate_weight).reshape(B * S_decode, -1))
        W_qkv_no_gate = self.qkv_weight  # [H, q_size + 2*kv_size]

        # fp8 KV cache: the kernel quantizes the active K/V and reads the fp8 prior with these scales (1.0: no
        # dequant correction of softmax_scale or the output)
        kv_scales = {}
        if k_cache.dtype == torch.float8_e4m3fn:
            one = torch.full((1, 1), FP8_KV_SCALE, dtype=torch.float32, device=X.device)
            kv_scales = dict(k_scale=one, v_scale=one)
        # Run attention kernel without O projection
        output, K_new, V_new = NF.attention_decode(
            X=X, W_qkv=W_qkv_no_gate,
            rmsnorm_X_enabled=False,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_W_Q=W_q_norm,
            rmsnorm_QK_pre_rope_W_K=W_k_norm,
            cos=cos_kernel, sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=block_table,
            K_cache=k_cache, V_cache=v_cache,
            attention_mask=attention_mask,
            softmax_scale=self.scaling,
            update_cache=False,
            W_out=None,
            transposed_out=False, out_in_sb=False,
            **kv_scales,
        )

        # Apply gate and O projection manually
        output = output.reshape(B * S_decode, -1)
        output = output * gate
        output = (output @ self.o_proj_weight).reshape(B * S_decode, self.hidden_size)
        return output, K_new, V_new


# =============================================================================
# Section 4: MoE Experts with Shared Expert
# =============================================================================


class Qwen3_5MoeExperts(nn.Module):
    """Expert feed-forward layers with TP, EP, and shared expert.

    Qwen3.5 MoE has 512 routed experts (10 active per token) + 1 shared expert
    that is always active for every token.
    """

    def __init__(self, config: Qwen3_5MoeConfig, layer_idx: int | None = None):
        super().__init__()

        self.tp_group = get_tp_group()

        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        self.ep_enabled = vllm_config.parallel_config.enable_expert_parallel

        self.ep_degree = get_neuron_ep_degree() if self.ep_enabled else 1
        self.ep_rank = get_neuron_ep_rank() if self.ep_enabled else 0
        self.tp_degree = self.tp_group.world_size // self.ep_degree
        self.ep_tp_group = (
            get_neuron_ep_tp_group() if self.ep_enabled else self.tp_group
        )
        self.moe_group = self.tp_group

        self.total_num_experts = config.num_experts
        self.num_local_experts = config.num_experts // self.ep_degree
        self.num_experts_per_token = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.norm_topk_prob = config.norm_topk_prob

        # Routed experts: intermediate sharded across TP
        self.intermediate_size_per_rank = config.moe_intermediate_size // self.tp_degree
        self.block_size = envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK  # prefill moe_cte rows per block

        # Shared expert: intermediate sharded across full world_size (not EP-local TP)
        self.shared_intermediate_size_per_rank = (
            config.shared_expert_intermediate_size // self.tp_group.world_size
        )

        # Pre-MLP RMSNorm
        self.post_attention_layernorm = Qwen3_5MoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

        # Router (replicated on all ranks). Store it as [H, E], the layout that the router kernels
        # take. A [E, H] parameter with .T at each call makes XLA transpose 4 MB on the PE in every
        # decode step of every layer.
        self.router_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.total_num_experts, dtype=torch.bfloat16)
        )

        # Routed expert weights. FP8 experts (config.expert_weight_dtype, convert_fp8.py --mode neuron): float8_e4m3fn
        # weights (values <= 240, so trn2's float8_e4m3 reads the same bits) with fp32 128 x 128 block scales.
        # "float8_e4m3fn": 128 x 128 block scales; "float8_e4m3fn_channel": per-output-channel scales (re-quantized by
        # convert_fp8.py --mode neuron-channel), which prefill passes to nkilib's FP8 moe_cte (shard_on_i).
        w_kind = getattr(config, "expert_weight_dtype", None)
        self.fp8_experts = w_kind in ("float8_e4m3fn", "float8_e4m3fn_channel")
        self.fp8_channel = w_kind == "float8_e4m3fn_channel"
        w_dtype = torch.float8_e4m3fn if self.fp8_experts else config.torch_dtype
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.hidden_size,
                self.intermediate_size_per_rank * 2,
                dtype=w_dtype,
            ),
            requires_grad=False,
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.num_local_experts,
                self.intermediate_size_per_rank,
                self.hidden_size,
                dtype=w_dtype,
            ),
            requires_grad=False,
        )
        if self.fp8_channel:
            self.gate_up_proj_scale = nn.Parameter(torch.empty(
                self.num_local_experts, 1, self.intermediate_size_per_rank * 2, dtype=torch.float32), requires_grad=False)
            self.down_proj_scale = nn.Parameter(torch.empty(
                self.num_local_experts, 1, self.hidden_size, dtype=torch.float32), requires_grad=False)
        elif self.fp8_experts:
            bs = FP8_BLOCK
            assert self.hidden_size % bs == 0 and self.intermediate_size_per_rank % bs == 0, (
                f"FP8 experts need 128-aligned blocks: H {self.hidden_size}, I per rank {self.intermediate_size_per_rank}")
            self.gate_up_proj_scale = nn.Parameter(torch.empty(
                self.num_local_experts, self.hidden_size // bs, self.intermediate_size_per_rank * 2 // bs,
                dtype=torch.float32), requires_grad=False)
            self.down_proj_scale = nn.Parameter(torch.empty(
                self.num_local_experts, self.intermediate_size_per_rank // bs, self.hidden_size // bs,
                dtype=torch.float32), requires_grad=False)
        # Static EPLB for the bf16 prefill (VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MAP), in the layers the map covers: one
        # [slots, ...] expert tensor per projection (this rank's contiguous experts first, then its replica slots), loaded
        # instead of the [num_local_experts, ...] ones; after the load those become views of its first slots (bind_eplb_views)
        self.eplb_slots, self.eplb_layer_slots = 0, None
        m = prefill_eplb_map() if layer_idx is not None else None
        if m is not None and self.ep_degree > 1 and m["layers"][layer_idx] is not None:
            assert m["num_ranks"] == self.ep_degree and m["num_experts"] == self.total_num_experts, "EPLB map shape"
            S = self.eplb_slots = len(m["layers"][layer_idx]) // m["num_ranks"]
            self.eplb_layer_slots = m["layers"][layer_idx]
            assert self.eplb_layer_slots[self.ep_rank * S:self.ep_rank * S + self.num_local_experts] == list(
                range(self.ep_rank * self.num_local_experts, (self.ep_rank + 1) * self.num_local_experts)), \
                "a bf16 EPLB map keeps each rank's contiguous experts as its first slots (eplb_place_keep)"
            self.eplb_gate_up_weight = nn.Parameter(torch.empty(
                S, self.hidden_size, self.intermediate_size_per_rank * 2, dtype=config.torch_dtype), requires_grad=False)
            self.eplb_down_weight = nn.Parameter(torch.empty(
                S, self.intermediate_size_per_rank, self.hidden_size, dtype=config.torch_dtype), requires_grad=False)
            self.eplb_onehot = nn.Parameter(torch.empty(self.total_num_experts, S, dtype=torch.float32), requires_grad=False)
            self.eplb_rep_idx = nn.Parameter(torch.empty(S, dtype=torch.int32), requires_grad=False)
            self.eplb_n_rep = nn.Parameter(torch.empty(S, dtype=torch.int32), requires_grad=False)
            from .eplb_static import EPLB_T_MAX
            self.eplb_mine = nn.Parameter(torch.empty(EPLB_T_MAX, S, dtype=torch.bfloat16), requires_grad=False)
        # Expert permutation (VLLM_NEURON_BACKEND_QWEN35_EXPERT_PERM_MAP), in the layers the map covers: rank r holds
        # experts perm[r * E_L:(r + 1) * E_L] (loaded at load time) and selects their columns of the routing by id
        # (expert_local_ids: prefill's get_local_expert_affinities, the decode kernels' local_ids). The router keeps the
        # checkpoint's column order, so top-k breaks exact ties as HF does (the lower expert id) and the routing is the
        # contiguous placement's exactly (a permuted router changes about 1/3 of the tokens' experts: exact 10th / 11th
        # bf16 ties).
        self.expert_perm = None
        pm = expert_perm_map() if layer_idx is not None else None
        if pm is not None and self.ep_degree > 1 and pm["layers"][layer_idx] is not None:
            assert pm["num_ranks"] == self.ep_degree and pm["num_experts"] == self.total_num_experts, "expert perm map shape"
            assert not self.eplb_slots, f"layer {layer_idx}: in both the static EPLB map and the expert permutation map"
            self.expert_perm = pm["layers"][layer_idx]
            self.expert_local_ids = nn.Parameter(torch.empty(self.num_local_experts, dtype=torch.int32), requires_grad=False)

        # Shared expert weights (TP-sharded on full world_size)
        self.shared_gate_up_proj_weight = nn.Parameter(
            torch.empty(
                self.hidden_size,
                self.shared_intermediate_size_per_rank * 2,
                dtype=config.torch_dtype,
            )
        )
        self.shared_down_proj_weight = nn.Parameter(
            torch.empty(
                self.shared_intermediate_size_per_rank,
                self.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        # Shared expert gate: sigmoid(linear(x)) scales shared expert output
        self.shared_expert_gate = nn.Linear(self.hidden_size, 1, bias=False, dtype=config.torch_dtype)

        # Full (unsharded) shared expert for sequence-parallel prefill (VLLM_NEURON_BACKEND_QWEN35_PREFILL_SHARED_DP):
        # each rank runs it on its own T / TP rows (_shared_expert_dp). Decode keeps the TP-sharded copy above.
        self.shared_dp = bool(bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_SHARED_DP)
                              and self.tp_group.world_size > 1)
        if self.shared_dp:
            i_full = config.shared_expert_intermediate_size
            self.shared_gate_up_full_weight = nn.Parameter(
                torch.empty(self.hidden_size, i_full * 2, dtype=config.torch_dtype))
            self.shared_down_full_weight = nn.Parameter(torch.empty(i_full, self.hidden_size, dtype=config.torch_dtype))

        if self.fp8_experts:
            assert not self.eplb_slots and self.expert_perm is None, "FP8 experts: no static EPLB / expert permutation"
        self._setup_weight_loaders()

    def _setup_eplb_weight_loaders(self):
        """Static EPLB (bf16): the [slots, ...] expert tensors load this rank's map slots (contiguous experts, then replicas)
        from the fused checkpoint tensors, one expert-range loader per run of consecutive ids; the routing tables come
        from eplb_static.rank_tables (any checkpoint key as the source, see load_weights)."""
        from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

        from .eplb_static import rank_tables, replica_mask

        S = self.eplb_slots
        with torch.device("cpu"):  # __init__ may run under the meta device: these are real tables for the loaders
            ids, onehot, rep_idx, n_rep = rank_tables(self.eplb_layer_slots, self.ep_rank, S, self.total_num_experts)
            mine = replica_mask(rep_idx, n_rep)
        self._set_expert_loaders(self.eplb_gate_up_weight, self.eplb_down_weight, ids)
        for name, table in (("eplb_onehot", onehot), ("eplb_rep_idx", rep_idx), ("eplb_n_rep", n_rep), ("eplb_mine", mine)):
            set_weight_loader(getattr(self, name), SafetensorsWeightLoader(transform=lambda slices, rank, t=table: t.clone()))

    def bind_eplb_views(self):
        """After the load: the [num_local_experts, ...] expert parameters (decode, and prefill without the map) become views
        of the first slots of the loaded [slots, ...] tensors, so the replica slot is the only extra HBM."""
        if not self.eplb_slots:
            return
        E = self.num_local_experts
        self.gate_up_proj_weight = nn.Parameter(self.eplb_gate_up_weight.data[:E], requires_grad=False)
        self.down_proj_weight = nn.Parameter(self.eplb_down_weight.data[:E], requires_grad=False)

    def _prefill_use_eplb(self, rows: int, num_prefill_seqs: int = 1) -> bool:
        """Static EPLB (prefill_eplb_map) for this prefill step: a layer the map covers, at least
        VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_ROWS rows (default 8192), and sequences padded to at least
        VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_TPAD tokens (default 1024): EPLB pays on long-prompt steps (b128 x ~1.5k,
        8 x 2048 rows), not on the short-prompt step (b128S, 128 x 64 rows: +27 ms TTFT on trn2, d2-321)."""
        return bool(self.eplb_slots and rows >= envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_ROWS
                    and rows // max(num_prefill_seqs, 1) >= envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_TPAD)

    def _prefill_block_size(self, rows: int, num_prefill_seqs: int = 1) -> int:
        """The prefill moe_cte block size of this step: VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK for sequences padded
        to at least VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK_MIN_TPAD tokens (default 1024), else 256: 512-row blocks
        pay on long-prompt steps (b128 x ~1.5k: -0.14 s), not on b128S (128 x 64 rows: +8 ms TTFT on trn2, d2-321)."""
        if rows // max(num_prefill_seqs, 1) >= envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK_MIN_TPAD:
            return self.block_size
        return 256

    def _set_expert_loaders(self, gate_up, down, ids):
        """gate_up / down load the experts ids (in order) from the fused checkpoint tensors."""
        set_weight_loader(gate_up, expert_runs_loader(ids, lambda a, b: expert_gate_up_weight_loader(
            num_experts=b - a, shard_size=self.intermediate_size_per_rank * 2, num_shards=self.tp_degree, fused=True,
            ep_start=a, ep_end=b)))
        set_weight_loader(down, expert_runs_loader(ids, lambda a, b: expert_down_weight_loader(
            num_experts=b - a, shard_size=self.intermediate_size_per_rank, num_shards=self.tp_degree, fused=True,
            ep_start=a, ep_end=b)))

    def _setup_weight_loaders(self):
        perm = getattr(self, "expert_perm", None)
        set_weight_loader(self.router_weight, router_weight_loader(self.hidden_size))
        set_weight_loader(
            self.post_attention_layernorm.weight,
            last_dim_padding_weight_loader(self.hidden_size),
        )

        ep_start = self.ep_rank * self.num_local_experts if self.ep_degree > 1 else None
        ep_end = (self.ep_rank + 1) * self.num_local_experts if self.ep_degree > 1 else None

        if perm is not None:
            self._set_expert_loaders(self.gate_up_proj_weight, self.down_proj_weight, perm[ep_start:ep_end])
            # explicitly on the CPU: __init__ runs under the meta device, and a meta tensor here would load as garbage
            ids = torch.tensor(perm[ep_start:ep_end], dtype=torch.int32, device="cpu")
            set_weight_loader(self.expert_local_ids, SafetensorsWeightLoader(transform=lambda slices, rank, t=ids: t.clone()))
        else:
            set_weight_loader(
                self.gate_up_proj_weight,
                expert_gate_up_weight_loader(
                    num_experts=self.num_local_experts,
                    shard_size=self.intermediate_size_per_rank * 2,
                    num_shards=self.tp_degree,
                    fused=True,
                    ep_start=ep_start,
                    ep_end=ep_end,
                ),
            )
            set_weight_loader(
                self.down_proj_weight,
                expert_down_weight_loader(
                    num_experts=self.num_local_experts,
                    shard_size=self.intermediate_size_per_rank,
                    num_shards=self.tp_degree,
                    fused=True,
                    ep_start=ep_start,
                    ep_end=ep_end,
                ),
            )
            if self.fp8_channel:
                # Per-output-channel scales: checkpoint [E, 2I, 1] / [E, H, 1] -> [E_L, 1, 2I/TP] / [E_L, 1, H].
                set_weight_loader(self.gate_up_proj_scale, expert_gate_up_weight_loader(
                    num_experts=self.num_local_experts, shard_size=self.intermediate_size_per_rank * 2,
                    num_shards=self.tp_degree, fused=True, ep_start=ep_start, ep_end=ep_end))
                set_weight_loader(self.down_proj_scale, SafetensorsWeightLoader(
                    transform=lambda slices, rank, a=ep_start, b=ep_end: (
                        slices[0][a:b] if a is not None else slices[0][:]).transpose(1, 2).contiguous()))
            elif self.fp8_experts:
                # The block scales shard like their weights, in units of 128 x 128 blocks.
                set_weight_loader(self.gate_up_proj_scale, expert_gate_up_weight_loader(
                    num_experts=self.num_local_experts, shard_size=self.intermediate_size_per_rank * 2 // FP8_BLOCK,
                    num_shards=self.tp_degree, fused=True, ep_start=ep_start, ep_end=ep_end))
                set_weight_loader(self.down_proj_scale, expert_down_weight_loader(
                    num_experts=self.num_local_experts, shard_size=self.intermediate_size_per_rank // FP8_BLOCK,
                    num_shards=self.tp_degree, fused=True, ep_start=ep_start, ep_end=ep_end))
        if self.eplb_slots:
            self._setup_eplb_weight_loaders()

        # Shared expert: sharded on full world_size (not EP-local)
        set_weight_loader(
            self.shared_gate_up_proj_weight,
            shared_expert_gate_up_weight_loader(
                shard_size=self.shared_intermediate_size_per_rank * 2,
                num_shards=self.tp_group.world_size,
            ),
        )
        set_weight_loader(
            self.shared_down_proj_weight,
            shared_expert_down_weight_loader(
                shard_size=self.shared_intermediate_size_per_rank,
                num_shards=self.tp_group.world_size,
            ),
        )
        if self.shared_dp:
            i_full = self.shared_down_full_weight.shape[0]
            set_weight_loader(self.shared_gate_up_full_weight,
                              shared_expert_gate_up_weight_loader(shard_size=i_full * 2, num_shards=1))
            set_weight_loader(self.shared_down_full_weight,
                              shared_expert_down_weight_loader(shard_size=i_full, num_shards=1))

    def _routed_decode_lnc1(self, hidden_states: torch.Tensor, rank_id: torch.Tensor) -> torch.Tensor:
        # Same steps as NF.moe_block_tkg with router_pre_norm: RMSNorm, router (softmax, top-k,
        # renorm, scattered to [T, E]), then the static all-expert MoE TKG with POST_SCALE
        # affinities. The scattered affinities are 0 for the experts that a token did not
        # select, so the kernel needs no mask, and it reads expert_index for its shape only.
        normed = self.post_attention_layernorm(hidden_states)
        expert_affinities = NF.router(
            hidden_states=normed,
            router_weights=self.router_weight,
            top_k=self.num_experts_per_token,
            activation="softmax",
            computation_dtype=torch.bfloat16,
            router_computation_order=RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER,
        )
        expert_index = torch.zeros(
            normed.shape[0], self.num_experts_per_token, dtype=torch.int32, device=normed.device
        )
        return NF.moe_tkg(
            hidden_input=normed,
            expert_gate_up_weights=self.gate_up_proj_weight.reshape(
                self.num_local_experts, self.hidden_size, 2, self.intermediate_size_per_rank
            ),
            expert_down_weights=self.down_proj_weight,
            expert_affinities=expert_affinities,
            expert_index=expert_index,
            is_all_expert=True,
            rank_id=rank_id,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.SiLU,
        )

    def _use_bf16_moe_block(self, hidden_states: torch.Tensor) -> bool:
        """bf16_moe_block_prequant_kernel: LNC-1 decode (one program, T <= 128 tokens) with the fused MoE all-reduce
        and expert parallelism, 2 or more local experts and a shared expert slice of at most 32 columns."""
        return (
            envs.VLLM_NEURON_BACKEND_QWEN35_BF16_MOE_BLOCK
            and can_run_kernel(hidden_states)
            and get_logical_nc_config() == 1
            and hidden_states.numel() // hidden_states.shape[-1] <= 128
            and self._use_fused_moe_all_reduce()
            and self.ep_degree > 1
            and self.num_local_experts >= 2
            and self.shared_intermediate_size_per_rank <= 32
        )

    def _use_fp8_moe_block_tkg(self, hidden_states: torch.Tensor) -> bool:
        """nkilib moe_block_tkg with FP8 row quantization for the decode MoE: per-channel FP8 experts
        (expert_weight_dtype "float8_e4m3fn_channel"), LNC 2 and VLLM_NEURON_BACKEND_QWEN35_FP8_MOE_TKG (default on).
        Else _routed_decode_fp8 (XLA dequantization, slow)."""
        return (
            can_run_kernel(hidden_states)
            and envs.VLLM_NEURON_BACKEND_QWEN35_FP8_MOE_TKG
            and self.fp8_channel
            and get_logical_nc_config() == 2
        )

    def _bf16_moe_block_decode(self, hidden_states: torch.Tensor, ep_rank: torch.Tensor) -> torch.Tensor:
        """The LNC-1 decode MoE block (routed experts + gated shared expert) as one kernel, then the fused fp32
        MoE all-reduce. The norm and the router stay in the graph (the same calls as _routed_decode_lnc1)."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .bf16_moe_block import bf16_moe_block_prequant_kernel
        from .row_block import row_block_kernel

        H = hidden_states.shape[-1]
        x = hidden_states.reshape(-1, H)
        T_real = x.shape[0]
        T = max(4, -(-T_real // 4) * 4)  # the kernel takes T % 4 == 0; zero rows give zero outputs
        if T > T_real:
            x = torch.cat([x, torch.zeros(T - T_real, H, dtype=x.dtype, device=x.device)], dim=0)
        E_L = self.num_local_experts
        normed = self.post_attention_layernorm(x)
        expert_affinities = NF.router(
            hidden_states=normed,
            router_weights=self.router_weight,
            top_k=self.num_experts_per_token,
            activation="softmax",
            computation_dtype=torch.bfloat16,
            router_computation_order=RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER,
        )
        # This rank's columns [ep_rank * E_L, (ep_rank + 1) * E_L) of the scattered [T, E] affinities, as one
        # register-offset DMA (a runtime index_select lowers to GpSimd gathers).
        aff_groups = expert_affinities.reshape(T, self.total_num_experts // E_L, E_L).transpose(0, 1).contiguous()
        aff_local = wrap_nki(row_block_kernel)[1](aff_groups, ep_rank.reshape(1, 1).to(torch.int32)).float()
        out = wrap_nki(bf16_moe_block_prequant_kernel)[1](
            normed, aff_local, self.gate_up_proj_weight, self.down_proj_weight,
            self.shared_gate_up_proj_weight, self.shared_down_proj_weight,
            self.shared_expert_gate.weight.reshape(H, 1))
        out = self.moe_group.all_reduce(out[:T_real]).to(hidden_states.dtype)
        return out.reshape(hidden_states.shape)

    def _shared_expert_dp(self, x: torch.Tensor) -> torch.Tensor:
        """The shared expert on this rank's own rows with the full (unsharded) weights, no collective
        (VLLM_NEURON_BACKEND_QWEN35_PREFILL_SHARED_DP, sequence-parallel prefill): HF's bf16 Qwen3_5MoeMLP,
        down_proj(act_fn(gate_proj(x)) * up_proj(x)), times sigmoid(shared_expert_gate(x)). The TP-sharded copy makes
        every rank stream all T rows for its 1 / TP of the intermediate."""
        bf = torch.bfloat16
        x = x.to(bf)
        i_size = self.shared_down_full_weight.shape[0]
        gate_up = x @ self.shared_gate_up_full_weight.to(bf)
        activated = torch.nn.functional.silu(gate_up[..., :i_size]) * gate_up[..., i_size:]
        output = activated @ self.shared_down_full_weight.to(bf)
        return torch.sigmoid(self.shared_expert_gate(x)) * output

    def _shared_expert_forward(self, hidden_states: torch.Tensor, reduce: bool = True) -> torch.Tensor:
        """Shared expert: always-on SiLU-gated MLP with TP all-reduce + output gate.

        With reduce=False, return this rank's gated fp32 partial instead. The gate is per
        token and the same on every rank, so sigmoid(g) * all_reduce(p) equals
        all_reduce(sigmoid(g) * p), and the caller can add the partial to the routed partial
        before one all-reduce.
        """
        # gate_up: [T, H] @ [H, I*2/TP] -> [T, I*2/TP]
        i_size = self.shared_intermediate_size_per_rank
        expert_gate = None
        if prefill_bf16_mm(hidden_states):
            # HF's Qwen3_5MoeMLP in bf16: down_proj(act_fn(gate_proj(x)) * up_proj(x)); this rank's partial in fp32.
            # shared_expert_gate's [H, 1] column rides on the gate_up matmul (one matmul over x instead of two; the
            # separate [H -> 1] Linear transposed the whole activation). Same bf16 logit as HF's bf16 Linear.
            bf = torch.bfloat16
            w = torch.cat([self.shared_gate_up_proj_weight.to(bf), self.shared_expert_gate.weight.t().to(bf)], dim=1)
            gate_up = hidden_states.to(bf) @ w
            gate = gate_up[..., :i_size]
            up = gate_up[..., i_size:2 * i_size]
            expert_gate = torch.sigmoid(gate_up[..., 2 * i_size:])
            activated = torch.nn.functional.silu(gate) * up
            output = (activated @ self.shared_down_proj_weight.to(bf)).float()
        else:
            gate_up = hidden_states.float() @ self.shared_gate_up_proj_weight.float()
            gate = gate_up[..., :i_size]
            up = gate_up[..., i_size:]
            activated = torch.nn.functional.silu(gate) * up
            # down: [T, I/TP] @ [I/TP, H] -> [T, H]
            output = activated @ self.shared_down_proj_weight.float()
        if not reduce:
            if expert_gate is None:
                expert_gate = torch.sigmoid(self.shared_expert_gate(hidden_states))
            return expert_gate.float() * output
        # All-reduce across full TP group
        if self.tp_group.world_size > 1:
            output = self.tp_group.all_reduce(prefill_ar_input(output))
        output = output.to(hidden_states.dtype)
        # Apply shared expert gate: sigmoid(linear(x)) * output (computed after the all-reduce when not folded)
        if expert_gate is None:
            expert_gate = torch.sigmoid(self.shared_expert_gate(hidden_states))
        output = expert_gate * output
        return output

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        is_decode: bool,
        rank: torch.Tensor,
        num_prefill_seqs: int = 1,
        after_ag: list | None = None,
    ) -> torch.Tensor:
        if is_decode:
            return self.forward_decode(hidden_states, rank)
        else:
            return self.forward_prefill(hidden_states, positions, rank, num_prefill_seqs=num_prefill_seqs, after_ag=after_ag)

    def _use_fused_moe_all_reduce(self) -> bool:
        """One all-reduce of (routed + gated shared) partials instead of a routed all-reduce plus a
        shared-expert all-reduce. Needs the two groups to be the same ranks. Decode always; prefill
        only under VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL (with fp32 all-reduces the fused
        one made a 12L batch-128 prefill 4.7% slower; with bf16 prefill all-reduces the two run
        back to back, exposed, at the end of the layer)."""
        return (
            envs.VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR
            and self.moe_group.world_size > 1
            and self.moe_group is self.tp_group
        )

    def routed_expert_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """This rank's routed expert weights in bf16: [E_L, H, 2 I] and [E_L, I, H] (FP8 experts: dequantized)."""
        if not self.fp8_experts:
            return self.gate_up_proj_weight, self.down_proj_weight
        return (self._fp8_dequant(self.gate_up_proj_weight, self.gate_up_proj_scale),
                self._fp8_dequant(self.down_proj_weight, self.down_proj_scale))

    def _fp8_dequant(self, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """bf16 [E, R, C] from FP8 weights and their scales (block [E, R/128, C/128] or per-channel [E, 1, C])."""
        if self.fp8_channel:
            return (w.to(torch.float32) * s).to(torch.bfloat16)
        return fp8_block_dequant(w, s)

    def _routed_decode_fp8(self, hidden_states: torch.Tensor, ep_rank: torch.Tensor) -> torch.Tensor:
        """FP8 experts, decode: this rank's routed partial [T, H] (before the MoE all-reduce). HF's Qwen3_5Moe routing:
        bf16 router logits, fp32 softmax, top-k, renormalized. T * top_k <= E_L: each top-k slot gathers its expert's
        FP8 weights (a slot whose expert is on another rank gathers expert 0 with weight 0) and dequantizes only those;
        else all local experts are dequantized."""
        bf = torch.bfloat16
        x = hidden_states.reshape(-1, self.hidden_size)
        T, k, E_L, I = x.shape[0], self.num_experts_per_token, self.num_local_experts, self.intermediate_size_per_rank
        normed = self.post_attention_layernorm(x).to(bf)
        probs = torch.softmax((normed @ self.router_weight.to(bf)).float(), dim=-1)
        top_w, top_i = probs.topk(k, dim=-1)
        if self.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        top_w = top_w.to(bf).float()  # HF casts the routing weights to the hidden dtype
        local = top_i - ep_rank.reshape(1, 1).to(top_i.dtype) * E_L
        is_local = (local >= 0) & (local < E_L)
        w = torch.where(is_local, top_w, torch.zeros_like(top_w))
        if T * k <= E_L:
            idx = torch.where(is_local, local, torch.zeros_like(local)).reshape(-1)
            gu = self._fp8_dequant(self.gate_up_proj_weight.index_select(0, idx), self.gate_up_proj_scale.index_select(0, idx))
            dn = self._fp8_dequant(self.down_proj_weight.index_select(0, idx), self.down_proj_scale.index_select(0, idx))
            xs = normed.repeat_interleave(k, dim=0).unsqueeze(1)  # [T k, 1, H]
            h = torch.bmm(xs, gu)  # [T k, 1, 2 I]
            act = torch.nn.functional.silu(h[..., :I]) * h[..., I:]
            out = torch.bmm(act, dn).squeeze(1).float()  # [T k, H]
            out = (out * w.reshape(-1, 1)).reshape(T, k, self.hidden_size).sum(dim=1)
        else:
            gu, dn = self.routed_expert_weights()
            h = torch.einsum("th,ehi->eti", normed, gu)
            act = torch.nn.functional.silu(h[..., :I]) * h[..., I:]
            out_e = torch.einsum("eti,eih->eth", act, dn).float()  # [E_L, T, H]
            aff = torch.zeros(T, E_L, dtype=torch.float32, device=x.device)
            aff = aff.scatter_add(1, torch.where(is_local, local, torch.zeros_like(local)), w)
            out = torch.einsum("eth,te->th", out_e, aff)
        return out.to(hidden_states.dtype)

    def forward_decode(self, hidden_states: torch.Tensor, rank: torch.Tensor):
        # These decode paths take this rank's experts as the contiguous column block ep_rank * E_L .. (row_block_kernel,
        # moe_tkg / moe_block_tkg rank_id): wrong columns for a permuted layer. The layer kernels and the giga kernel
        # select by id (local_ids) and take it.
        assert getattr(self, "expert_perm", None) is None, (
            "forward_decode selects contiguous expert columns: a VLLM_NEURON_BACKEND_QWEN35_EXPERT_PERM_MAP layer needs the "
            "decode layer kernels / giga kernel")
        if self.ep_degree > 1:
            ep_rank = (rank % (self.ep_degree * self.tp_degree)) // self.tp_degree
        else:
            ep_rank = torch.zeros_like(rank)
        rank_id = ep_rank.view(1, 1).to(torch.int32)

        # Dynamic all-expert: is_all_expert_dynamic skips DLoC blocks with no routed
        # tokens. With n_static_blocks=0 every block is dynamic, so local experts a
        # token didn't route to are skipped entirely (big win at low decode batch,
        # where T*top_k/E_total << 1 and most of the 8 local experts are unused).
        # A static first block only helps when routing is dense enough that it's
        # almost always occupied — gate on routing density = T * top_k / E_total.
        # block_size must be passed explicitly (the kernel validates block_size != None
        # for is_all_expert_dynamic; the "fallback to T" is downstream of that check).
        # Sparse routing (T * top_k <= E_total, e.g. batch-1 decode: 10/512) uses the dynamic
        # path; dense routing (e.g. batch 128: 1280/512) keeps the static all-expert kernel,
        # which the batch-128 bring-up validated. num_tokens is a trace-time constant, so each
        # decode bucket compiles exactly one of the two paths.
        num_tokens = hidden_states.numel() // hidden_states.shape[-1]
        routing_density = num_tokens * self.num_experts_per_token / self.total_num_experts
        use_dynamic = envs.VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC and (
            routing_density <= 1 or envs.VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC_DENSE
        )
        dynamic_kwargs = (
            dict(is_all_expert_dynamic=True, block_size=num_tokens, n_static_blocks=0)
            if use_dynamic else {}
        )

        if self.fp8_experts and self._use_fp8_moe_block_tkg(hidden_states):
            # FP8 experts with per-channel scales: nkilib moe_block_tkg in FP8 row quantization (the same fused norm,
            # router and all-expert MoE as the bf16 path, with FP8 weights and their scales).
            routed_output = NF.moe_block_tkg(
                inp=hidden_states.unsqueeze(0),
                gamma=(1.0 + self.post_attention_layernorm.weight).unsqueeze(0).to(torch.float32),
                router_weights=self.router_weight,
                expert_gate_up_weights=self.gate_up_proj_weight.reshape(
                    self.num_local_experts, self.hidden_size, 2, self.intermediate_size_per_rank),
                expert_down_weights=self.down_proj_weight,
                expert_gate_up_weights_scale=self.gate_up_proj_scale.reshape(
                    self.num_local_experts, 2, self.intermediate_size_per_rank),
                expert_down_weights_scale=self.down_proj_scale.reshape(self.num_local_experts, self.hidden_size),
                rank_id=rank_id,
                top_k=self.num_experts_per_token,
                eps=self.rms_norm_eps,
                router_act_fn=RouterActFnType.SOFTMAX,
                router_pre_norm=True,
                norm_topk_prob=self.norm_topk_prob,
                expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                hidden_act_fn=ActFnType.SiLU,
                router_mm_dtype=nl.bfloat16,
                is_all_expert=True,
                skip_router_logits=True,
                **dynamic_kwargs,
            )
        elif self.fp8_experts:
            routed_output = self._routed_decode_fp8(hidden_states, ep_rank)
        elif self._use_bf16_moe_block(hidden_states):
            return self._bf16_moe_block_decode(hidden_states, ep_rank)
        elif get_logical_nc_config() == 1:
            # nkilib moe_block_tkg needs 2 programs for bf16 weights. At LNC-1, run the norm, the
            # router and the all-expert MoE TKG separately, with the same math.
            routed_output = self._routed_decode_lnc1(hidden_states, rank_id)
        else:
            # Routed experts via TKG kernel
            routed_output = NF.moe_block_tkg(
                inp=hidden_states.unsqueeze(0),
                gamma=(1.0 + self.post_attention_layernorm.weight).unsqueeze(0).to(torch.float32),
                router_weights=self.router_weight,
                expert_gate_up_weights=self.gate_up_proj_weight.reshape(
                    self.num_local_experts,
                    self.hidden_size,
                    2,
                    self.intermediate_size_per_rank,
                ),
                expert_down_weights=self.down_proj_weight,
                rank_id=rank_id,
                top_k=self.num_experts_per_token,
                eps=self.rms_norm_eps,
                router_act_fn=RouterActFnType.SOFTMAX,
                router_pre_norm=True,
                norm_topk_prob=self.norm_topk_prob,
                expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                hidden_act_fn=ActFnType.SiLU,
                router_mm_dtype=nl.bfloat16,
                is_all_expert=True,
                skip_router_logits=True,
                **dynamic_kwargs,
            )

        fused_ar = self._use_fused_moe_all_reduce()
        if self.moe_group.world_size > 1 and not fused_ar:
            routed_output = self.moe_group.all_reduce(routed_output)

        # Shared expert
        normed_hidden = self.post_attention_layernorm(
            hidden_states.squeeze(0) if hidden_states.dim() == 3 else hidden_states
        )
        shared_output = self._shared_expert_forward(normed_hidden, reduce=not fused_ar)

        routed_out_squeezed = routed_output.squeeze(0) if routed_output.dim() == 3 else routed_output
        if fused_ar:
            return self.moe_group.all_reduce(routed_out_squeezed.float() + shared_output).to(routed_out_squeezed.dtype)
        return routed_out_squeezed + shared_output

    def _prefill_router(self, normed: torch.Tensor) -> torch.Tensor:
        """Routing affinities [T, E] of the prefill MoE. Under VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_SP, with at
        least ROUTER_SP_MIN_ROWS tokens and T a multiple of the TP size, each TP rank routes its own T/TP rows (every
        rank holds all T rows of normed) and the affinities are all-gathered in rank order. The router is per-row math,
        so these are the affinities of routing all rows on every rank."""
        w = self.tp_group.world_size
        rows = normed
        sp = (bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_SP) and w > 1 and normed.shape[0] >= ROUTER_SP_MIN_ROWS
              and normed.shape[0] % w == 0)
        if sp:
            rows = shard_select(normed, 0, self.tp_group)  # the group's stamped rank tensor: one SPMD graph
        affinities = NF.router(
            hidden_states=rows,
            router_weights=self.router_weight,
            top_k=self.num_experts_per_token,
            activation="softmax",
            computation_dtype=torch.bfloat16,
            router_computation_order=RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER,
        )
        if sp:
            affinities = self.tp_group.all_gather(affinities, dim=0)
        return affinities

    def _prefill_router_local(self, local: torch.Tensor) -> torch.Tensor | None:
        """VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_PRE_AG: _prefill_router's sequence-parallel routing from this rank's
        own normed rows `local` [T / TP, H], before the MoE all-gather. These are the rows that router-SP selects from
        the gathered tensor, so the affinities are the same. Returns None when router-SP does not apply."""
        w = self.tp_group.world_size
        if not (envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_PRE_AG
                and bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_SP)
                and w > 1 and local.shape[0] * w >= ROUTER_SP_MIN_ROWS):
            return None
        affinities = NF.router(
            hidden_states=local,
            router_weights=self.router_weight,
            top_k=self.num_experts_per_token,
            activation="softmax",
            computation_dtype=torch.bfloat16,
            router_computation_order=RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER,
        )
        return self.tp_group.all_gather(affinities, dim=0)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        rank: torch.Tensor,
        num_prefill_seqs: int = 1,
        after_ag: list | None = None,
    ):
        # Pre-MLP RMSNorm (in a sequence-parallel prefill on this rank's T / TP rows, then the normed rows are gathered)
        hidden_states = prefill_rms_norm(self.post_attention_layernorm, hidden_states)
        shared_dp = None
        pre_ag_affinities = None
        if _PREFILL_SP:
            assert self._use_fused_moe_all_reduce(), "sequence-parallel prefill needs the fused MoE all-reduce"
            if self.shared_dp:
                shared_dp = self._shared_expert_dp(hidden_states)  # this rank's T / TP rows, added after the reduce-scatter
            ag_in = hidden_states.reshape(-1, hidden_states.shape[-1])
            if getattr(self, "_router_logits_debug", None) is None:
                pre_ag_affinities = self._prefill_router_local(ag_in)
            if pre_ag_affinities is not None:
                # The collectives run in issue order, and the scheduler issues the MoE all-gather first. Make its input
                # depend on the gathered affinities, so the affinity all-gather goes first and the block mapping can run
                # during the MoE all-gather. x - |nan_to_num(a[0] * 0)| is x bit for bit (also -0, and a NaN or inf a).
                ag_in = ag_in - torch.nan_to_num(pre_ag_affinities.reshape(-1)[:1] * 0).abs().to(ag_in.dtype)
            hidden_states = self.tp_group.all_gather(ag_in, dim=0)
            # PREFILL_ROW_GROUPS_DN_HANDOFF_AFTER_AG: start the layer's DeltaNet state handoff here. Its exchange waits
            # for this all-gather, so it can run during the expert kernel below.
            while after_ag:
                after_ag.pop(0)(hidden_states)

        # Shared expert: this rank's gated partial when the routed and shared all-reduces are fused
        fused_ar = self._use_fused_moe_all_reduce() and bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL)
        shared_output = None if shared_dp is not None else self._shared_expert_forward(hidden_states, reduce=not fused_ar)

        # Routed experts
        _want_router_dbg = getattr(self, "_router_logits_debug", None) is not None
        if _want_router_dbg:
            _router_out = NF.router(
                hidden_states=hidden_states,
                router_weights=self.router_weight,
                top_k=self.num_experts_per_token,
                activation="softmax",
                return_logits=True,
                computation_dtype=torch.bfloat16,
                router_computation_order=RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER,
            )
        else:
            _router_out = pre_ag_affinities if pre_ag_affinities is not None else self._prefill_router(hidden_states)
        if _want_router_dbg:
            expert_affinities, _router_logits = _router_out
            self._router_logits_debug.copy_(_router_logits.to(self._router_logits_debug.dtype))
            if getattr(self, "_router_debug", None) is not None:
                self._router_debug.copy_(expert_affinities.to(self._router_debug.dtype))
        else:
            expert_affinities = _router_out

        # No all_gather needed: all ranks have full T tokens (no SP for DeltaNet)
        block = self._prefill_block_size(hidden_states.shape[0], num_prefill_seqs)  # moe_cte rows per block, this step
        use_eplb = self._prefill_use_eplb(hidden_states.shape[0], num_prefill_seqs)
        num_slots = self.eplb_slots if use_eplb else self.num_local_experts
        if use_eplb:
            # Static EPLB: this rank's slot affinities [T, slots] (its share of each replicated expert's tokens)
            from .eplb_static import local_affinities
            expert_affinities = local_affinities(expert_affinities, self.eplb_onehot, self.eplb_rep_idx, self.eplb_n_rep,
                                                 mine=self.eplb_mine)
        elif self.ep_degree > 1 and getattr(self, "expert_perm", None) is not None:
            local_expert_indices = self.expert_local_ids  # this rank's experts (expert permutation)
            expert_affinities = NF.get_local_expert_affinities(expert_affinities, local_expert_indices)
        elif self.ep_degree > 1:
            ep_rank = (rank % (self.ep_degree * self.tp_degree)) // self.tp_degree
            local_expert_indices = (
                torch.arange(
                    self.num_local_experts, device=hidden_states.device, dtype=torch.int32,
                )
                + ep_rank.to(torch.int32) * self.num_local_experts
            )
            expert_affinities = NF.get_local_expert_affinities(
                expert_affinities, local_expert_indices
            )
            if getattr(self, "_local_expert_indices_debug", None) is not None:
                self._local_expert_indices_debug.copy_(
                    local_expert_indices.to(self._local_expert_indices_debug.dtype))

        # Debug (gated): per-token total affinity actually fed to moe_cte. Sum local affinities
        # then all-reduce across EP ranks => sum over all selected experts, which for renormed
        # top-k weights must equal 1.0 per real token. Confirms whether correct affinities reach
        # the kernel (isolating a kernel-side POST_SCALE bug from an upstream affinity bug).
        # Debug (gated): scale affinities by a known factor before the kernel. Placed BEFORE the
        # aff_sum capture so aff_sum reflects the scale (reads ~0.5*1.0) — confirming the probe
        # actually fired. If routed then stays unchanged, the kernel ignores the affinities.
        if getattr(self, "_aff_probe_scale", None) is not None:
            expert_affinities = expert_affinities * self._aff_probe_scale

        if getattr(self, "_aff_sum_debug", None) is not None:
            _aff_sum = expert_affinities.sum(dim=1)
            if self.moe_group.world_size > 1:
                _aff_sum = self.moe_group.all_reduce(_aff_sum)
            self._aff_sum_debug.copy_(_aff_sum.to(self._aff_sum_debug.dtype))

        # Padding mask (True = real token, False = padding), derived from positions.
        # Prefill positions are [0,1,...,k-1, 0,0,...], so argmax gives the last real index.
        # Without this, the identical padding tokens (all embed(token 0)) route to the same
        # experts, overflow the fixed blockwise capacity, and displace real tokens — corrupting
        # the real-token MoE output. Excluding them matches HF (which gathers only real tokens).
        padding_mask = None
        if positions is not None:
            # PER-ROW padding mask for batched prefill. positions is flat [N=B_seq*T_pad];
            # reshape to [B_seq, T_pad] and take each row's last real index (argmax = FIRST
            # occurrence of the max, i.e. the runner pads with the last real position). A single
            # global argmax would mark only row 0's real tokens and mask ALL other rows as
            # padding -> their tokens get dropped from routing (row-0-only-correct corruption).
            # Reduces to the single-sequence [N] mask when B_seq == 1.
            _pos = positions.reshape(-1)
            _tpad = _pos.shape[0] // num_prefill_seqs
            _last = torch.argmax(_pos.reshape(num_prefill_seqs, _tpad), dim=1)  # [B_seq]
            _tok = torch.arange(_tpad, device=_pos.device)
            padding_mask = (_tok.unsqueeze(0) <= _last.unsqueeze(1)).reshape(-1)  # [N], per-row

        (
            expert_affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=expert_affinities,
            num_local_experts=num_slots,
            num_experts_per_token=self.num_experts_per_token,
            block_size=block,
            moe_group=self.ep_tp_group,
            tp_degree=self.tp_degree,
            padding_mask=padding_mask,
        )

        # Debug (gated): capture the ACTUAL expert_affinities_masked passed to moe_cte, to verify
        # we generate it correctly (shape + values at [token*E_local + local_expert]).
        if getattr(self, "_eam_debug", None) is not None:
            self._eam_debug.copy_(expert_affinities_masked.reshape(-1).to(torch.float32))
            self._eam_shape_debug.copy_(torch.tensor(
                [expert_affinities_masked.shape[0],
                 expert_affinities_masked.shape[1] if expert_affinities_masked.dim() > 1 else 1],
                dtype=self._eam_shape_debug.dtype, device=self._eam_shape_debug.device))

        # Debug (gated): capture the other 3 build_blockwise_mapping outputs.
        if getattr(self, "_block_to_expert_debug", None) is not None:
            _dev = block_to_expert.device
            _maxb = self._block_to_expert_debug.shape[0]
            _bte = block_to_expert.reshape(-1).to(torch.int32)
            _cond = conditions.reshape(-1).to(torch.int32)
            _tpti = token_position_to_id.reshape(-1).to(torch.int32)
            self._bbm_shapes_debug.copy_(torch.tensor(
                [_bte.shape[0], _cond.shape[0], _tpti.shape[0]],
                dtype=self._bbm_shapes_debug.dtype, device=_dev))
            def _fit(x, n):
                if x.shape[0] < n:
                    return torch.cat([x, torch.full((n - x.shape[0],), -99, dtype=torch.int32, device=_dev)])
                return x[:n]
            self._block_to_expert_debug.copy_(_fit(_bte, _maxb))
            self._conditions_debug.copy_(_fit(_cond, _maxb))
            self._token_position_sample_debug.copy_(_fit(_tpti, self._token_position_sample_debug.shape[0]))

        num_tokens = hidden_states.shape[0]
        num_static_block = max(math.ceil(num_tokens * self.num_experts_per_token / self.ep_degree / block), min(  # MOE_STATIC_PER_EXPERT:
            self.num_local_experts, math.ceil(num_tokens * self.num_experts_per_token / block))  # one block per local expert
            if envs.VLLM_NEURON_BACKEND_QWEN35_MOE_STATIC_PER_EXPERT else 0)  # static ~0.12 ms vs loop ~0.17 ms a block (trn2)

        # moe_cte indexes hidden_states via block-aligned token_position_to_id, which can
        # reference positions up to block_size beyond num_tokens for short sequences. Pad
        # hidden_states to a block-aligned length (zero rows are skipped via skip_token) so
        # the kernel's indexing stays in-bounds, then slice the output back to num_tokens.
        # HF's MoE gathers per-expert tokens and needs no padding; this is a Neuron-kernel
        # accommodation that produces HF-equivalent output for the real tokens.
        moe_padded_tokens = num_static_block * block
        moe_hidden = hidden_states
        if num_tokens < moe_padded_tokens:
            pad_rows = moe_padded_tokens - num_tokens
            moe_hidden = torch.cat(
                [hidden_states,
                 torch.zeros(pad_rows, hidden_states.shape[1],
                             dtype=hidden_states.dtype, device=hidden_states.device)],
                dim=0,
            )

        # shard_on_block computes all N worst-case blocks (N = 263 for 8192 tokens), most of
        # them empty. The hybrid kernel computes num_static_block blocks, then loops on device
        # up to sum(conditions); the mapping puts the non-empty blocks first. At LNC-2 it splits I
        # across the 2 programs of a core. At LNC-1 it needs an nkilib that supports 1 shard.
        implementation = (
            MoECTEImplementation.shard_on_i_hybrid
            if envs.VLLM_NEURON_BACKEND_QWEN35_MOE_CTE_HYBRID
            else MoECTEImplementation.shard_on_block
        )
        fp8_kernel = self.fp8_channel and not use_eplb and can_run_kernel(moe_hidden)
        fp8_scales = {}
        if fp8_kernel:
            # nkilib FP8 moe_cte (FP8 weights, per-channel scales): shard_on_i or, at MOE_CTE_HYBRID, shard_on_i_hybrid (the non-empty blocks only). shard_on_block drops the scales.
            # 8192 rows on trn2 LNC 2: 271 worst-case blocks, 24 non-empty; shard_on_i 27.4 ms, hybrid 3.6 ms per layer, same output.
            implementation = MoECTEImplementation.shard_on_i_hybrid if envs.VLLM_NEURON_BACKEND_QWEN35_MOE_CTE_HYBRID else MoECTEImplementation.shard_on_i
            routed_gu, routed_dn = self.gate_up_proj_weight, self.down_proj_weight
            fp8_scales = dict(gate_up_proj_scale=self.gate_up_proj_scale, down_proj_scale=self.down_proj_scale)
        else:  # bf16 weights (FP8 experts without the kernel, e.g. on CPU: dequantized)
            routed_gu, routed_dn = (None, None) if use_eplb else self.routed_expert_weights()
        routed_output = NF.moe_cte(
            implementation=implementation,
            **fp8_scales,
            conditions=conditions,
            hidden_states=moe_hidden,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=(self.eplb_gate_up_weight if use_eplb else routed_gu).reshape(
                num_slots,
                self.hidden_size,
                2,
                self.intermediate_size_per_rank,
            ),
            down_proj_weight=self.eplb_down_weight if use_eplb else routed_dn,
            activation_function=ActFnType.SiLU,
            block_size=block,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
            num_static_block=num_static_block,
        )
        # Slice back to the real token count if we padded for the kernel
        if routed_output.shape[0] > num_tokens:
            routed_output = routed_output[:num_tokens]

        if shared_dp is not None:
            # The reduce-scatter carries the routed partial alone; this rank's shared rows are added after it (HF's
            # routed + shared in bf16)
            summed = prefill_all_reduce(self.moe_group, prefill_ar_input(routed_output))
            return summed.to(hidden_states.dtype) + shared_dp

        if fused_ar:
            # One all-reduce of the routed + gated shared partials (the gate is per token and the same on every rank)
            fused = prefill_ar_input(routed_output.float() + shared_output)
            return prefill_all_reduce(self.moe_group, fused).to(hidden_states.dtype)

        # All-reduce routed output (each rank computed its local experts, sum to get full result)
        if self.moe_group.world_size > 1:
            routed_output = self.moe_group.all_reduce(routed_output)

        # Debug capture (gated; no-op unless the debug buffers were registered by a test):
        # split the MoE output into its routed (bf16 moe_cte) and shared (fp32) components.
        if getattr(self, "_routed_output_debug", None) is not None:
            self._routed_output_debug.copy_(routed_output.to(self._routed_output_debug.dtype))
        if getattr(self, "_shared_output_debug", None) is not None:
            self._shared_output_debug.copy_(shared_output.to(self._shared_output_debug.dtype))

        # Combine routed + shared (shared_output is already in SP layout)
        return routed_output + shared_output


# =============================================================================
# Section 5: MLP Wrapper
# =============================================================================


class Qwen3_5MoeMLP(nn.Module):
    """MLP layer with MoE + shared expert."""

    def __init__(self, config: Qwen3_5MoeConfig, layer_idx: int | None = None):
        super().__init__()
        self.experts = Qwen3_5MoeExperts(config, layer_idx)
        self.dtype = config.torch_dtype

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        is_decode: bool,
        rank: torch.Tensor,
        num_prefill_seqs: int = 1,
        after_ag: list | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(self.dtype)
        return self.experts(
            hidden_states, positions=positions, is_decode=is_decode, rank=rank,
            num_prefill_seqs=num_prefill_seqs, after_ag=after_ag,
        )


# =============================================================================
# Section 6: Decoder Layer
# =============================================================================


class Qwen3_5MoeDecoderLayer(nn.Module):
    """Single transformer decoder layer.

    Architecture: hidden_states -> RMSNorm -> Attention -> residual -> MoE -> residual
    Dispatches between full attention and Gated DeltaNet based on layer_types.
    """

    def __init__(self, config: Qwen3_5MoeConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = Qwen3_5MoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5MoeGatedDeltaNet(config, layer_idx=layer_idx)
            self.self_attn = None
            # VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN (row-group prefill): a second DeltaNet sharded over each
            # prefill row group (the attn_tp_size consecutive ranks of the decode attention row groups), used by large
            # batched prefills (_dn_row_groups). Decode and other prefills keep linear_attn.
            self.linear_attn_rg = None
            tp = get_tp_group()
            G_size = min(tp.world_size, config.num_attention_heads)
            if (envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN and tp.world_size > G_size
                    and get_logical_nc_config() == 1 and config.linear_num_value_heads % G_size == 0):
                self.linear_attn_rg = Qwen3_5MoeGatedDeltaNet(
                    config, layer_idx=layer_idx, tp_group=_get_prefill_row_group(tp, G_size))
        else:
            self.self_attn = Qwen3_5MoeAttention(config, layer_idx=layer_idx)
            self.linear_attn = None
        self.mlp = Qwen3_5MoeMLP(config, layer_idx)
        self.layer_idx = layer_idx

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        is_decode: bool = False,
        attention_mask: torch.Tensor | None = None,
        gk: dict | None = None,
    ) -> torch.Tensor:
        # Self Attention / Linear Attention (all ranks have full T, except in a sequence-parallel prefill: there the
        # residual stream holds this rank's T / TP rows, and the normed rows are gathered for the mixer)
        residual = hidden_states
        hidden_states = prefill_rms_norm(self.input_layernorm, hidden_states)
        rg_dn = self._dn_row_groups(hidden_states, is_decode, attn_metadata, rank)
        if (envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF and not is_decode
                and getattr(self, "linear_attn_rg", None) is not None and attn_metadata is not None):
            _m = attn_metadata.get(f"layers.{self.layer_idx}.linear_attn")
            if _m is not None and "dn_stage_idx" in _m and not rg_dn:
                # the runner stages only row-group steps (dn_row_group_prefill_step): stage rows on another step would
                # hand stale stage rows off to live slots. A row-group step without stage rows (more sequences per group
                # than the stage holds) keeps the in-prefill handoff.
                raise RuntimeError(f"DEFER_HANDOFF: the runner staged a step the model runs without row groups "
                                   f"(layer {self.layer_idx})")
        # PREFILL_ROW_GROUPS_DN_HANDOFF_AFTER_AG: the MoE starts the row-group state handoff after its all-gather
        after_ag = [] if rg_dn and envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_HANDOFF_AFTER_AG else None
        if _PREFILL_SP and not is_decode and not rg_dn:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # Batched-prefill fan-out count (B_seq). Read once from this layer's own metadata so
        # BOTH the attention/DeltaNet and the MoE get it; 1 for decode / single-seq prefill
        # (backward-compatible).
        num_prefill_seqs = 1
        if attn_metadata is not None and not is_decode:
            _mk = f"layers.{self.layer_idx}." + (
                "linear_attn" if self.layer_type == "linear_attention" else "self_attn"
            )
            _meta = attn_metadata.get(_mk)
            if _meta is not None:
                num_prefill_seqs = _meta.get("prefill_num_seqs", 1)

        if self.layer_type == "linear_attention":
            state_slots = has_prior = None
            if attn_metadata is not None:
                la_meta = attn_metadata.get(f"layers.{self.layer_idx}.linear_attn")
                if la_meta is not None:
                    state_slots = la_meta.get("state_slots")
                    has_prior = None if is_decode else la_meta.get("state_has_prior")
            if self._use_dn_layer_kernel(residual, is_decode, state_slots):
                return self._dn_layer_kernel_decode(residual, state_slots, rank, gk)
            if rg_dn:
                hidden_states = self._dn_row_group_prefill(hidden_states, attn_metadata, rank, attention_mask,
                                                           after_ag=after_ag)
            else:
                hidden_states = self.linear_attn(
                    hidden_states, is_decode=is_decode,
                    attention_mask=attention_mask, state_slots=state_slots,
                    num_prefill_seqs=num_prefill_seqs, has_prior=has_prior,
                )
        else:
            if self._use_attn_layer_kernel(residual, attn_metadata):
                return self._attn_layer_kernel_decode(residual, positions, position_embeddings, attn_metadata, rank,
                                                      gk)
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
                rank=rank,
            )
        hidden_states = residual + hidden_states

        # MoE Feed-Forward (all ranks have full T, no SP)
        residual = hidden_states
        hidden_states = self.mlp(
            hidden_states, positions=positions, is_decode=is_decode, rank=rank,
            num_prefill_seqs=num_prefill_seqs, after_ag=after_ag,
        )
        while after_ag:  # the MoE has no all-gather (its handoff site): start the handoff here, still in this layer
            after_ag.pop(0)(None)
        hidden_states = residual + hidden_states

        return hidden_states


    def _num_prefill_seqs(self, attn_metadata) -> int:
        _meta = attn_metadata.get(f"layers.{self.layer_idx}.linear_attn") if attn_metadata is not None else None
        return _meta.get("prefill_num_seqs", 1) if _meta is not None else 1

    def _dn_row_groups(self, normed: torch.Tensor, is_decode: bool, attn_metadata, rank) -> bool:
        """VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN for this DeltaNet layer: a sequence-parallel batched prefill
        whose sequences split evenly over the row groups, of at least VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_MIN_ROWS
        rows. b1 and small prefills keep the TP-world DeltaNet, and so does every prefill under
        VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE (a continued chunk starts from the TP128 decode caches)."""
        if getattr(self, "linear_attn_rg", None) is None or is_decode or not _PREFILL_SP or rank is None:
            return False
        if envs.VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE:
            return False
        G = self.tp_group.world_size // self.linear_attn_rg.world_size
        rows = normed.shape[0] * self.tp_group.world_size
        n = self._num_prefill_seqs(attn_metadata)
        return n % G == 0 and rows >= envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_MIN_ROWS

    def _dn_row_group_prefill(self, normed: torch.Tensor, attn_metadata, rank, attention_mask, after_ag=None):
        """The DeltaNet mixer of a row-group prefill. normed: this rank's T / TP rows (the sequence-parallel layout,
        group-major: they lie in block rank // group of the step). The row group all-gathers its T / G rows (its B / G
        sequences), runs linear_attn_rg over them, and its out_proj partial is reduce-scattered over the group
        (prefill_all_reduce on the group): this rank's T / TP rows of the mixer output, as the TP-world path gives them.
        linear_attn_rg writes no cache; its final states go to linear_attn's TP128 decode caches through
        _dn_row_group_handoff, right here in the layer. With after_ag (a list, PREFILL_ROW_GROUPS_DN_HANDOFF_AFTER_AG), the
        handoff goes into the list instead: the MoE of this layer starts it after its all-gather."""
        rg = self.linear_attn_rg
        G = self.tp_group.world_size // rg.world_size
        x = rg.tp_group.all_gather(normed, dim=0)
        n = self._num_prefill_seqs(attn_metadata) // G
        mask = attention_mask
        if mask is not None and mask.dim() >= 2 and mask.shape[0] == n * G:
            g = rank.reshape(-1)[:1].to(torch.int64) // rg.world_size
            mask = _row_group_rows(mask, g, G)
        out, rec, conv = rg(x, is_decode=False, attention_mask=mask, state_slots=None, num_prefill_seqs=n, return_states=True)
        meta = attn_metadata.get(f"layers.{self.layer_idx}.linear_attn") if attn_metadata is not None else None
        staged = meta is not None and "dn_stage_idx" in meta  # the runner stages only with DEFER_HANDOFF
        if envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF and staged:
            self._dn_row_group_stage(attn_metadata, rec, conv, rank)
        elif after_ag is None:
            self._dn_row_group_handoff(attn_metadata, rec, conv, rank)
        else:
            after_ag.append(lambda dep: self._dn_row_group_handoff(attn_metadata, rec, conv, rank, order_after=dep))
        return out

    def _dn_row_group_stage(self, attn_metadata, final_state: torch.Tensor, conv_state: torch.Tensor,
                            rank: torch.Tensor) -> None:
        """VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF: this layer's row-group final states (on
        linear_attn_rg: HF layout, this rank's v heads, its group's B / G sequences in step order) into the layer's stage
        buffers at their group-local stage indices (dn_stage_idx: [B] in step order, the runner's
        DeferredDNHandoffStage), for the runner's separate handoff graph (Qwen3_5MoeModel.deferred_dn_handoff). In-place
        writes into bound buffers, so they survive the graph boundary (as the state caches)."""
        rg = self.linear_attn_rg
        G = self.tp_group.world_size // rg.world_size
        meta = attn_metadata.get(f"layers.{self.layer_idx}.linear_attn")
        g = rank.reshape(-1)[:1].to(torch.int64) // rg.world_size
        idx = _row_group_rows(meta["dn_stage_idx"].reshape(-1).to(torch.int64), g, G)  # [B / G]
        rg.dn_stage_rec.index_copy_(0, idx, final_state.to(rg.dn_stage_rec.dtype))
        rg.dn_stage_conv.index_copy_(0, idx, conv_state.to(rg.dn_stage_conv.dtype))

    def _dn_row_group_handoff(self, attn_metadata, final_state: torch.Tensor, conv_state: torch.Tensor,
                              rank: torch.Tensor | None = None, order_after: torch.Tensor | None = None) -> None:
        """This layer's row-group final states (on linear_attn_rg: HF layout, this rank's v heads {2j, 2j + 1}, the
        group's B / G sequences in step order) into the TP128 decode caches of linear_attn at the step's state slots,
        through dn_state_handoff (trn3 decode). Once per layer, right after its mixer, as the TP-world prefill writes its
        caches: with one handoff for all 45 layers after the layer loop, trn3 read back non-finite caches in ~20 of the
        45 layers after a 128 x 64 prefill (a different set each run; 2026-10-30), the in-layer writes are clean.
        VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_NO_HANDOFF=1 skips it for prefill-only checks (decode then
        reads stale states). order_after: the exchange starts after this tensor (the MoE's gathered rows, with
        PREFILL_ROW_GROUPS_DN_HANDOFF_AFTER_AG); the caches get the same bytes."""
        if os.environ.get("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_NO_HANDOFF", "0") == "1":
            return
        from .dn_state_handoff import dn_state_handoff

        rg = self.linear_attn_rg
        meta = attn_metadata.get(f"layers.{self.layer_idx}.linear_attn") if attn_metadata is not None else None
        slots = None
        if meta is not None and meta.get("state_slots") is not None:
            # the step's sequences only, as the TP-world prefill writes state_slots[:B] (the tensor covers the persistent
            # batch's requests plus padding to padded_num_reqs)
            slots = meta["state_slots"][:meta.get("prefill_num_seqs", 1)]
        a2a = None
        if envs.VLLM_NEURON_BACKEND_QWEN35_DN_HANDOFF_AG and rank is not None and final_state.shape[0] <= DN_HANDOFF_AG_MAX_BG:
            # trn2: the exchange as all_gathers (the NKI all_to_all misroutes sub-blocks inside the 8 x 2048 prefill graph);
            # only for small steps: the world all_gather holds 128x the send (B_g 2: 37.5 MB per rank, B_g 32: 600 MB), and
            # the b128 x 64 steps (B_g 32) are clean on the NKI path
            from .dn_state_handoff import make_ag_a2a

            a2a = make_ag_a2a(rg.tp_group, self.tp_group, rank)
        dn_state_handoff(
            final_states=final_state.unsqueeze(0),  # [1, B_g, 2, Dk, Dv]
            conv_states=conv_state.unsqueeze(0),  # [1, B_g, conv_rg, KS - 1]
            state_slots=slots,
            targets=[self.linear_attn],
            group_size=rg.world_size,
            a2a=a2a,
            order_after=order_after,
        )

    def _use_dn_layer_kernel(self, hidden_states: torch.Tensor, is_decode: bool, state_slots) -> bool:
        # VLLM_NEURON_BACKEND_QWEN35_DN_LAYER_KERNEL: the whole DeltaNet decode layer as one kernel (dn_layer_kernel.py,
        # step M1 of the decode giga kernel). Needs the v3/v4 DeltaNet kernel shapes with the bound slot caches and the
        # conditions of the MoE block kernel of the checkpoint: MXFP4 W4A4 (trn3) or bf16 (trn2).
        la = self.linear_attn
        ex = self.mlp.experts
        mx = getattr(ex, "quantization", "bf16") == "mxfp4_w4a4"
        if not (layer_kernel_switch(envs.VLLM_NEURON_BACKEND_QWEN35_DN_LAYER_KERNEL, mx) and is_decode
                and la is not None and state_slots is not None and getattr(la, "conv_state_cache", None) is not None):
            return False
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        n = x.shape[0]
        moe_ok = ex._use_mx_moe_block(n) if mx else ex._use_bf16_moe_block(x)
        return (
            get_logical_nc_config() == 1
            and moe_ok
            and la._can_use_nki_deltanet_decode(x, n)
            and n % 4 == 0
            and la.hidden_size % 512 == 0
            and la.tp_group is ex.moe_group
        )

    def _dn_layer_kernel_decode(self, hidden_states: torch.Tensor, state_slots: torch.Tensor,
                                rank: torch.Tensor, gk: dict | None = None) -> torch.Tensor:
        """forward on a decode batch of a DeltaNet layer as qwen35_dn_layer_kernel: input norm, the v4 DeltaNet mixer
        (the slot caches updated in place), the mixer all-reduce, the residual, the MoE block with its all-reduce and
        the residual, with the same math (see dn_layer_kernel.py)."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .dn_layer_kernel import qwen35_dn_layer_kernel, qwen35_dn_layer_kernel_bf16
        from .moe_block_common import NORM_EPS, split_gamma_bf16x3

        la, ex = self.linear_attn, self.mlp.experts
        assert self.input_layernorm.variance_epsilon == ex.rms_norm_eps == NORM_EPS and ex.norm_topk_prob
        # S^T LAYOUT: the layer kernel gathers and scatters recurrent_state_cache in place; state_vk picks the layout
        assert la.conv_state_cache.dtype == torch.bfloat16 and la.recurrent_state_cache.dtype == torch.float32
        shape = hidden_states.shape
        H = shape[-1]
        x = hidden_states.reshape(-1, H).to(torch.bfloat16)
        slots_k, local_ids, tp_mesh, v_mesh = self._dn_step_inputs(x, state_slots, rank)
        if gk is not None:
            # GK stacks: whole [L, ...] tensors and this layer's rows (li among all layers, lt among the DeltaNet ones).
            # The bf16 routed experts stay per-layer (a stack of them would not fit next to the prefill parameters).
            mx = getattr(ex, "quantization", "bf16") == "mxfp4_w4a4"
            experts = (gk["wg"], gk["sg"], gk["wd"], gk["sd"]) if mx else (ex.gate_up_proj_weight, ex.down_proj_weight)
            y, _, _ = wrap_nki(qwen35_dn_layer_kernel if mx else qwen35_dn_layer_kernel_bf16)[1](
                x, gk["in_g3"], gk["dn_w_in"], la.conv_state_cache, la.recurrent_state_cache, slots_k,
                gk["dn_conv_w"], gk["dn_gate_params"], gk["dn_norm_w"], gk["dn_w_out"], gk["post_g3"],
                gk["router_w"], local_ids, *experts, gk["sh_gu"], gk["sh_d"], gk["sh_g"], dv_full=la.head_v_dim_full,
                tp_mesh=tp_mesh, v_mesh=v_mesh, top_k=ex.num_experts_per_token, li=self.layer_idx, lt=self.type_idx,
                ar_bf16=bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16), state_vk=la.state_vk)
            return y.reshape(shape).to(hidden_states.dtype)
        A = -la.A_log.float().exp()
        gate_params = torch.stack([A[0], la.dt_bias.float()[0]]).reshape(1, 2)
        in_g3 = split_gamma_bf16x3(1.0 + self.input_layernorm.weight.float(), check=False)
        post_g3 = split_gamma_bf16x3(1.0 + ex.post_attention_layernorm.weight.float(), check=False)
        dn_args = (x, in_g3, la.w_in, la.conv_state_cache, la.recurrent_state_cache, slots_k, la.conv1d.weight.squeeze(1),
                   gate_params, la.norm.weight.reshape(1, la.head_v_dim), la.w_out, post_g3, ex.router_weight, local_ids)
        shared = (ex.shared_gate_up_proj_weight, ex.shared_down_proj_weight, ex.shared_expert_gate.weight.reshape(H, 1))
        kw = dict(dv_full=la.head_v_dim_full, tp_mesh=tp_mesh, v_mesh=v_mesh, top_k=ex.num_experts_per_token)
        if getattr(ex, "quantization", "bf16") == "mxfp4_w4a4":
            y, _, _ = wrap_nki(qwen35_dn_layer_kernel)[1](
                *dn_args, ex.gate_up_mx_weight, ex.gate_up_mx_scale, ex.down_mx_weight, ex.down_mx_scale, *shared, **kw,
                ar_bf16=bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16), state_vk=la.state_vk)
        else:
            y, _, _ = wrap_nki(qwen35_dn_layer_kernel_bf16)[1](
                *dn_args, ex.gate_up_proj_weight, ex.down_proj_weight, *shared, **kw,
                ar_bf16=bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16), state_vk=la.state_vk)
        return y.reshape(shape).to(hidden_states.dtype)


    def _attn_step_inputs(self, x: torch.Tensor, positions: torch.Tensor, position_embeddings, attn_metadata,
                          rank: torch.Tensor) -> dict:
        """The per-step inputs of the attention layer kernel (the same for every full-attention layer of one KV cache
        group): the rope tables of all rows and of the row group, the group's block table and mask (selected with
        row_block_kernel), the K/V slots [N, 1] int32 (pad rows out of range), the row group, the local expert ids and
        the full mesh."""
        import vllm_neuron.functional as NF
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from libtorch_neuronx_lite.parallel.replica_mesh import resolve_full_mesh

        from .row_block import row_block_kernel

        at = self.self_attn
        meta = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        block_table, block_size = meta["block_table_tensor"], meta["block_size"]
        S_ctx = meta["max_blocks_per_seq"] * block_size
        N = x.shape[0]
        G = at.num_attn_row_groups
        R = N // G
        g_i32 = at._row_group(rank).to(torch.int32).reshape(1, 1)

        def group_rows(t):  # rows [g R, (g + 1) R) of t, one hardware-DGE DMA at a register offset
            rest = t.shape[1:]
            return wrap_nki(row_block_kernel)[1](t.reshape(G, R, -1), g_i32).reshape(R, *rest)

        cos, sin = position_embeddings
        cos_hf, sin_hf = cos.reshape(N, -1).to(at.dtype), sin.reshape(N, -1).to(at.dtype)
        cos_k, sin_k = decode_rope_tables(group_rows(cos_hf), group_rows(sin_hf), R, 1, at.dtype)
        pos_g = group_rows(positions.reshape(N, 1)).reshape(1, R)
        mask = NF.gen_attention_decode_mask(pos_ids=pos_g.to(torch.float32), bs=R, q_head=1, s_active=1,
                                            s_prior=S_ctx, start_pos=None, block_len=block_size)
        n_rows = at.k_cache.shape[0] * at.k_cache.shape[-2]
        slots = meta["slot_mapping"][:N].to(torch.long)
        if envs.VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV:
            slots = at._group_local_slots(slots, rank, -1)  # the kernel skips the other groups' rows (out of range)
        slots_k = torch.where(slots >= 0, slots, torch.full_like(slots, n_rows)).to(torch.int32).reshape(N, 1)
        tp_mesh = tuple(tuple(c) for c in resolve_full_mesh(at.tp_group))
        out = dict(cos_hf=cos_hf, sin_hf=sin_hf, cos_k=cos_k, sin_k=sin_k, bt_g=group_rows(block_table), mask=mask,
                   kv_slots=slots_k, g=g_i32, local_ids=self._local_expert_ids(rank, x.device), tp_mesh=tp_mesh)
        K = at.num_kv_replicas
        if (bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_ATTN_KVDP) and S_ctx >= KVDP_MIN_CTX and K > 1 and R % K == 0
                and len(tp_mesh) == 1 and at.num_attention_heads_per_rank == 1
                and at.num_key_value_heads_per_rank == 1):
            # KV data parallelism (attn_mixer_rows kvdp): rank r holds q head r % attn_tp_size and kv head
            # (r % attn_tp_size) // K, so the K ranks sharing a kv head in a row group are consecutive. Rank r runs
            # the attention of rows kr * R / K .. of its group (kr = r % K) with their K q heads.
            B_a = R // K
            kr = rank.reshape(-1)[:1].to(torch.int64) % K
            sub_i32 = (at._row_group(rank) * K + kr).to(torch.int32).reshape(1, 1)

            def kvdp_rows(t):  # rows [(g K + kr) B_a, ...) of t
                rest = t.shape[1:]
                return wrap_nki(row_block_kernel)[1](t.reshape(G * K, B_a, -1), sub_i32).reshape(B_a, *rest)

            pos_kv = kvdp_rows(positions.reshape(N, 1)).reshape(1, B_a)
            out.update(
                kvdp_rank=kr.to(torch.uint32).reshape(1), bt_kv=kvdp_rows(block_table),
                mask_kv=NF.gen_attention_decode_mask(pos_ids=pos_kv.to(torch.float32), bs=B_a, q_head=K, s_active=1,
                                                     s_prior=S_ctx, start_pos=None, block_len=block_size),
                kv_mesh=tuple(tp_mesh[0][i:i + K] for i in range(0, len(tp_mesh[0]), K)))
        elif at.kvdp_local_kv:
            raise ValueError(f"KVDP-local KV needs the KVDP decode attention (ATTN_KVDP, S_ctx {S_ctx} >= "
                             f"{KVDP_MIN_CTX}, rows {R} % K {K} == 0, one mesh)")
        return out

    def _local_expert_ids(self, rank: torch.Tensor, device) -> torch.Tensor:
        """[1, E_L] fp32: this rank's expert ids in this layer (a tensor: all ranks share one graph; the expert permutation's
        are a per-rank parameter)."""
        ex = self.mlp.experts
        E = ex.num_local_experts
        if getattr(ex, "expert_perm", None) is not None:
            return ex.expert_local_ids.to(torch.float32).reshape(1, E)
        ep_rank = (rank % (ex.ep_degree * ex.tp_degree)) // ex.tp_degree
        return (torch.arange(E, device=device, dtype=torch.int32) + ep_rank.to(torch.int32) * E).to(
            torch.float32).reshape(1, E)

    def _dn_step_inputs(self, x: torch.Tensor, state_slots: torch.Tensor, rank: torch.Tensor):
        """The per-step inputs of the DeltaNet layer kernel (the same for every DeltaNet layer): the state slots [N, 1]
        int32 (pad rows out of range), the local expert ids, and the full meshes (every rank lowers the same graph)."""
        from libtorch_neuronx_lite.parallel.replica_mesh import resolve_full_mesh

        la = self.linear_attn
        N = x.shape[0]
        slots = state_slots[:N].to(torch.long)
        n_slots = la.conv_state_cache.shape[0]
        slots_k = torch.where(slots >= 0, slots, torch.full_like(slots, n_slots)).to(torch.int32).reshape(N, 1)
        tp_mesh = tuple(tuple(c) for c in resolve_full_mesh(la.tp_group))
        v_mesh = tuple(tuple(c) for c in resolve_full_mesh(la.v_split_group)) if la.num_v_splits > 1 else None
        return slots_k, self._local_expert_ids(rank, x.device), tp_mesh, v_mesh

    def _use_attn_layer_kernel(self, hidden_states: torch.Tensor, attn_metadata) -> bool:
        # VLLM_NEURON_BACKEND_QWEN35_ATTN_LAYER_KERNEL: the whole full-attention decode layer as one kernel
        # (attn_layer_kernel.py, step M2 of the decode giga kernel). Needs a decode step with the attention row groups
        # (one q head and one kv head per rank, one token per row) and the conditions of the MoE block kernel of the
        # checkpoint: MXFP4 W4A4 (trn3) or bf16 (trn2).
        at = self.self_attn
        ex = self.mlp.experts
        mx = getattr(ex, "quantization", "bf16") == "mxfp4_w4a4"
        if not (layer_kernel_switch(envs.VLLM_NEURON_BACKEND_QWEN35_ATTN_LAYER_KERNEL, mx) and at is not None
                and attn_metadata is not None):
            return False
        meta = attn_metadata.get(f"layers.{self.layer_idx}.self_attn")
        if meta is None or meta["max_query_len"] > meta["decode_token_threshold"]:
            return False
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        n = x.shape[0]
        G = at.num_attn_row_groups
        moe_ok = ex._use_mx_moe_block(n) if mx else ex._use_bf16_moe_block(x)
        return (
            get_logical_nc_config() == 1
            and moe_ok
            and G > 1
            and n == meta["block_table_tensor"].shape[0]
            and n % G == 0
            # At one row per row group (decode bucket 4 at G = 4) the kernel's row-group transpose fails neuronx-cc ISA
            # validation (is_valid_s3d3_mm, attn_layer_kernel._rows_transposed; trn2 and trn3): take the per-op path.
            and n // G >= 2
            and n % 4 == 0
            and at.num_attention_heads_per_rank == 1
            and at.num_key_value_heads_per_rank == 1
            and at.attn_group is at.tp_group
            and at.tp_group is ex.moe_group
            and can_run_kernel(x)
        )

    def _attn_layer_kernel_decode(self, hidden_states: torch.Tensor, positions: torch.Tensor, position_embeddings,
                                  attn_metadata, rank: torch.Tensor, gk: dict | None = None) -> torch.Tensor:
        """forward on a decode batch of a full-attention layer as qwen35_attn_layer_kernel: input norm, the row-group
        attention (Qwen3_5MoeAttention.forward_decode's math; the K/V of all rows written to the caches in-kernel), the
        mixer all-reduce, the residual, the MoE block with its all-reduce and the residual (see attn_layer_kernel.py).
        The group's control rows (rope tables, block table, mask) are selected with row_block_kernel
        (_attn_step_inputs)."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .attn_layer_kernel import qwen35_attn_layer_kernel, qwen35_attn_layer_kernel_bf16
        from .moe_block_common import NORM_EPS, split_gamma_bf16x3

        at, ex = self.self_attn, self.mlp.experts
        assert self.input_layernorm.variance_epsilon == ex.rms_norm_eps == NORM_EPS and ex.norm_topk_prob
        shape = hidden_states.shape
        H = shape[-1]
        x = hidden_states.reshape(-1, H).to(torch.bfloat16)
        D = at.head_dim
        st = self._attn_step_inputs(x, positions, position_embeddings, attn_metadata, rank)
        cos_hf, sin_hf, cos_k, sin_k, bt_g, mask = (
            st[k] for k in ("cos_hf", "sin_hf", "cos_k", "sin_k", "bt_g", "mask"))
        slots_k, g_i32, local_ids, tp_mesh = st["kv_slots"], st["g"], st["local_ids"], st["tp_mesh"]
        # The cache tensors themselves (not a squeezed view): the kernel updates them in place and returns them, and
        # a view would make the graph copy each whole cache back after every call (60L TPOT 32 -> 65 ms).
        k_cache, v_cache = at.k_cache, at.v_cache
        if gk is not None:
            # GK stacks: whole [L, ...] tensors and this layer's rows (li among all layers, lt among the attention ones).
            # The bf16 routed experts stay per-layer (a stack of them would not fit next to the prefill parameters).
            mx = getattr(ex, "quantization", "bf16") == "mxfp4_w4a4"
            experts = (gk["wg"], gk["sg"], gk["wd"], gk["sd"]) if mx else (ex.gate_up_proj_weight, ex.down_proj_weight)
            y, _, _ = wrap_nki(qwen35_attn_layer_kernel if mx else qwen35_attn_layer_kernel_bf16)[1](
                x, gk["in_g3"], gk["at_qkv"], gk["at_gate"], gk["at_o"], gk["at_qn1"], gk["at_kn1"], gk["at_kn"],
                cos_hf, sin_hf, cos_k, sin_k, bt_g, mask, k_cache, v_cache, slots_k, g_i32, gk["post_g3"],
                gk["router_w"], local_ids, *experts, gk["sh_gu"], gk["sh_d"], gk["sh_g"], tp_mesh=tp_mesh,
                softmax_scale=at.scaling, top_k=ex.num_experts_per_token, li=self.layer_idx, lt=self.type_idx,
                ar_bf16=bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16))
            return y.reshape(shape).to(hidden_states.dtype)
        qn1 = (1.0 + at.q_layernorm.weight).view(D, 1)
        kn1 = (1.0 + at.k_layernorm.weight).view(D, 1)
        in_g3 = split_gamma_bf16x3(1.0 + self.input_layernorm.weight.float(), check=False)
        post_g3 = split_gamma_bf16x3(1.0 + ex.post_attention_layernorm.weight.float(), check=False)
        attn_args = (x, in_g3, at.qkv_weight, at.gate_weight, at.o_proj_weight, qn1, kn1,
                     at.k_layernorm.weight.reshape(1, D), cos_hf, sin_hf, cos_k, sin_k, bt_g, mask, k_cache, v_cache,
                     slots_k, g_i32, post_g3, ex.router_weight, local_ids)
        shared = (ex.shared_gate_up_proj_weight, ex.shared_down_proj_weight, ex.shared_expert_gate.weight.reshape(H, 1))
        kw = dict(tp_mesh=tp_mesh, softmax_scale=at.scaling, top_k=ex.num_experts_per_token)
        if getattr(ex, "quantization", "bf16") == "mxfp4_w4a4":
            y, _, _ = wrap_nki(qwen35_attn_layer_kernel)[1](
                *attn_args, ex.gate_up_mx_weight, ex.gate_up_mx_scale, ex.down_mx_weight, ex.down_mx_scale, *shared,
                **kw, ar_bf16=bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16))
        else:
            y, _, _ = wrap_nki(qwen35_attn_layer_kernel_bf16)[1](
                *attn_args, ex.gate_up_proj_weight, ex.down_proj_weight, *shared, **kw,
                ar_bf16=bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16))
        return y.reshape(shape).to(hidden_states.dtype)


# =============================================================================
# Section 7: Model Backbone
# =============================================================================


class Qwen3_5MoeModel(nn.Module):
    """Qwen3.5 MoE transformer backbone with SP."""

    def __init__(self, config: Qwen3_5MoeConfig):
        super().__init__()
        self.config = config
        # The checkpoint of this model, before the layers are built (bf16_switch reads it in their __init__ too)
        global _BF16_CHECKPOINT
        _BF16_CHECKPOINT = getattr(getattr(config, "neuron_config", None), "quantization", None) != "mxfp4_w4a4"
        # Resolved here, outside any compiled graph: the probe reads the installed nkilib source and logs, which Dynamo
        # can't trace (the giga kernel's decode step reads this attribute).
        self.router_after_mix = gk_router_after_mix()

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        self.layers = nn.ModuleList(
            [
                Qwen3_5MoeDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.norm = Qwen3_5MoeRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.norm.out_fp32 = bool(envs.VLLM_NEURON_BACKEND_QWEN35_LM_HEAD_FP32)
        self.rotary_emb = Qwen3_5MoeRotaryEmbedding(config)
        # Index of each layer among the layers of its type (the row of the per-type GK stacks)
        counts = {}
        for layer in self.layers:
            layer.type_idx = counts.get(layer.layer_type, 0)
            counts[layer.layer_type] = layer.type_idx + 1
        # The decode giga kernel for this layer pattern, built here (exec) and not in the traced forward
        self._gk_kernel = None
        if bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_GK):
            from .qwen35_gk import make_qwen35_decode_gk

            self._gk_kernel = make_qwen35_decode_gk(
                tuple("dn" if layer.layer_type == "linear_attention" else "attn" for layer in self.layers),
                bf16=getattr(self.layers[0].mlp.experts, "quantization", "bf16") != "mxfp4_w4a4")

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader_with_padding(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                pad_dim=1,
                padded_size=config.hidden_size,
                unpadded_size=config.hidden_size,
            ),
        )
        set_weight_loader(
            self.norm.weight, last_dim_padding_weight_loader(config.hidden_size)
        )

    def _gk_decode(self, hidden_states: torch.Tensor, positions: torch.Tensor, position_embeddings, attn_metadata,
                   rank: torch.Tensor, gk: dict) -> torch.Tensor | None:
        """VLLM_NEURON_BACKEND_QWEN35_GK: all decoder layers of a decode step as one kernel (qwen35_gk.py), with the
        same math as the per-layer layer kernels. Needs every layer to take its layer kernel (and one state-slot
        tensor and one KV cache group for all layers); returns None otherwise and the per-layer path runs."""
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .qwen35_gk import AT_KEYS, DN_KEYS, KVDP_KEYS, STEP_KEYS, gk_all_keys

        if self._gk_kernel is None:
            return None
        types, dn, at = [], [], []
        dn_slots = at_meta = None
        for layer in self.layers:
            if layer.layer_type == "linear_attention":
                meta = attn_metadata.get(f"layers.{layer.layer_idx}.linear_attn")
                slots = meta.get("state_slots") if meta is not None else None
                if not layer._use_dn_layer_kernel(hidden_states, True, slots):
                    return None
                if dn_slots is None:
                    dn_slots = slots
                elif slots is not dn_slots:
                    return None
                types.append("dn")
                dn.append(layer)
            else:
                if not layer._use_attn_layer_kernel(hidden_states, attn_metadata):
                    return None
                meta = attn_metadata[f"layers.{layer.layer_idx}.self_attn"]
                if at_meta is None:
                    at_meta = meta
                elif any(meta[k] is not at_meta[k] for k in ("block_table_tensor", "slot_mapping")):
                    return None
                types.append("attn")
                at.append(layer)
        shape = hidden_states.shape
        H = shape[-1]
        x = hidden_states.reshape(-1, H).to(torch.bfloat16)
        ex = self.layers[0].mlp.experts
        bf16 = getattr(ex, "quantization", "bf16") != "mxfp4_w4a4"
        step = {}
        kw = dict(top_k=ex.num_experts_per_token, ar_bf16=bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16))
        if dn:
            slots_k, local_ids, tp_mesh, v_mesh = dn[0]._dn_step_inputs(x, dn_slots, rank)
            step.update(dn_slots=slots_k, local_ids=local_ids)
            kw.update(dv_full=dn[0].linear_attn.head_v_dim_full, tp_mesh=tp_mesh, v_mesh=v_mesh)
            if dn[0].linear_attn.state_vk:  # S^T LAYOUT (VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK): the GK's caches
                kw.update(state_vk=True)
        if at:
            st = at[0]._attn_step_inputs(x, positions, position_embeddings, attn_metadata, rank)
            step.update({k: st[k] for k in STEP_KEYS if k in st})
            kw.update(tp_mesh=st["tp_mesh"], softmax_scale=at[0].self_attn.scaling)
            if "kv_mesh" in st:  # VLLM_NEURON_BACKEND_QWEN35_ATTN_KVDP
                kw.update(kv_mesh=st["kv_mesh"], **{k: st[k] for k in KVDP_KEYS})
        dummy = torch.zeros(1, 1, dtype=torch.int32, device=x.device)
        step = {k: step.get(k, dummy) for k in STEP_KEYS}
        if any(getattr(layer.mlp.experts, "expert_perm", None) is not None for layer in self.layers):
            # expert permutation: one [1, E_L] row of local expert ids per layer, in layer order (the giga kernel reads
            # layer li's at li * E_L); without it all layers share the contiguous ids
            step["local_ids"] = torch.cat([layer._local_expert_ids(rank, x.device) for layer in self.layers], dim=1)
        mesh = kw["tp_mesh"]
        if bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_GK_SP) and len(mesh) == 1 and x.shape[0] == len(mesh[0]) \
                and mesh[0] == tuple(range(len(mesh[0]))):
            # sequence-parallel residual: this rank's row is its position in the TP group (= rank here)
            kw.update(sp=True, sp_row=rank.reshape(-1)[:1].to(torch.int32).reshape(1, 1))
            if bf16 and self.router_after_mix:  # the router weight after the mixer partial (sequence-parallel path)
                kw.update(router_after_mix=True)
        caches = {}
        for i, layer in enumerate(dn):
            caches[f"conv_{i}"] = layer.linear_attn.conv_state_cache
            caches[f"rec_{i}"] = layer.linear_attn.recurrent_state_cache
        for j, layer in enumerate(at):  # the bound 4-D cache tensors, not views (see _attn_layer_kernel_decode)
            caches[f"k_{j}"] = layer.self_attn.k_cache
            caches[f"v_{j}"] = layer.self_attn.v_cache
        experts = {}
        if bf16:  # the bf16 routed experts are not stacked: each layer's own parameters
            for li, layer in enumerate(self.layers):
                experts[f"wgu_{li}"] = layer.mlp.experts.gate_up_proj_weight
                experts[f"wd_{li}"] = layer.mlp.experts.down_proj_weight
        wkeys = gk_all_keys(bf16) + (DN_KEYS if dn else ()) + (AT_KEYS if at else ())
        out = wrap_nki(self._gk_kernel)[1](x, **{k: gk[k] for k in wkeys}, **step, **caches, **experts, **kw)
        return out[0].reshape(shape).to(hidden_states.dtype)

    def gk_decode_inputs(self) -> dict:
        """The decode layer kernels' weights from the [L, ...] GK stacks (buffers gk_<key>, loaded by
        Qwen3_5MoeForCausalLM._load_gk_stacks), with the per-layer derived tensors computed once per step for all
        layers: the bf16x3 RMSNorm scales, the DeltaNet gate parameters, 1 + the QK norm weights. Each layer kernel
        takes a whole stack and its layer's row, so the decode graph has one input per stack, not per layer."""
        from .moe_block_common import split_gamma_bf16x3_rows

        g = {k[3:]: v for k, v in self.named_buffers(recurse=False) if k.startswith("gk_")}
        gp = torch.stack([-g["dn_A_log"].float().exp()[:, 0], g["dn_dt_bias"].float()[:, 0]], dim=-1)
        mx = dict(wg=g["moe_gu_w"], sg=g["moe_gu_s"], wd=g["moe_d_w"], sd=g["moe_d_s"]) if "moe_gu_w" in g else {}
        return dict(
            **mx,  # MXFP4 routed experts only: the bf16 ones stay per-layer (Qwen3_5MoeForCausalLM.gk_stack_keys)
            in_g3=split_gamma_bf16x3_rows(1.0 + g["in_norm"].float()),
            post_g3=split_gamma_bf16x3_rows(1.0 + g["moe_post_norm"].float()),
            router_w=g["moe_router"],
            sh_gu=g["moe_sh_gu"], sh_d=g["moe_sh_d"], sh_g=g["moe_sh_g"].reshape(g["moe_sh_g"].shape[0], -1, 1),
            dn_w_in=g["dn_w_in"], dn_w_out=g["dn_w_out"], dn_conv_w=g["dn_conv_w"].squeeze(2),
            dn_gate_params=gp.reshape(gp.shape[0], 1, 2),
            dn_norm_w=g["dn_norm_w"].reshape(g["dn_norm_w"].shape[0], 1, -1),
            at_qkv=g["at_qkv"], at_gate=g["at_gate"], at_o=g["at_o"],
            at_qn1=(1.0 + g["at_qn"]).unsqueeze(-1), at_kn1=(1.0 + g["at_kn"]).unsqueeze(-1),
            at_kn=g["at_kn"].unsqueeze(1),
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rotary_position_ids: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_block_ids: torch.Tensor | None = None,
        encoder_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """rotary_position_ids: the runner's M-RoPE positions [3, T] (None: text positions on all three axes).
        encoder_*: the on-device encoder cache inputs of a multimodal prefill step (merge_multimodal_embeddings)."""
        first_layer_name = next(iter(attn_metadata))
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name]["decode_token_threshold"]
        is_prefill = max_query_len > decode_token_threshold

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=False, rank=rank
        )

        # Multimodal prefill: put the vision embeddings from the encoder cache into the image token rows. Every rank
        # holds all T rows here (scatter_tokens=False), so the merge uses SP rank 0 (no coordinate shift). The NKI
        # merge writes a new output tensor; it does not write in place into the embedding output.
        if (is_prefill and encoder_embedding_buffer is not None and encoder_block_ids is not None
                and encoder_positions is not None):
            from vllm_neuron.functional.merge_multimodal_embeddings import merge_multimodal_embeddings
            hidden_states, _ = merge_multimodal_embeddings(
                hidden_states, encoder_embedding_buffer, encoder_block_ids, encoder_positions,
                # The NKI merge takes the rank as a [1] tensor (its local offset is a 1-D DMA source).
                rank=torch.zeros_like(rank).reshape(-1)[:1] if isinstance(rank, torch.Tensor) else 0,
            )

        position_embeddings = self.rotary_emb(
            positions if rotary_position_ids is None else rotary_position_ids,
            device=hidden_states.device, dtype=hidden_states.dtype,
        )

        # Derive the DeltaNet padding mask from positions (prefill only), INSIDE the graph so
        # it is not a new model input (warmup and real inference share the input signature).
        # Prefill positions are [0,1,...,k-1, 0,0,...]; index 0 is the only real token with
        # position 0. Real = (positions > 0) OR (index == 0). We build the index-0 marker with
        # F.pad(ones(1)) instead of `arange == 0` — the latter lowers to an iota/identity
        # pattern that trips neuronx-cc ("Unexpected identity matrix type").
        delta_mask = attention_mask
        if is_prefill and delta_mask is None:
            _pos_flat = positions.reshape(-1)
            _T = _pos_flat.shape[0]
            # Batched prefill packs B_seq right-padded sequences into the flat token dim
            # (N = B_seq * T_pad). Build a PER-ROW padding mask: reshape to [B_seq, T_pad]
            # and find each row's last real index. The runner pads `positions` with the LAST
            # REAL position (not 0), e.g. [0,1,...,k-1, k-1,k-1,...], so `(positions>0)` can't
            # distinguish padding from real position k-1. Use argmax (per row) to find the
            # last real index — argmax returns the FIRST occurrence of the max, exactly index
            # k-1 — then mask everything after it. Reduces to the single-sequence [1, T] mask
            # when B_seq == 1. This matches the MoE padding_mask derivation. (arange compare,
            # not `arange == 0`, to avoid the neuronx-cc "Unexpected identity matrix type"
            # iota lowering.)
            _bseq = attn_metadata[first_layer_name].get("prefill_num_seqs", 1)
            _t_pad = _T // _bseq
            _pos_rows = _pos_flat.reshape(_bseq, _t_pad)
            _last_real_idx = torch.argmax(_pos_rows, dim=1)  # [B_seq]
            _token_indices = torch.arange(_t_pad, device=_pos_flat.device)
            delta_mask = (
                _token_indices.unsqueeze(0) <= _last_real_idx.unsqueeze(1)
            ).to(torch.float32)  # [B_seq, T_pad]

        gk = self.gk_decode_inputs() if not is_prefill and getattr(self, "gk_stacks_loaded", False) else None
        if gk is not None and bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_GK):
            y = self._gk_decode(hidden_states, positions, position_embeddings, attn_metadata, rank, gk)
            if y is not None:
                return self.norm(y)
        global _PREFILL_SP
        tp = self.layers[0].tp_group
        sp = is_prefill and prefill_sp_rows(hidden_states, tp.world_size)
        if sp:
            # Sequence-parallel prefill: this rank's T / TP rows of the residual stream between the layers; each
            # mixer / MoE all-reduce becomes a reduce-scatter, and the normed rows are all-gathered for the next op.
            shape = hidden_states.shape
            hidden_states = shard_select(hidden_states.reshape(-1, shape[-1]), 0, tp)
        _PREFILL_SP = sp
        try:
            for decoder_layer in self.layers:
                hidden_states = decoder_layer(
                    hidden_states,
                    positions=positions,
                    position_embeddings=position_embeddings,
                    attn_metadata=attn_metadata,
                    rank=rank,
                    is_decode=not is_prefill,
                    attention_mask=delta_mask,
                    gk=gk,
                )
        finally:
            _PREFILL_SP = False
        if sp:
            hidden_states = tp.all_gather(hidden_states, dim=0).reshape(shape)

        hidden_states = self.norm(hidden_states)

        # No all_gather needed: all ranks already have full T tokens
        return hidden_states

    def deferred_dn_handoff(self, slots: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
        """VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF: the handoff of every staged row-group prefill
        state (the layers' dn_stage_rec / dn_stage_conv rows 0..S-1, written by _dn_row_group_stage) into the TP128 decode
        caches: dn_state_handoff over consecutive DeltaNet layers, in PREFILL_ROW_GROUPS_DN_DEFER_CHUNKS exchanges (default
        one per layer). The same pack / exchange / unpack as the in-prefill handoff, so the caches get the same bytes. Its
        own small graph, run by the runner before the first step that reads the caches. slots [G * S] int32: group g's
        staged sequences' state slots at [g S, (g + 1) S) in stage order, the runner's scratch slot for unused rows.
        Returns a [1] tensor (the graph's output; the work is the cache writes)."""
        from .dn_state_handoff import dn_state_handoff, make_ag_a2a

        dn = [layer for layer in self.layers if getattr(layer, "linear_attn_rg", None) is not None]
        rg = dn[0].linear_attn_rg
        S = rg.dn_stage_rec.shape[0] - 1  # the last row is scratch
        a2a = None
        if envs.VLLM_NEURON_BACKEND_QWEN35_DN_HANDOFF_AG and S <= DN_HANDOFF_AG_MAX_BG:
            a2a = make_ag_a2a(rg.tp_group, dn[0].tp_group, rank)
        # One exchange per layer by default (the in-prefill handoff's shape): the graph's live set stays one layer's
        # buffers. All 45 layers in one exchange held ~600 MB of intermediates at 60L b128S (stage stack + packed send +
        # received) and its NEFF failed to load on trn2 (a second 512 MB shared-scratchpad page: Allocation Failure).
        n = len(dn)
        k = envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_CHUNKS
        k = n if k <= 0 else min(k, n)
        for c in range(k):
            chunk = dn[c * n // k:(c + 1) * n // k]
            if len(chunk) == 1:
                st = chunk[0].linear_attn_rg
                rec, conv = st.dn_stage_rec[:S].unsqueeze(0), st.dn_stage_conv[:S].unsqueeze(0)
            else:
                rec = torch.stack([layer.linear_attn_rg.dn_stage_rec[:S] for layer in chunk])
                conv = torch.stack([layer.linear_attn_rg.dn_stage_conv[:S] for layer in chunk])
            dn_state_handoff(final_states=rec, conv_states=conv, state_slots=slots,
                             targets=[layer.linear_attn for layer in chunk], group_size=rg.world_size, a2a=a2a)
        return slots.reshape(-1)[:1]


# =============================================================================
# Section 8: Language Model Head
# =============================================================================


def _dump_mrope(out_dir: str, input_tokens: list, mm_features: list, positions: torch.Tensor, delta: int) -> None:
    """VLLM_NEURON_BACKEND_QWEN35_MROPE_DUMP_DIR: one JSON file per prompt with the token ids, the image grids and the
    M-RoPE positions [3, T] the runner uses."""
    import json
    import uuid

    grids = [f.data["image_grid_thw"].data.tolist() for f in mm_features if f.modality == "image"]
    video_grids = [f.data["video_grid_thw"].data.tolist() for f in mm_features if f.modality == "video"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"mrope_{uuid.uuid4().hex}.json"), "w") as f:
        json.dump({"input_ids": list(input_tokens), "image_grid_thw": grids, "video_grid_thw": video_grids,
                   "positions": positions.tolist(), "delta": int(delta)}, f)


class Qwen3_5MoeForCausalLM(nn.Module, SupportsMRoPE):
    """Qwen3.5 MoE model with language modeling head (text-only)."""

    # The forward consumes the runner's in-graph async reorder arguments (see the reorder block in forward), so a
    # change of batch composition (a request that stops) keeps async scheduling. __init__ turns the opt-in off
    # unless VLLM_NEURON_BACKEND_QWEN35_ASYNC_REORDER=1.
    supports_async_reorder = True

    def __init__(self, config: Qwen3_5MoeConfig):
        super().__init__()
        if not envs.VLLM_NEURON_BACKEND_QWEN35_ASYNC_REORDER:
            self.supports_async_reorder = False
        self.config = config
        self.model = Qwen3_5MoeModel(config)

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        from vllm.config import get_current_vllm_config

        # an fp8 KV cache refuses dynamic K / V scales (check_fp8_kv_scale)
        self._calculate_kv_scales = bool(getattr(get_current_vllm_config().cache_config, "calculate_kv_scales", False))

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        debug_logits_enabled = (
            config.neuron_config is not None
            and config.neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

        set_weight_loader(
            self.lm_head.weight,
            sharding_weight_loader_with_padding(
                shard_dim=0,
                shard_size=config.vocab_size // self.world_size,
                num_shards=self.world_size,
                pad_dim=1,
                padded_size=config.hidden_size,
                unpadded_size=config.hidden_size,
            ),
        )

    def lm_head_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """The LM head logits of the sampled rows. VLLM_NEURON_BACKEND_QWEN35_LM_HEAD_FP32 (default on): this rank's
        vocab shard in fp32 (fp32 rows x the bf16 weight cast to fp32), so the greedy argmax does not see the 0.125
        step of bf16 logits. The sampler reads sharded logits (on-device sampling), so no gather is needed. Else the
        bf16 ColumnParallelLinear."""
        lm = self.lm_head
        if (envs.VLLM_NEURON_BACKEND_QWEN35_LM_HEAD_FP32 and self.on_device_sampling_config is not None
                and lm.weight_layout == "out_in" and lm.bias is None):
            return hidden.to(torch.float32) @ lm.weight.to(torch.float32).t()
        return lm(hidden.to(self.config.torch_dtype))

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list,
    ) -> tuple[torch.Tensor, int]:
        """Compute 3D M-RoPE positions for the given prompt.

        Delegates to the shared qwen3_vl mrope utility which handles both
        text-only (T=H=W=sequential) and multimodal (spatial grid) cases.
        """
        from vllm_neuron.model.qwen3_vl.utils.mrope import compute_mrope_positions

        # Build a lightweight config namespace with the fields compute_mrope_positions needs
        class _MRoPEConfig:
            video_token_id = self.config.video_token_id
            vision_start_token_id = self.config.vision_start_token_id
            vision_end_token_id = self.config.vision_end_token_id
            class vision_config:
                spatial_merge_size = self.config.spatial_merge_size

        positions, delta = compute_mrope_positions(input_tokens, mm_features, _MRoPEConfig)
        if envs.VLLM_NEURON_BACKEND_QWEN35_MROPE_DUMP_DIR:
            _dump_mrope(envs.VLLM_NEURON_BACKEND_QWEN35_MROPE_DUMP_DIR, input_tokens, mm_features, positions, delta)
        return positions, delta

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        positions = positions.to(torch.int32)

        first_layer_name = next(iter(attn_metadata))
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name]["decode_token_threshold"]
        is_prefill = max_query_len > decode_token_threshold

        # Assemble the decode input_ids on the device.
        #
        # The runner gives the device future of the previous step, plus a permutation and a
        # mask that it builds on the host from the request ids. A request that continues takes
        # the reordered future. A new request, a resumed request, a row that still prefills,
        # and a padded slot take the host input_ids. The host therefore does not read the
        # sampled tokens of the previous step back.
        #
        # The arguments are absent on a step that does not use the reorder, and this block is
        # then a no-op. Remove all three arguments in every case, so a later consumer of
        # ``**kwargs`` never sees a partial set.
        #
        # Keep this block identical in every model that declares supports_async_reorder.
        # test_async_reorder.py compares them and fails on a divergence.
        async_reorder_perm = kwargs.pop("async_reorder_perm", None)
        async_reorder_future = kwargs.pop("async_reorder_future", None)
        async_reorder_mask = kwargs.pop("async_reorder_mask", None)
        if async_reorder_perm is not None:
            input_ids = torch.where(
                async_reorder_mask,
                input_ids,
                torch.index_select(async_reorder_future, 0, async_reorder_perm),
            )

        # Row-group pinning (VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV): the runner's compact decode inputs in pinned
        # decode-row order (to_decode_rows); the LM head and the sampler read the rows back in the compact order
        # (sampling_positions = inv). Absent: a no-op.
        decode_row_perm = kwargs.pop("decode_row_perm", None)
        decode_row_inv = kwargs.pop("decode_row_inv", None)
        if decode_row_perm is not None:
            assert not is_prefill and spec_decode_metadata is None, "decode rows: plain decode steps only"
            input_ids, positions, attn_metadata = to_decode_rows(decode_row_perm, input_ids, positions, attn_metadata)
            sampling_positions = decode_row_inv.to(sampling_positions.dtype)  # compact row i <- decode row inv[i]

        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt Length ({T}) must be > world_size ({self.world_size}) for SP."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank,
            attention_mask=kwargs.get("attention_mask"),
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head_logits(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        gathered_logits = None
        if self._gather_logits:
            if self.tp_group is not None:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            rejection_sampled_tokens = rejection_sampler(
                spec_decode_metadata, sampled_tokens
            )
            return rejection_sampled_tokens

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        return cls(config)

    def get_kv_spec(self):
        layers = []
        for i, layer in enumerate(self.model.layers):
            if layer.self_attn is None:
                continue
            layer_name = f"layers.{i}.self_attn"
            layers.append(
                LayerSpec(
                    name=layer_name,
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def get_deltanet_state_spec(self):
        """State-cache spec for the Gated DeltaNet (linear-attention) layers.

        These layers carry a recurrent state + causal-conv window state that must persist
        across the prefill and decode graphs. Returned separately from get_kv_spec (which
        covers only softmax-attention K/V blocks) so the runner can allocate a MambaSpec-style
        state cache for them.
        """
        layers = []
        for i, layer in enumerate(self.model.layers):
            if getattr(layer, "linear_attn", None) is None:
                continue
            la = layer.linear_attn
            layers.append(
                DeltaNetStateLayerSpec(
                    name=f"layers.{i}.linear_attn",
                    conv_dim=la.conv_dim_per_rank,
                    conv_state_len=la.conv_kernel_size - 1,
                    num_v_heads=la.num_v_heads_per_rank,
                    head_k_dim=la.head_k_dim,
                    head_v_dim=la.head_v_dim,
                    dtype=self.config.torch_dtype,
                    state_vk=la.state_vk,
                )
            )
        return DeltaNetStateSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for i, layer in enumerate(self.model.layers):
            if layer.self_attn is None:
                continue
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise Exception(f"KV cache for layer {layer_name} not initialized")
            k_cache, v_cache = kv_caches[layer_name][0], kv_caches[layer_name][1]
            if k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                # fp8 KV: plain [nb, kv_heads, blk, d] e4m3fn caches; the packed fp8 layout is not supported at d 256
                if k_cache.dtype != torch.float8_e4m3fn or k_cache.dim() != 4:
                    raise ValueError(
                        f"Qwen3.5 fp8 KV cache needs float8_e4m3fn in the plain 4-D layout, got {k_cache.dtype} with "
                        f"shape {tuple(k_cache.shape)}. Use --kv-cache-dtype fp8 (e4m3) without the packed fp8 layout."
                    )
                if not getattr(self, "_fp8_kv_scale_checked", False):
                    check_fp8_kv_scale(getattr(self, "_checkpoint_path", None),
                                       getattr(self, "_calculate_kv_scales", False))
                    self._fp8_kv_scale_checked = True
            layer.self_attn.k_cache = k_cache
            layer.self_attn.v_cache = v_cache

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        tp_rank = self.tp_group.rank_in_group
        tp_size = self.world_size
        self._checkpoint_path = checkpoint_path  # bind_kv_cache checks its KV scales for an fp8 cache

        mappings = dict()

        for layer_id in range(len(self.model.layers)):
            layer_prefix = f"model.layers.{layer_id}"
            ckpt_prefix = f"model.language_model.layers.{layer_id}"
            layer_type = self.config.layer_types[layer_id]

            mappings[f"{layer_prefix}.input_layernorm.weight"] = (
                f"{ckpt_prefix}.input_layernorm.weight"
            )

            if layer_type == "linear_attention":
                # DeltaNet layer weights
                for name, keys in Qwen3_5MoeGatedDeltaNet.CHECKPOINT_KEYS.items():
                    mappings[f"{layer_prefix}.linear_attn.{name}"] = [f"{ckpt_prefix}.linear_attn.{k}" for k in keys]
                if getattr(self.model.layers[layer_id], "linear_attn_rg", None) is not None:
                    # the row-group DeltaNet: the same checkpoint tensors, sharded over its row group
                    for name, keys in Qwen3_5MoeGatedDeltaNet.CHECKPOINT_KEYS.items():
                        mappings[f"{layer_prefix}.linear_attn_rg.{name}"] = [
                            f"{ckpt_prefix}.linear_attn.{k}" for k in keys]
                    for name in ("conv1d.weight", "dt_bias", "A_log", "norm.weight"):
                        mappings[f"{layer_prefix}.linear_attn_rg.{name}"] = f"{ckpt_prefix}.linear_attn.{name}"
                mappings[f"{layer_prefix}.linear_attn.conv1d.weight"] = (
                    f"{ckpt_prefix}.linear_attn.conv1d.weight"
                )
                mappings[f"{layer_prefix}.linear_attn.dt_bias"] = (
                    f"{ckpt_prefix}.linear_attn.dt_bias"
                )
                mappings[f"{layer_prefix}.linear_attn.A_log"] = (
                    f"{ckpt_prefix}.linear_attn.A_log"
                )
                mappings[f"{layer_prefix}.linear_attn.norm.weight"] = (
                    f"{ckpt_prefix}.linear_attn.norm.weight"
                )
            else:
                # Full attention layer weights
                attn_tp_size = min(tp_size, self.config.num_attention_heads)
                is_attn_replica = tp_rank >= attn_tp_size
                # With decode row groups the replicas load the real weights (their loaders take
                # rank % attn_tp_size).
                row_groups = self.model.layers[layer_id].self_attn.num_attn_row_groups
                if not is_attn_replica or row_groups > 1:
                    for name in ("qkv_weight", "gate_weight"):  # both split from the fused q/k/v
                        mappings[f"{layer_prefix}.self_attn.{name}"] = [
                            f"{ckpt_prefix}.self_attn.q_proj.weight",
                            f"{ckpt_prefix}.self_attn.k_proj.weight",
                            f"{ckpt_prefix}.self_attn.v_proj.weight",
                        ]
                    mappings[f"{layer_prefix}.self_attn.o_proj_weight"] = (
                        f"{ckpt_prefix}.self_attn.o_proj.weight"
                    )
                    mappings[f"{layer_prefix}.self_attn.q_layernorm.weight"] = (
                        f"{ckpt_prefix}.self_attn.q_norm.weight"
                    )
                    mappings[f"{layer_prefix}.self_attn.k_layernorm.weight"] = (
                        f"{ckpt_prefix}.self_attn.k_norm.weight"
                    )
                else:
                    # Replica ranks: zero out attention weights to avoid NaN from uninitialized memory
                    layer_obj = self.model.layers[layer_id]
                    with torch.no_grad():
                        layer_obj.self_attn.qkv_weight.zero_()
                        layer_obj.self_attn.gate_weight.zero_()
                        layer_obj.self_attn.o_proj_weight.zero_()
                        layer_obj.self_attn.q_layernorm.weight.zero_()
                        layer_obj.self_attn.k_layernorm.weight.zero_()

            # MoE weight mappings
            mappings[f"{layer_prefix}.mlp.experts.post_attention_layernorm.weight"] = (
                f"{ckpt_prefix}.post_attention_layernorm.weight"
            )
            mappings[f"{layer_prefix}.mlp.experts.router_weight"] = (
                f"{ckpt_prefix}.mlp.gate.weight"
            )

            # Routed expert weights (checkpoint stores as fused tensors). Static EPLB layers load the [slots, ...] tensors
            # instead (bind_eplb_views makes the [num_local_experts, ...] parameters views of their first slots).
            eplb = bool(getattr(self.model.layers[layer_id].mlp.experts, "eplb_slots", 0))
            gate_up, down = ("eplb_gate_up_weight", "eplb_down_weight") if eplb else ("gate_up_proj_weight", "down_proj_weight")
            mappings[f"{layer_prefix}.mlp.experts.{gate_up}"] = f"{ckpt_prefix}.mlp.experts.gate_up_proj"
            mappings[f"{layer_prefix}.mlp.experts.{down}"] = f"{ckpt_prefix}.mlp.experts.down_proj"
            if self.model.layers[layer_id].mlp.experts.fp8_experts:
                mappings[f"{layer_prefix}.mlp.experts.gate_up_proj_scale"] = f"{ckpt_prefix}.mlp.experts.gate_up_proj_scale_inv"
                mappings[f"{layer_prefix}.mlp.experts.down_proj_scale"] = f"{ckpt_prefix}.mlp.experts.down_proj_scale_inv"
            if eplb:
                for name in ("eplb_onehot", "eplb_rep_idx", "eplb_n_rep", "eplb_mine"):  # tables: any key as the source
                    mappings[f"{layer_prefix}.mlp.experts.{name}"] = f"{ckpt_prefix}.mlp.gate.weight"
            if getattr(self.model.layers[layer_id].mlp.experts, "expert_perm", None) is not None:  # the ids: any key
                mappings[f"{layer_prefix}.mlp.experts.expert_local_ids"] = f"{ckpt_prefix}.mlp.gate.weight"

            # Shared expert weights
            mappings[f"{layer_prefix}.mlp.experts.shared_gate_up_proj_weight"] = [
                f"{ckpt_prefix}.mlp.shared_expert.gate_proj.weight",
                f"{ckpt_prefix}.mlp.shared_expert.up_proj.weight",
            ]
            mappings[f"{layer_prefix}.mlp.experts.shared_down_proj_weight"] = [
                f"{ckpt_prefix}.mlp.shared_expert.down_proj.weight",
            ]
            if getattr(self.model.layers[layer_id].mlp.experts, "shared_dp", False):
                mappings[f"{layer_prefix}.mlp.experts.shared_gate_up_full_weight"] = [
                    f"{ckpt_prefix}.mlp.shared_expert.gate_proj.weight",
                    f"{ckpt_prefix}.mlp.shared_expert.up_proj.weight",
                ]
                mappings[f"{layer_prefix}.mlp.experts.shared_down_full_weight"] = [
                    f"{ckpt_prefix}.mlp.shared_expert.down_proj.weight",
                ]
            mappings[f"{layer_prefix}.mlp.experts.shared_expert_gate.weight"] = (
                f"{ckpt_prefix}.mlp.shared_expert_gate.weight"
            )

        # Embedding and final norm
        # Embedding and final norm
        mappings["model.embed_tokens.weight"] = "model.language_model.embed_tokens.weight"
        mappings["model.norm.weight"] = "model.language_model.norm.weight"
        mappings["lm_head.weight"] = "lm_head.weight"

        # GK stacks: each [L, ...] stack is a temporary parameter with a stacking loader (load_sharded_pipelined loads
        # named parameters only), republished as a buffer after the load (as the GPT-OSS giga kernel does)
        gk_specs = self._gk_stack_specs(mappings) if self._use_gk_stacks() else []
        for attr, keys, loader, shape, dtype in gk_specs:
            param = nn.Parameter(torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False)
            set_weight_loader(param, loader)
            setattr(self.model, attr, param)
            mappings[f"model.{attr}"] = keys

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        import time as _time
        import torch.distributed as dist

        # Load in 4 batches of 16 to avoid OOM
        # Use TCPStore wait (no hidden timeout) instead of monitored_barrier
        num_batches = 4
        batch_size = (tp_size + num_batches - 1) // num_batches
        my_batch = tp_rank // batch_size
        store = dist.distributed_c10d._get_default_store()
        _t_total = _time.perf_counter()

        for batch in range(num_batches):
            if batch == my_batch:
                logger.info("TP%d: [batch %d/%d] Starting load_sharded_pipelined (%d mappings)",
                            tp_rank, batch + 1, num_batches, len(mappings))
                _t0 = _time.perf_counter()
                rank_sharded_checkpoint = checkpoint.load_sharded_pipelined(
                    tp_rank, tp_size, self, mappings, device,
                    page_cache_world_size=batch_size,
                    strict=False,
                ).state_dict
                logger.info("TP%d: [batch %d/%d] load_sharded_pipelined done in %.1fs, state_dict keys=%d",
                            tp_rank, batch + 1, num_batches, _time.perf_counter() - _t0,
                            len(rank_sharded_checkpoint))

                _t1 = _time.perf_counter()
                self.load_state_dict(rank_sharded_checkpoint, strict=False, assign=True)
                for layer in self.model.layers:  # static EPLB: decode's expert parameters become views of the slots
                    layer.mlp.experts.bind_eplb_views()
                _t2 = _time.perf_counter()
                logger.info("TP%d: [batch %d/%d] load_state_dict done in %.1fs",
                            tp_rank, batch + 1, num_batches, _t2 - _t1)

                # Zero out unloaded attention params on replica ranks
                attn_tp_size = min(tp_size, self.config.num_attention_heads)
                if tp_rank >= attn_tp_size:
                    for layer in self.model.layers:
                        if layer.self_attn is not None:
                            for name, p in list(layer.self_attn.named_parameters()):
                                if p.device.type == 'meta':
                                    # Split dotted name for nested modules
                                    parts = name.split('.')
                                    mod = layer.self_attn
                                    for part in parts[:-1]:
                                        mod = getattr(mod, part)
                                    setattr(mod, parts[-1], torch.nn.Parameter(
                                        torch.zeros(p.shape, dtype=p.dtype, device='cpu'),
                                        requires_grad=False,
                                    ))

                # The multimodal subclass loads the vision tower (visual.*) after this load and checks it there.
                missing = [n for n in unloaded_parameters(self) if not n.startswith("visual.")]
                if missing:
                    raise RuntimeError(f"TP{tp_rank}: {len(missing)} parameters were not loaded from {checkpoint_path} "
                                       f"(still on the meta device), e.g. {missing[:8]}")
                del rank_sharded_checkpoint
            else:
                logger.info("TP%d: [batch %d/%d] Waiting (my_batch=%d)",
                            tp_rank, batch + 1, num_batches, my_batch + 1)
            # Store-based barrier with explicit long timeout
            import datetime
            _wait_timeout = datetime.timedelta(hours=2)
            store.set(f"load_b{batch}_r{tp_rank}", "1")
            if tp_rank == 0:
                for r in range(tp_size):
                    store.wait([f"load_b{batch}_r{r}"], _wait_timeout)
                store.set(f"load_b{batch}_done", "1")
                logger.info("TP0: [batch %d/%d] All ranks done, elapsed %.1fs",
                            batch + 1, num_batches, _time.perf_counter() - _t_total)
            else:
                store.wait([f"load_b{batch}_done"], _wait_timeout)

        logger.info("TP%d: All batches complete, total weight loading %.1fs",
                    tp_rank, _time.perf_counter() - _t_total)
        for attr, *_ in gk_specs:
            loaded = getattr(self.model, attr).detach()
            delattr(self.model, attr)
            self.model.register_buffer(attr, loaded, persistent=False)
        self.model.gk_stacks_loaded = bool(gk_specs)
        if gk_specs and bf16_switch(envs.VLLM_NEURON_BACKEND_QWEN35_LAYER_PARAMS_SHARE_GK_STACKS):
            self.share_layer_params_with_gk_stacks()
        if envs.VLLM_NEURON_BACKEND_QWEN35_LOG_PARAM_BYTES and tp_rank in (0, tp_size // 2):
            for line in param_bytes_report(self):
                logger.info("TP%d param bytes: %s", tp_rank, line)

    # Decode giga-kernel stacks (step D): key -> (layer type, or None for every layer; parameter path in the layer[;
    # stack dtype, default the parameter's]). The decode layer kernels read stacks[i]; the per-layer parameters stay for
    # prefill. dn_w_out is held in bf16: the fp32 parameter holds the bf16 checkpoint values (lossless), and the DeltaNet
    # kernels then run the out_proj as a bf16 matmul (same sums).
    GK_STACKS = {
        "in_norm": (None, "input_layernorm.weight"),
        "moe_post_norm": (None, "mlp.experts.post_attention_layernorm.weight"),
        "moe_router": (None, "mlp.experts.router_weight"),
        "moe_gu_w": (None, "mlp.experts.gate_up_mx_weight"),
        "moe_gu_s": (None, "mlp.experts.gate_up_mx_scale"),
        "moe_d_w": (None, "mlp.experts.down_mx_weight"),
        "moe_d_s": (None, "mlp.experts.down_mx_scale"),
        "moe_sh_gu": (None, "mlp.experts.shared_gate_up_proj_weight"),
        "moe_sh_d": (None, "mlp.experts.shared_down_proj_weight"),
        "moe_sh_g": (None, "mlp.experts.shared_expert_gate.weight"),
        "dn_w_in": ("linear_attention", "linear_attn.w_in"),
        "dn_w_out": ("linear_attention", "linear_attn.w_out", torch.bfloat16),
        "dn_conv_w": ("linear_attention", "linear_attn.conv1d.weight"),
        "dn_A_log": ("linear_attention", "linear_attn.A_log"),
        "dn_dt_bias": ("linear_attention", "linear_attn.dt_bias"),
        "dn_norm_w": ("linear_attention", "linear_attn.norm.weight"),
        "at_qkv": ("full_attention", "self_attn.qkv_weight"),
        "at_gate": ("full_attention", "self_attn.gate_weight"),
        "at_o": ("full_attention", "self_attn.o_proj_weight"),
        "at_qn": ("full_attention", "self_attn.q_layernorm.weight"),
        "at_kn": ("full_attention", "self_attn.k_layernorm.weight"),
    }

    def share_layer_params_with_gk_stacks(self) -> int:
        """VLLM_NEURON_BACKEND_QWEN35_LAYER_PARAMS_SHARE_GK_STACKS (unset: on for the bf16 checkpoint): the per-layer
        parameters that prefill reads become views of the decode GK stacks (layer i = stack[i], the same storage) and
        the per-layer copies are freed, for every loaded stack (gk_stack_keys(); on the bf16 checkpoint the non-expert
        weights: norms, router, shared expert, DeltaNet and attention projections). A stack is loaded by its parameter's
        own weight loader on the same checkpoint slices, so the values do not change. A stack held in another dtype or
        shape than its parameter (dn_w_out: a bf16 stack of the fp32 parameter) stays a copy. Returns the bytes freed
        per rank."""
        freed, kept = 0, []
        for key in self.gk_stack_keys():
            stack = getattr(self.model, f"gk_{key}", None)
            if stack is None:
                continue
            ltype, path, *_ = self.GK_STACKS[key]
            idx = [i for i, layer in enumerate(self.model.layers) if ltype is None or layer.layer_type == ltype]
            assert stack.shape[0] == len(idx), f"GK stack {key}: {stack.shape[0]} layers, expected {len(idx)}"
            mod_path, name = path.rsplit(".", 1)
            mods = [self.model.layers[i].get_submodule(mod_path) for i in idx]
            olds = [getattr(mod, name) for mod in mods]
            if any(old.shape != stack.shape[1:] or old.dtype != stack.dtype for old in olds):
                kept.append(key)
                continue
            for j, (mod, old) in enumerate(zip(mods, olds)):
                view = stack[j]
                if old.data_ptr() != view.data_ptr():
                    freed += old.numel() * old.element_size()
                setattr(mod, name, nn.Parameter(view, requires_grad=False))
        logger.info("LAYER_PARAMS_SHARE_GK_STACKS: per-layer parameters are views of the GK stacks (%.3f GiB per rank "
                    "freed; kept as copies: %s)", freed / 2 ** 30, ", ".join(kept) or "none")
        return freed

    def _use_gk_stacks(self) -> bool:
        # VLLM_NEURON_BACKEND_QWEN35_GK_STACKS: load the GK stacks and feed the decode layer kernels from them. Needs
        # LNC-1 (where the layer kernels run) and both layer kernels on (layer_kernel_switch: by default on for bf16
        # and off for MXFP4 W4A4, as this switch is).
        mx = self._gk_mxfp4()
        return (
            get_logical_nc_config() == 1
            and layer_kernel_switch(envs.VLLM_NEURON_BACKEND_QWEN35_GK_STACKS, mx)
            and layer_kernel_switch(envs.VLLM_NEURON_BACKEND_QWEN35_DN_LAYER_KERNEL, mx)
            and layer_kernel_switch(envs.VLLM_NEURON_BACKEND_QWEN35_ATTN_LAYER_KERNEL, mx)
        )

    def _gk_mxfp4(self) -> bool:
        return getattr(self.model.layers[0].mlp.experts, "quantization", "bf16") == "mxfp4_w4a4"

    def gk_stack_keys(self) -> list:
        """The GK_STACKS keys of this checkpoint. The bf16 routed experts (96 MiB per layer and rank at EP128) are not
        stacked: a stack next to the per-layer parameters that prefill reads would not fit in HBM at LNC-1. The decode
        layer kernels take them per layer."""
        if self._gk_mxfp4():
            return list(self.GK_STACKS)
        return [k for k in self.GK_STACKS if not k.startswith(("moe_gu_", "moe_d_"))]

    def _gk_stack_specs(self, mappings: dict) -> list:
        """(attr, checkpoint keys of all the layers, stacking loader, [L, ...] shape, dtype) for each GK stack. A stack's
        loader runs the per-layer parameter's own weight loader (the same shard rules on every layer) on each layer's
        checkpoint slices and stacks the results, so the stack holds exactly the per-layer parameters."""
        from vllm_neuron.utils.weight_loader import get_weight_loader

        layers = self.model.layers
        specs = []
        for key in self.gk_stack_keys():
            ltype, path, *stack_dtype = self.GK_STACKS[key]
            idx = [i for i, layer in enumerate(layers) if ltype is None or layer.layer_type == ltype]
            per_layer = [mappings[f"model.layers.{i}.{path}"] for i in idx]
            per_layer = [k if isinstance(k, list) else [k] for k in per_layer]
            nkeys = len(per_layer[0])
            assert all(len(k) == nkeys for k in per_layer), f"GK stack {key}: per-layer checkpoint key counts differ"
            param0 = layers[idx[0]].get_parameter(path)
            loader = get_weight_loader(param0)

            dtype = stack_dtype[0] if stack_dtype else param0.dtype

            def transform(slices, rank, loader=loader, nkeys=nkeys, n=len(idx), dtype=dtype):
                assert len(slices) == nkeys * n, (len(slices), nkeys, n)
                return torch.stack([loader.load(slices[j * nkeys:(j + 1) * nkeys], rank).to(dtype)
                                    for j in range(n)])

            specs.append((f"gk_{key}", [k for keys in per_layer for k in keys],
                          SafetensorsWeightLoader(transform=transform), (len(idx), *param0.shape), dtype))
        return specs


def param_bytes_report(model: nn.Module, top: int = 40) -> list[str]:
    """VLLM_NEURON_BACKEND_QWEN35_LOG_PARAM_BYTES: this rank's parameter and buffer bytes by name with the layer index
    folded (model.layers.*.mlp...), each storage counted once (views such as bind_eplb_views' share their base), largest
    first: the HBM accounting of the weights (the runtime's 'model weights' line counts views twice)."""
    import collections
    import re

    seen, groups, total = set(), collections.Counter(), 0
    tensors = list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
    for name, t in tensors:
        if t.device.type == "meta":
            continue
        try:
            st = t.untyped_storage()
            key, n = (st.data_ptr(), st.nbytes()), st.nbytes()
        except (RuntimeError, NotImplementedError):  # no storage on this device: count the tensor
            key, n = ("t", id(t)), t.numel() * t.element_size()
        if key in seen:
            continue
        seen.add(key)
        groups[re.sub(r"\.\d+\.", ".*.", name)] += n
        total += n
    out = [f"total {total / 2**30:.3f} GiB in {len(seen)} storages"]
    out += [f"{n / 2**20:9.1f} MiB  {g}" for g, n in groups.most_common(top)]
    return out


# =============================================================================
# Section 9: Multimodal Model (Vision + Text)
# =============================================================================


class Qwen3_5MoeForConditionalGeneration(Qwen3_5MoeForCausalLM, SupportsEncoderWarmup):
    """Qwen3.5 MoE multimodal model: the Qwen3-VL vision tower (no deepstack) + the Qwen3.5 MoE text decoder.

    The vision path is the Qwen3-VL on-device encoder cache path. embed_multimodal runs the vision tower, and the
    tower writes the merged embeddings into the runner's encoder cache. The prefill graph then merges the cache rows
    into the image token rows (Qwen3_5MoeModel.forward). The M-RoPE positions come from the runner as
    rotary_position_ids [3, T] in prefill and in decode."""

    # Shared with Qwen3-VL: these read self.config.vision_config, self.visual and self._vision_pack_buffers.
    def embed_multimodal(self, pixel_values=None, image_grid_thw=None, encoder_cache=None, mm_hashes=None, **kwargs):
        """Qwen3VLGenerationMixin.embed_multimodal (the vision tower writes the encoder cache). With
        VLLM_NEURON_BACKEND_QWEN35_VISION_DUMP_DIR, TP rank 0 also writes each image's cache rows to a file."""
        out = Qwen3VLGenerationMixin.embed_multimodal(self, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                                                      encoder_cache=encoder_cache, mm_hashes=mm_hashes, **kwargs)
        dump_dir = envs.VLLM_NEURON_BACKEND_QWEN35_VISION_DUMP_DIR
        grid_thw = image_grid_thw if image_grid_thw is not None else kwargs.get("video_grid_thw")
        if dump_dir and grid_thw is not None and self.tp_group.rank_in_group == 0:
            os.makedirs(dump_dir, exist_ok=True)
            kind = "image" if image_grid_thw is not None else "video"
            for h, g in zip(mm_hashes, grid_thw.tolist()):
                torch.save({"grid_thw": g, "modality": kind, "embeds": encoder_cache.get(h).cpu()},
                           os.path.join(dump_dir, f"vision_{kind}_{g[0]}x{g[1]}x{g[2]}_{h[:12]}.pt"))
        return out
    build_encoder_synthetic_inputs = Qwen3VLGenerationMixin.build_encoder_synthetic_inputs
    _scoped_compiler_args = Qwen3VLGenerationMixin._scoped_compiler_args

    def __init__(self, config: Qwen3_5MoeConfig, vision_config):
        super().__init__(config)
        self.vision_config = vision_config
        config.vision_config = vision_config  # the shared Qwen3-VL vision helpers read config.vision_config
        # VLLM_NEURON_BACKEND_QWEN35_VISION_FP32 (default on): an fp32 tower (the bf16 weights are cast after the load).
        self.vision_dtype = torch.float32 if envs.VLLM_NEURON_BACKEND_QWEN35_VISION_FP32 else torch.bfloat16
        self.visual = Qwen3VLVisionModel(vision_config, dtype=self.vision_dtype, hf_numerics=True)
        self.vision_pos_weight_dtype = self.vision_dtype  # read by the shared Qwen3-VL vision input builders
        # Reused CPU pack buffers of the shared Qwen3-VL input builder, one set for each attention block size.
        self._vision_pack_buffers = _vision_pack_buffers(vision_config.neuron_config)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        rotary_position_ids: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_block_ids: torch.Tensor | None = None,
        encoder_positions: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        positions = positions.to(torch.int32)

        first_layer_name = next(iter(attn_metadata))
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name]["decode_token_threshold"]
        is_prefill = max_query_len > decode_token_threshold

        # Assemble the decode input_ids on the device.
        #
        # The runner gives the device future of the previous step, plus a permutation and a
        # mask that it builds on the host from the request ids. A request that continues takes
        # the reordered future. A new request, a resumed request, a row that still prefills,
        # and a padded slot take the host input_ids. The host therefore does not read the
        # sampled tokens of the previous step back.
        #
        # The arguments are absent on a step that does not use the reorder, and this block is
        # then a no-op. Remove all three arguments in every case, so a later consumer of
        # ``**kwargs`` never sees a partial set.
        #
        # Keep this block identical in every model that declares supports_async_reorder.
        # test_async_reorder.py compares them and fails on a divergence.
        async_reorder_perm = kwargs.pop("async_reorder_perm", None)
        async_reorder_future = kwargs.pop("async_reorder_future", None)
        async_reorder_mask = kwargs.pop("async_reorder_mask", None)
        if async_reorder_perm is not None:
            input_ids = torch.where(
                async_reorder_mask,
                input_ids,
                torch.index_select(async_reorder_future, 0, async_reorder_perm),
            )

        # Row-group pinning (VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV): the runner's compact decode inputs in pinned
        # decode-row order (to_decode_rows); the LM head and the sampler read the rows back in the compact order
        # (sampling_positions = inv). Absent: a no-op. The M-RoPE positions take the same row order.
        decode_row_perm = kwargs.pop("decode_row_perm", None)
        decode_row_inv = kwargs.pop("decode_row_inv", None)
        if decode_row_perm is not None:
            assert not is_prefill and spec_decode_metadata is None, "decode rows: plain decode steps only"
            input_ids, positions, attn_metadata = to_decode_rows(decode_row_perm, input_ids, positions, attn_metadata)
            if rotary_position_ids is not None:
                rotary_position_ids = torch.index_select(rotary_position_ids, 1, decode_row_perm)
            sampling_positions = decode_row_inv.to(sampling_positions.dtype)  # compact row i <- decode row inv[i]

        T = input_ids.shape[0]
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt Length ({T}) must be > world_size ({self.world_size}) for SP."
            )

        hidden_states = self.model(
            input_ids, positions, attn_metadata=attn_metadata, rank=rank,
            rotary_position_ids=rotary_position_ids,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_block_ids=encoder_block_ids,
            encoder_positions=encoder_positions,
        )

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        logits = self.lm_head_logits(hidden_states_for_logits)

        if self.on_device_sampling_config is None:
            return logits

        sampled_tokens = self.sampler(
            logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
        )

        gathered_logits = None
        if self._gather_logits:
            gathered_logits = self.tp_group.all_gather(logits, dim=1)

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler
            return rejection_sampler(spec_decode_metadata, sampled_tokens)

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ):
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        from vllm_neuron.model.qwen3_vl.config import Qwen3VLVisionConfig
        hf_vision = getattr(hf_config, "vision_config", None)
        if hf_vision is None and hasattr(hf_config, "text_config"):
            hf_vision = hf_config.vision_config
        vision_config = Qwen3VLVisionConfig.from_hf_config(hf_vision, encoder_neuron_config)
        return cls(config, vision_config=vision_config)

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        super().load_weights(checkpoint_path, device, cache_dir)
        # Load vision encoder weights
        self.visual.load_weights(checkpoint_path, device="cpu", cpu_mode=True)
        if self.vision_dtype != torch.bfloat16:
            self.visual.to(self.vision_dtype)  # load_state_dict(assign=True) keeps the checkpoint's bf16
        missing = unloaded_parameters(self.visual)
        if missing:
            raise RuntimeError(f"{len(missing)} vision parameters were not loaded from {checkpoint_path}, "
                               f"e.g. {missing[:8]}. Check the vision checkpoint keys (model.visual.*).")

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the vision tower compiled and called by the shared encoder warmup."""
        return self.visual
