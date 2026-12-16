# SPDX-License-Identifier: Apache-2.0
"""FP8 all-gather of the prefill MoE input (scene 1, W8A8 routed experts, sequence-parallel prefill).

The routed-expert kernel quantizes every gathered row to FP8 per token anyway (FP8 dynamic activations). This module
quantizes the rank's own T / TP rows before the MoE all-gather instead, so the all-gather moves FP8 rows (half the
bytes of bf16) plus one fp32 scale per row, and the kernel skips its per-block amax and row scaling
(nkilib patch tools/patch_preq.py: gate_up_hidden_scale on moe_cte / the shard_on_I hybrid kernel).

  moe_ag_fp8(group, x)        -> (q [T, H] float8_e4m3fn, s [T, 1] fp32): q * s ~= x, |q| <= 240
  moe_cte_preq(scale, **kw)   -> NF.moe_cte(**kw) with the per-token dequant scale of the FP8 hidden states
"""
import os

import nki
import torch
from nkilib.core.moe.moe_cte.moe_cte import ActFnType, ExpertAffinityScaleMode, MoECTESpec, ShardOnIConfig, SkipMode
from nkilib.core.moe.moe_cte.moe_cte import moe_cte as nki_moe_cte_kernel

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config

FP8_MAX = 240.0
_AG_U8 = os.environ.get("QWEN35_MOE_AG_FP8_U8", "0") == "1"  # gather the FP8 rows as uint8 (if the CC rejects fp8)


def moe_ag_fp8(group, x: torch.Tensor):
    """Per-token FP8 quantization of this rank's rows x [n, H], then all-gather of the rows and their scales."""
    xf = x.float()
    s = (xf.abs().amax(dim=-1, keepdim=True) * (1.0 / FP8_MAX)).clamp(min=1e-6)
    q = (xf * (1.0 / s)).to(torch.float8_e4m3fn)
    if _AG_U8:
        qg = group.all_gather(q.view(torch.uint8), dim=0).view(torch.float8_e4m3fn)
    else:
        qg = group.all_gather(q, dim=0)
    return qg, group.all_gather(s, dim=0)


@nki.jit(mode="trace")
def _moe_cte_preq_kernel(hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
                         token_position_to_id, block_to_expert, conditions, gate_up_proj_scale, down_proj_scale,
                         gate_up_hidden_scale, block_size: int, num_static_block: int,
                         compute_dtype=None, skip_token: bool = True, is_tensor_update_accumulating: bool = True):
    from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
    spec = MoECTESpec(implementation=MoECTEImplementation.shard_on_i_hybrid,
                      shard_on_I=ShardOnIConfig(num_static_block=num_static_block))
    return nki_moe_cte_kernel(
        hidden_states=hidden_states, expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight, down_proj_weight=down_proj_weight,
        token_position_to_id=token_position_to_id, block_to_expert=block_to_expert, block_size=block_size, spec=spec,
        conditions=conditions, gate_up_proj_scale=gate_up_proj_scale, down_proj_scale=down_proj_scale,
        activation_function=ActFnType.SiLU, skip_dma=SkipMode(skip_token=skip_token, skip_weight=False),
        compute_dtype=compute_dtype, is_tensor_update_accumulating=is_tensor_update_accumulating,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE, gate_up_hidden_scale=gate_up_hidden_scale)


def moe_cte_preq(gate_up_hidden_scale, *, hidden_states, expert_affinities_masked, gate_up_proj_weight,
                 down_proj_weight, token_position_to_id, block_to_expert, conditions, gate_up_proj_scale,
                 down_proj_scale, block_size, num_static_block, compute_dtype, skip_token=True,
                 is_tensor_update_accumulating=True, **unused):
    """The shard_on_I hybrid FP8 kernel on pre-quantized FP8 hidden states (POST_SCALE, SiLU)."""
    return wrap_nki(_moe_cte_preq_kernel)[get_logical_nc_config()](
        hidden_states=hidden_states, expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=gate_up_proj_weight, down_proj_weight=down_proj_weight,
        token_position_to_id=token_position_to_id, block_to_expert=block_to_expert, conditions=conditions,
        gate_up_proj_scale=gate_up_proj_scale, down_proj_scale=down_proj_scale,
        gate_up_hidden_scale=gate_up_hidden_scale, block_size=block_size, num_static_block=num_static_block,
        compute_dtype=compute_dtype, skip_token=skip_token, is_tensor_update_accumulating=is_tensor_update_accumulating)
