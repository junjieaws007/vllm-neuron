# SPDX-License-Identifier: Apache-2.0
"""Decode dispatch of Qwen3_5MoeGatedDeltaNet to deltanet_decode_kernel_mh (one key head, several value heads per
rank, for example Qwen3.5-122B-A10B at TP16: 1 key head and 4 value heads per rank).

The existing NKI decode kernels need one key head and one value head per rank. With more value heads, the layer
used the XLA path, whose state gathers, recurrence and scatters are slow at a decode batch of 64 (about 4 s per step
for 36 layers). This module replaces Qwen3_5MoeGatedDeltaNet._forward_decode with a wrapper: when the kernel
applies, the wrapper runs the input projections, the kernel (the state gather and scatter at the slots are in the
kernel) and out_proj with its all-reduce. Otherwise it calls the original method.

The wrapper lives outside model_bf16.py, so the lines of the traced prefill code do not move and the prefill NEFFs
in the compile cache stay valid. VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_MH (default on) selects the kernel.
"""

import os

import torch

from vllm_neuron import envs
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .model_bf16 import Qwen3_5MoeGatedDeltaNet

_ORIG_FORWARD_DECODE = Qwen3_5MoeGatedDeltaNet._forward_decode


def use_deltanet_decode_mh(layer, x: torch.Tensor, num_rows: int) -> bool:
    """Return True if deltanet_decode_kernel_mh applies to this decode step of the layer."""
    if not (envs.VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_MH and can_run_kernel(x)):
        return False
    conv_cache = getattr(layer, "conv_state_cache", None)
    rec_cache = getattr(layer, "recurrent_state_cache", None)
    return (
        conv_cache is not None and rec_cache is not None
        and conv_cache.dtype == torch.bfloat16 and rec_cache.dtype == torch.float32
        and layer.num_k_heads_per_rank == 1
        and layer.num_v_heads_per_rank > 1
        and layer.num_v_splits == 1
        and not getattr(layer, "row_group_instance", False)
        and layer.head_k_dim <= 128 and layer.head_v_dim <= 128
        and num_rows <= 128 * get_logical_nc_config()
        and num_rows % get_logical_nc_config() == 0
    )


def _forward_decode_mh(self, hidden_states: torch.Tensor, state_slots: torch.Tensor | None = None) -> torch.Tensor:
    B, T, _ = hidden_states.shape
    N = B * T
    if state_slots is None or not use_deltanet_decode_mh(self, hidden_states, N):
        return _ORIG_FORWARD_DECODE(self, hidden_states, state_slots=state_slots)
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .deltanet_decode_mh import deltanet_decode_kernel_mh
    if self.state_vk and os.environ.get("VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_V3", "1") != "0":
        from .deltanet_decode_mh2 import deltanet_decode_kernel_mh  # noqa: F811 (pipelined state stream)

    HV, Dv = self.num_v_heads_per_rank, self.head_v_dim
    mixed_qkv, z, b, a = self._in_proj(hidden_states.reshape(N, 1, -1))
    A = -self.A_log.float().exp()
    gate_params = torch.stack([A, self.dt_bias.float()]).reshape(2, HV)
    ab = torch.cat([a.reshape(N, HV), b.reshape(N, HV)], dim=1)
    n_slots = self.conv_state_cache.shape[0]
    slots = state_slots[:N].to(torch.long)
    slots_k = torch.where(slots >= 0, slots, torch.full_like(slots, n_slots)).to(torch.int32).reshape(N, 1)
    o = wrap_nki(deltanet_decode_kernel_mh)[get_logical_nc_config()](
        mixed_qkv.reshape(N, self.conv_dim_per_rank), z.reshape(N, HV * Dv), ab, self.conv_state_cache,
        self.recurrent_state_cache, slots_k, self.conv1d.weight.squeeze(1), gate_params,
        self.norm.weight.reshape(1, Dv), state_vk=bool(self.state_vk))[0]
    out = self._out_proj(o.reshape(N, 1, self.value_dim_per_rank))
    if self.world_size > 1:
        out = self.tp_group.all_reduce(
            out.to(torch.bfloat16) if envs.VLLM_NEURON_BACKEND_QWEN35_DECODE_AR_BF16 else out).to(torch.bfloat16)
    else:
        out = out.to(torch.bfloat16)
    return out.reshape(B, T, -1)


Qwen3_5MoeGatedDeltaNet._forward_decode = _forward_decode_mh
