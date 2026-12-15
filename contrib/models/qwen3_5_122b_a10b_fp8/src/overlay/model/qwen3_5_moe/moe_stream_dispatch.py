# SPDX-License-Identifier: Apache-2.0
"""Decode dispatch of the FP8 routed experts of Qwen3_5MoeExperts to moe_stream_decode_kernel (EP, per-channel FP8
experts, LNC 2, up to 256 decode rows).

nkilib moe_block_tkg (FP8 row quantization) reads the local experts at 192 GB/s at 64 rows (0.785 ms a layer on trn2) and
at 76 GB/s at 256 rows (2.0 ms). moe_stream_decode_kernel streams them at 428 GB/s at 64 rows (0.353 ms). This module
replaces Qwen3_5MoeExperts.forward_decode with a wrapper. When the kernel applies, the wrapper runs the post-attention
RMSNorm, the router (NF.router: linear, softmax, top-k, renormalization), selects this rank's affinities, runs the kernel
and then the original tail (the MoE all-reduce and the shared expert). Otherwise it calls the original method.

The wrapper lives outside model_bf16.py, so the lines of the traced prefill code do not move and the prefill NEFFs in
the compile cache stay valid. VLLM_NEURON_BACKEND_QWEN35_MOE_STREAM_DECODE (default on) selects the kernel.

For more than 128 rows, moe_gather_decode2_kernel computes each expert on its gathered rows only (one 128-row
capacity tile, a second tile in a dynamic loop for an expert with more rows): 0.557 against 0.669 ms a layer at 256
rows, the same accuracy. VLLM_NEURON_BACKEND_QWEN35_MOE_GATHER_DECODE (default on; 0 = off) selects it. It is read
here and not in envs.py, because an envs.py edit moves traced lines.
"""

import os

import torch

from vllm_neuron import envs
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .model_bf16 import Qwen3_5MoeExperts

_ORIG_FORWARD_DECODE = Qwen3_5MoeExperts.forward_decode
_MAX_ROWS = 256
# Rows above which the gathered kernel runs. The compile cache keys on the traced torch source and not on the NKI
# source: edit this line (the kernel version tag) to rebuild the decode graphs after a moe_gather_decode2.py change.
_GATHER_MIN_ROWS, _GATHER_KERNEL_TAG = 128, "v5-routing-interleave-hr-dve"
# The MoE front (post-attention norm, local affinities). VLLM_NEURON_BACKEND_QWEN35_MOE_FRONT_ONEHOT (default on; 0 =
# index_select) selects the local affinities by a one-hot matmul: the same values, -0.64 ms a 256-row step (87.8 ->
# 87.2 ms). VLLM_NEURON_BACKEND_QWEN35_MOE_FRONT_NORM_KERNEL=1 (default off) runs the NKI row norm above this many rows.
_FRONT_NORM_KERNEL_MIN_ROWS = 128


def use_moe_stream_decode(layer, x: torch.Tensor) -> bool:
    """Return True if moe_stream_decode_kernel applies to this decode step of the layer."""
    if not (envs.VLLM_NEURON_BACKEND_QWEN35_MOE_STREAM_DECODE and can_run_kernel(x)):
        return False
    rows = x.numel() // x.shape[-1]
    return bool(
        getattr(layer, "fp8_channel", False)
        and layer.ep_degree > 1 and layer.tp_degree == 1
        and getattr(layer, "expert_perm", None) is None
        and get_logical_nc_config() == 2 and layer.num_local_experts % 2 == 0
        and layer.hidden_size % 1024 == 0 and layer.intermediate_size_per_rank % 512 == 0
        and rows <= _MAX_ROWS
    )


def _forward_decode_stream(self, hidden_states: torch.Tensor, rank: torch.Tensor):
    if not use_moe_stream_decode(self, hidden_states):
        return _ORIG_FORWARD_DECODE(self, hidden_states, rank)
    import vllm_neuron.functional as NF
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from vllm_neuron.functional.moe.router import RouterComputationOrder

    from .moe_stream_decode import moe_stream_decode_kernel

    H, E_L = self.hidden_size, self.num_local_experts
    x = hidden_states.reshape(-1, H)
    if (x.shape[0] > _FRONT_NORM_KERNEL_MIN_ROWS and x.dtype == torch.bfloat16
            and os.environ.get("VLLM_NEURON_BACKEND_QWEN35_MOE_FRONT_NORM_KERNEL", "0") == "1"):
        # The NKI row norm: at most one bf16 ulp from XLA's (HF's) norm. It gives -0.2 ms a 256-row step, but greedy
        # outputs diverge earlier than run-to-run noise (36-43 of 256 identical in 200 tokens, against 96-99). Off.
        from .moe_block_common import split_gamma_bf16x3
        from .prefill_norm_kernel import rms_norm_prefill_kernel

        g3 = split_gamma_bf16x3(1.0 + self.post_attention_layernorm.weight.float(), check=False)
        normed = wrap_nki(rms_norm_prefill_kernel)[get_logical_nc_config()](x.contiguous(), g3)
    else:
        normed = self.post_attention_layernorm(x).to(torch.bfloat16)
    affinities = NF.router(
        hidden_states=normed,
        router_weights=self.router_weight,
        top_k=self.num_experts_per_token,
        activation="softmax",
        computation_dtype=torch.bfloat16,
        router_computation_order=RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER,
    )
    ep_rank = (rank % (self.ep_degree * self.tp_degree)) // self.tp_degree
    local_ids = (torch.arange(E_L, device=x.device, dtype=torch.int32)
                 + ep_rank.reshape(-1)[:1].to(torch.int32) * E_L)
    if os.environ.get("VLLM_NEURON_BACKEND_QWEN35_MOE_FRONT_ONEHOT", "1") != "0":
        # This rank's columns as a one-hot matmul [T, E] @ [E, E_L]: each output is one bf16 term (exact), the same
        # values as index_select, which XLA lowers to a gather that costs ~29 us a layer at 256 rows.
        onehot = (torch.arange(affinities.shape[1], device=x.device, dtype=torch.int32)[:, None]
                  == local_ids[None, :]).to(affinities.dtype)
        aff_local = (affinities @ onehot).to(torch.float32).contiguous()
    else:
        aff_local = NF.get_local_expert_affinities(affinities, local_ids).to(torch.float32).contiguous()
    kernel = moe_stream_decode_kernel
    if (x.shape[0] > _GATHER_MIN_ROWS and _GATHER_KERNEL_TAG
            and os.environ.get("VLLM_NEURON_BACKEND_QWEN35_MOE_GATHER_DECODE", "1") != "0"):
        from .moe_gather_decode2 import moe_gather_decode2_kernel as kernel
    y = wrap_nki(kernel)[get_logical_nc_config()](
        normed.contiguous(), aff_local, self.gate_up_proj_weight, self.down_proj_weight, self.gate_up_proj_scale,
        self.down_proj_scale)
    routed_output = y.to(hidden_states.dtype)

    # The tail of Qwen3_5MoeExperts.forward_decode: the MoE all-reduce and the shared expert
    fused_ar = self._use_fused_moe_all_reduce()
    if self.moe_group.world_size > 1 and not fused_ar:
        routed_output = self.moe_group.all_reduce(routed_output)
    shared_output = self._shared_expert_forward(normed.to(hidden_states.dtype), reduce=not fused_ar)
    if fused_ar:
        part = y + shared_output  # the fp32 routed partial (no bf16 rounding before the sum)
        if envs.VLLM_NEURON_BACKEND_QWEN35_DECODE_AR_BF16:
            part = part.to(torch.bfloat16)
        return self.moe_group.all_reduce(part).to(routed_output.dtype)
    return routed_output + shared_output


Qwen3_5MoeExperts.forward_decode = _forward_decode_stream
