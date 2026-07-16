# SPDX-License-Identifier: Apache-2.0
"""Test MoE in isolation: same input → compare HF vs Neuron output."""
import pytest
import torch
import torch.nn as nn
import torch.distributed as dist
import sys
import os
import json

sys.path.insert(0, "/home/hnchn/private-vllm-neuron")

from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM
from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeDecoderLayer
import vllm_neuron.functional as NF
from vllm_neuron.functional.moe.router import RouterComputationOrder
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
import nki.language as nl
import math
from vllm_neuron.model.qwen3_5_moe.config import Qwen3_5MoeConfig
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.executor import MPExecutor
from vllm_neuron.utils.weight_loader import get_weight_loader
from vllm_neuron import envs

MODEL_PATH = "/kaena/models/Qwen3.5-397B-A17B"


class MoEWrapper(nn.Module):
    """Wraps decoder layer's MLP (MoE) — applies post_attention_layernorm + MoE.

    Optional real_len/pad_len reproduce the runner's padded prefill: the input is padded to
    pad_len with zeros and positions are padded with 0 (so the MoE's padding_mask excludes the
    pad tokens), exactly like run_4L. Left as None (default) => unpadded, positions=arange(T)."""
    def __init__(self, layer, real_len=None, pad_len=None):
        super().__init__()
        self.mlp = layer.mlp
        self.rank = dist.get_rank()
        self.real_len = real_len
        self.pad_len = pad_len

    def forward(self, hidden_states):
        T = hidden_states.shape[0]
        real = self.real_len if self.real_len is not None else T
        if self.pad_len is not None and T < self.pad_len:
            pad = torch.zeros(self.pad_len - T, hidden_states.shape[1],
                              dtype=hidden_states.dtype, device=hidden_states.device)
            hidden_states = torch.cat([hidden_states, pad], dim=0)
        if self.pad_len is not None:
            # positions padded with 0 (runner behavior) so argmax(positions)=last real index.
            positions = torch.nn.functional.pad(
                torch.arange(real, device=hidden_states.device),
                (0, hidden_states.shape[0] - real),
            )
        else:
            positions = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        rank = torch.tensor(self.rank, device=hidden_states.device)
        return self.mlp(hidden_states, positions=positions, is_decode=False, rank=rank)


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_neuron(world_size):
    """MoE only: HF vs Neuron with same input."""
    dt = torch.bfloat16

    # HF reference — get MoE block from layer 0
    print("\n  Loading HF model...", flush=True)
    config_hf = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if hasattr(config_hf, "text_config"):
        config_hf.text_config.num_hidden_layers = 1
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, config=config_hf, torch_dtype=dt, trust_remote_code=True,
    ).eval()

    if hasattr(hf_model.model, "layers"):
        hf_layer = hf_model.model.layers[0]
    elif hasattr(hf_model.model, "model"):
        hf_layer = hf_model.model.model.layers[0]

    # Use fixed input (post-DeltaNet hidden states)
    torch.manual_seed(42)
    x = torch.randn(1, 8, 4096, dtype=dt)

    print("  Running HF MoE...", flush=True)
    with torch.no_grad():
        # HF: post_attention_layernorm → MoE
        hf_normed = hf_layer.post_attention_layernorm(x)
        ref_out = hf_layer.mlp(hf_normed)
        if isinstance(ref_out, tuple):
            ref_out = ref_out[0]
    print(f"  HF MoE out: shape={list(ref_out.shape)} max={ref_out.float().abs().max():.6f} mean={ref_out.float().mean():.6f}", flush=True)
    del hf_model

    # Our MoE on Neuron
    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vllm_config = get_current_vllm_config()
        vllm_config.parallel_config.enable_expert_parallel = True

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layer = Qwen3_5MoeDecoderLayer(config, batch_size=1, layer_idx=0).to(dt).eval()
        _load_moe_weights(layer, rank=rank)
        wrapped = MoEWrapper(layer)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(x.squeeze(0).to(dt))
        outputs = executor.collect()

        our_out = outputs[0].unsqueeze(0)
        diff = (our_out.float() - ref_out.float()).abs()
        print(f"  Our MoE out: shape={list(our_out.shape)} max={our_out.float().abs().max():.6f} mean={our_out.float().mean():.6f}", flush=True)
        print(f"  Diff:    max={diff.max():.6f} mean={diff.mean():.6f}", flush=True)
        max_pos = diff.squeeze(0).max(dim=-1).values.argmax().item()
        print(f"  Max diff at token pos {max_pos}", flush=True)
        assert diff.max() < 1.0, f"MoE diff too large: {diff.max():.6f}"
    finally:
        executor.shutdown()


def _load_moe_weights(layer, rank, layer_idx=0):
    """Load MoE weights for a given layer."""
    index_path = os.path.join(MODEL_PATH, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    ckpt_prefix = f"model.language_model.layers.{layer_idx}"
    state_dict = {}

    # Load all layer params (includes MoE)
    for param_name, param in layer.named_parameters():
        ckpt_key = f"{ckpt_prefix}.{param_name}"
        if ckpt_key not in weight_map:
            continue
        filepath = os.path.join(MODEL_PATH, weight_map[ckpt_key])
        with safe_open(filepath, framework="pt", device="cpu") as f:
            slice_obj = f.get_slice(ckpt_key)
            loader = get_weight_loader(param)
            state_dict[param_name] = loader.load([slice_obj], rank)

    moe_mappings = {
        "mlp.experts.gate_up_proj_weight": "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj_weight": "mlp.experts.down_proj",
        "mlp.experts.router_weight": "mlp.gate.weight",
        "mlp.experts.shared_expert_gate.weight": "mlp.shared_expert_gate.weight",
        "mlp.experts.post_attention_layernorm.weight": "post_attention_layernorm.weight",
    }
    for our_name, ckpt_suffix in moe_mappings.items():
        ckpt_key = f"{ckpt_prefix}.{ckpt_suffix}"
        if ckpt_key not in weight_map:
            continue
        parts = our_name.split('.')
        obj = layer
        for p in parts[:-1]:
            obj = getattr(obj, p, None)
            if obj is None:
                break
        if obj is None:
            continue
        param = getattr(obj, parts[-1], None)
        if param is None:
            continue
        filepath = os.path.join(MODEL_PATH, weight_map[ckpt_key])
        with safe_open(filepath, framework="pt", device="cpu") as f:
            slice_obj = f.get_slice(ckpt_key)
            loader = get_weight_loader(param)
            state_dict[our_name] = loader.load([slice_obj], rank)

    shared_gate_key = f"{ckpt_prefix}.mlp.shared_expert.gate_proj.weight"
    shared_up_key = f"{ckpt_prefix}.mlp.shared_expert.up_proj.weight"
    shared_down_key = f"{ckpt_prefix}.mlp.shared_expert.down_proj.weight"

    if shared_gate_key in weight_map and shared_up_key in weight_map:
        parts = "mlp.experts.shared_gate_up_proj_weight".split('.')
        obj = layer
        for p in parts[:-1]:
            obj = getattr(obj, p, None)
            if obj is None:
                break
        if obj is not None:
            param = getattr(obj, parts[-1], None)
            if param is not None:
                fg_path = os.path.join(MODEL_PATH, weight_map[shared_gate_key])
                fu_path = os.path.join(MODEL_PATH, weight_map[shared_up_key])
                with safe_open(fg_path, framework="pt", device="cpu") as fg, \
                     safe_open(fu_path, framework="pt", device="cpu") as fu:
                    loader = get_weight_loader(param)
                    state_dict["mlp.experts.shared_gate_up_proj_weight"] = loader.load(
                        [fg.get_slice(shared_gate_key), fu.get_slice(shared_up_key)], rank)

    if shared_down_key in weight_map:
        parts = "mlp.experts.shared_down_proj_weight".split('.')
        obj = layer
        for p in parts[:-1]:
            obj = getattr(obj, p, None)
            if obj is None:
                break
        if obj is not None:
            param = getattr(obj, parts[-1], None)
            if param is not None:
                filepath = os.path.join(MODEL_PATH, weight_map[shared_down_key])
                with safe_open(filepath, framework="pt", device="cpu") as f:
                    loader = get_weight_loader(param)
                    state_dict["mlp.experts.shared_down_proj_weight"] = loader.load(
                        [f.get_slice(shared_down_key)], rank)

    layer.load_state_dict(state_dict, strict=False, assign=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("layer_idx", [0, 1, 2])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_real_inputs(world_size, layer_idx):
    """MoE with real inputs from the latest 4-layer prefill GPU dump."""
    dt = torch.bfloat16
    # Latest dump: layer{i}_post_attn_norm_input is the PRE-norm MoE input (post_attn_norm is
    # applied by both HF (post_attention_layernorm) and Neuron (inside the experts) below).
    gpu_dumps = "/home/hnchn/debug_tensors/gpu_dumps_decode/gpu/prefill_states"
    input_path = os.path.join(gpu_dumps, f"layer{layer_idx}_post_attn_norm_input.pt")

    if not os.path.exists(input_path):
        pytest.skip(f"Latest GPU prefill dump not found (missing {input_path})")

    x = torch.load(input_path)  # [1, real_len, 4096] bf16 (pre-norm MoE input)
    if x.dim() == 2:
        x = x.unsqueeze(0)
    print(f"\n  Layer {layer_idx} MoE input: shape={list(x.shape)} max={x.float().abs().max():.6f}", flush=True)

    # HF reference
    config_hf = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if hasattr(config_hf, "text_config"):
        config_hf.text_config.num_hidden_layers = layer_idx + 1
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, config=config_hf, torch_dtype=dt, trust_remote_code=True,
    ).eval()

    if hasattr(hf_model.model, "layers"):
        hf_layer = hf_model.model.layers[layer_idx]
    elif hasattr(hf_model.model, "model"):
        hf_layer = hf_model.model.model.layers[layer_idx]

    with torch.no_grad():
        hf_normed = hf_layer.post_attention_layernorm(x)
        ref_out = hf_layer.mlp(hf_normed)
        if isinstance(ref_out, tuple):
            ref_out = ref_out[0]
    print(f"  HF MoE out: max={ref_out.float().abs().max():.6f}", flush=True)
    del hf_model

    # HF reference
    config_hf = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if hasattr(config_hf, "text_config"):
        config_hf.text_config.num_hidden_layers = layer_idx + 1
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, config=config_hf, torch_dtype=dt, trust_remote_code=True,
    ).eval()

    if hasattr(hf_model.model, "layers"):
        hf_layer = hf_model.model.layers[layer_idx]
    elif hasattr(hf_model.model, "model"):
        hf_layer = hf_model.model.model.layers[layer_idx]

    with torch.no_grad():
        # HF MoE: post_attention_layernorm is inside mlp for HF
        hf_normed = hf_layer.post_attention_layernorm(x)
        ref_out = hf_layer.mlp(hf_normed)
        if isinstance(ref_out, tuple):
            ref_out = ref_out[0]
    print(f"  HF MoE out: max={ref_out.float().abs().max():.6f}", flush=True)
    del hf_model

    # Our MoE on Neuron
    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vllm_config = get_current_vllm_config()
        vllm_config.parallel_config.enable_expert_parallel = True

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = layer_idx + 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layer = Qwen3_5MoeDecoderLayer(config, batch_size=1, layer_idx=layer_idx).to(dt).eval()
        _load_moe_weights(layer, rank=rank, layer_idx=layer_idx)
        wrapped = MoEWrapper(layer, real_len=x.shape[1], pad_len=256)  # pad like run_4L
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(x.squeeze(0).to(dt))
        outputs = executor.collect()

        our_out = outputs[0][:x.shape[1]].unsqueeze(0)  # slice padded output back to real tokens
        diff = (our_out.float() - ref_out.float()).abs()
        gmax = ref_out.float().abs().max()
        rel = (diff.max() / gmax).item() if gmax > 0 else float("inf")
        print(f"  Our MoE out: max={our_out.float().abs().max():.6f}", flush=True)
        print(f"  Diff layer{layer_idx}: rel_max={rel:.4f} max={diff.max():.6f} mean={diff.mean():.6f} "
              f"median={diff.flatten().median():.6f}", flush=True)
        assert diff.max() < 1.0, f"MoE layer{layer_idx} diff too large: {diff.max():.6f}"
    finally:
        executor.shutdown()



class SharedExpertWrapper(nn.Module):
    """Wraps only the shared expert path: post_attention_layernorm → shared_expert."""
    def __init__(self, layer):
        super().__init__()
        self.experts = layer.mlp.experts
        self.rank = dist.get_rank()

    def forward(self, hidden_states):
        # Same as forward_prefill but only shared expert
        hidden_states = self.experts.post_attention_layernorm(hidden_states)
        shared_output = self.experts._shared_expert_forward(hidden_states)
        return shared_output


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("layer_idx", [0, 1, 2])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_vs_gpu(world_size, layer_idx):
    """MoE with GPU inputs: compare Neuron vs GPU output."""
    dt = torch.bfloat16
    gpu_dumps = "/home/hnchn/debug_tensors/gpu_dumps"
    # Use pre-norm input (un-normed) — our MoEWrapper applies norm internally
    input_path = os.path.join(gpu_dumps, f"layer{layer_idx}_post_attn_norm_input.pt")
    ref_output_path = os.path.join(gpu_dumps, f"layer{layer_idx}_moe_output.pt")

    if not os.path.exists(input_path) or not os.path.exists(ref_output_path):
        pytest.skip(f"GPU dumps not found at {gpu_dumps}")

    x = torch.load(input_path)  # [1, 8, 4096] bf16
    gpu_ref_out = torch.load(ref_output_path)  # [1, 8, 4096] bf16
    print(f"\n  Layer {layer_idx} MoE input (from GPU): shape={list(x.shape)} max={x.float().abs().max():.6f}", flush=True)
    print(f"  GPU MoE output: max={gpu_ref_out.float().abs().max():.6f}", flush=True)

    # Our MoE on Neuron
    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vllm_config = get_current_vllm_config()
        vllm_config.parallel_config.enable_expert_parallel = True

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = layer_idx + 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layer = Qwen3_5MoeDecoderLayer(config, batch_size=1, layer_idx=layer_idx).to(dt).eval()
        _load_moe_weights(layer, rank=rank, layer_idx=layer_idx)
        wrapped = MoEWrapper(layer)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(x.squeeze(0).to(dt))
        outputs = executor.collect()

        our_out = outputs[0].unsqueeze(0)
        diff = (our_out.float() - gpu_ref_out.float()).abs()
        print(f"  Neuron MoE out: max={our_out.float().abs().max():.6f}", flush=True)
        print(f"  Diff layer{layer_idx} (Neuron vs GPU): max={diff.max():.6f} mean={diff.mean():.6f}", flush=True)
        assert diff.max() < 1.0, f"MoE layer{layer_idx} Neuron vs GPU diff too large: {diff.max():.6f}"
    finally:
        executor.shutdown()


class RouterOnlyWrapper(nn.Module):
    """Wraps MoE to return only router output (expert_affinities)."""
    def __init__(self, layer):
        super().__init__()
        self.experts = layer.mlp.experts
        self.rank = dist.get_rank()

    def forward(self, hidden_states):
        """Takes already-normed input, runs router only, returns expert_affinities."""
        experts = self.experts

        expert_affinities = NF.router(
            hidden_states=hidden_states,
            router_weights=experts.router_weight.T,
            top_k=experts.num_experts_per_token,
            activation="softmax",
            computation_dtype=torch.float32,
            router_computation_order=RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER,
        )

        return expert_affinities


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("layer_idx", [0, 1, 2])
@pytest.mark.usefixtures("dist_cleanup")
def test_router_vs_gpu(world_size, layer_idx):
    """Router only: compare Neuron expert_affinities vs GPU router decision."""
    dt = torch.bfloat16
    gpu_dumps = "/home/hnchn/debug_tensors/gpu_dumps"
    input_path = os.path.join(gpu_dumps, f"layer{layer_idx}_moe_input.pt")
    ref_scores_path = os.path.join(gpu_dumps, f"layer{layer_idx}_router_scores.pt")
    ref_indices_path = os.path.join(gpu_dumps, f"layer{layer_idx}_router_indices.pt")

    if not os.path.exists(input_path):
        pytest.skip(f"GPU dumps not found")

    x = torch.load(input_path)  # [1, 8, 4096] bf16 — already normed
    print(f"\n  Layer {layer_idx} router input (normed, from GPU): shape={list(x.shape)} max={x.float().abs().max():.6f}", flush=True)

    # Our router on Neuron
    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vllm_config = get_current_vllm_config()
        vllm_config.parallel_config.enable_expert_parallel = True

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = layer_idx + 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layer = Qwen3_5MoeDecoderLayer(config, batch_size=1, layer_idx=layer_idx).to(dt).eval()
        _load_moe_weights(layer, rank=rank, layer_idx=layer_idx)
        wrapped = RouterOnlyWrapper(layer)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(x.squeeze(0).to(dt))
        outputs = executor.collect()

        neuron_affinities = outputs[0]  # [8, 512] sparse
        print(f"  Neuron affinities: shape={list(neuron_affinities.shape)} nonzero_per_row={(neuron_affinities > 0).sum(dim=-1).float().mean():.1f}", flush=True)

        # Extract top-k from Neuron affinities
        neuron_topk_vals, neuron_topk_idx = neuron_affinities.topk(10, dim=-1)
        print(f"  Neuron top-10 indices[0]: {neuron_topk_idx[0].tolist()}", flush=True)
        print(f"  Neuron top-10 values[0]: {neuron_topk_vals[0].tolist()}", flush=True)

        # Compare with GPU router (if available)
        if os.path.exists(ref_scores_path) and os.path.exists(ref_indices_path):
            gpu_scores = torch.load(ref_scores_path)  # [8, 10]
            gpu_indices = torch.load(ref_indices_path)  # [8, 10]
            print(f"  GPU top-10 indices[0]: {gpu_indices[0].tolist()}", flush=True)
            print(f"  GPU top-10 values[0]: {gpu_scores[0].tolist()}", flush=True)

            # Compare: how many experts match
            for t in range(min(8, x.shape[1] if x.dim() == 3 else x.shape[0])):
                neuron_set = set(neuron_topk_idx[t].tolist())
                gpu_set = set(gpu_indices[t].tolist())
                overlap = len(neuron_set & gpu_set)
                print(f"    token {t}: {overlap}/10 experts match", flush=True)
        else:
            print("  GPU router scores/indices not available (re-run GPU script)", flush=True)

    finally:
        executor.shutdown()


class RoutedOnlyWrapper(nn.Module):
    """Wraps MoE to return only routed expert output (no shared expert)."""
    def __init__(self, layer):
        super().__init__()
        self.experts = layer.mlp.experts
        self.rank = dist.get_rank()

    def forward(self, hidden_states):
        """Takes already-normed input, runs router + routed experts."""
        rank = torch.tensor(self.rank, device=hidden_states.device)
        experts = self.experts

        # Router on full input (all ranks have same tokens)
        expert_affinities = NF.router(
            hidden_states=hidden_states,
            router_weights=experts.router_weight.T,
            top_k=experts.num_experts_per_token,
            activation="softmax",
            computation_dtype=torch.float32,
            router_computation_order=RouterComputationOrder.PRENORM_LINEAR_ACT_TOPK_RENORM_SCATTER,
        )

        # No all_gather needed — all ranks already have full T tokens
        if experts.ep_degree > 1:
            ep_rank = (rank % (experts.ep_degree * experts.tp_degree)) // experts.tp_degree
            local_expert_indices = (
                torch.arange(experts.num_local_experts, device=hidden_states.device, dtype=torch.int32)
                + ep_rank.to(torch.int32) * experts.num_local_experts
            )
            expert_affinities = NF.get_local_expert_affinities(expert_affinities, local_expert_indices)

        (expert_affinities_masked, token_position_to_id, block_to_expert, conditions) = NF.build_blockwise_mapping(
            expert_affinities=expert_affinities,
            num_local_experts=experts.num_local_experts,
            num_experts_per_token=experts.num_experts_per_token,
            block_size=experts.block_size,
            moe_group=experts.ep_tp_group,
            tp_degree=experts.tp_degree,
            padding_mask=None,
        )

        num_tokens = hidden_states.shape[0]
        num_static_block = math.ceil(
            num_tokens * experts.num_experts_per_token / experts.ep_degree / experts.block_size
        )

        routed_output = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=experts.gate_up_proj_weight.reshape(
                experts.num_local_experts, experts.hidden_size, 2, experts.intermediate_size_per_rank,
            ),
            down_proj_weight=experts.down_proj_weight,
            activation_function=ActFnType.SiLU,
            block_size=experts.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
            num_static_block=num_static_block,
        )

        if experts.moe_group.world_size > 1:
            routed_output = experts.moe_group.all_reduce(routed_output)

        return routed_output


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("layer_idx", [0, 1, 2])
@pytest.mark.usefixtures("dist_cleanup")
def test_routed_experts_vs_gpu(world_size, layer_idx):
    """Routed experts only (no shared): Neuron moe_cte vs GPU."""
    dt = torch.bfloat16
    gpu_dumps = "/home/hnchn/debug_tensors/gpu_dumps"
    input_path = os.path.join(gpu_dumps, f"layer{layer_idx}_moe_input.pt")
    ref_output_path = os.path.join(gpu_dumps, f"layer{layer_idx}_routed_experts_output.pt")

    if not os.path.exists(input_path) or not os.path.exists(ref_output_path):
        pytest.skip(f"GPU dumps not found (need layer{layer_idx}_routed_experts_output.pt)")

    x = torch.load(input_path)  # [1, T, 4096] bf16
    gpu_routed_out = torch.load(ref_output_path)  # [T, 4096] bf16
    x_flat = x.squeeze(0) if x.dim() == 3 else x  # [T, 4096]
    print(f"\n  Layer {layer_idx} routed experts input (from GPU): shape={list(x.shape)} max={x.float().abs().max():.6f}", flush=True)
    print(f"  GPU routed output: max={gpu_routed_out.float().abs().max():.6f}", flush=True)

    # Our routed experts on Neuron
    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vllm_config = get_current_vllm_config()
        vllm_config.parallel_config.enable_expert_parallel = True

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = layer_idx + 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layer = Qwen3_5MoeDecoderLayer(config, batch_size=1, layer_idx=layer_idx).to(dt).eval()
        _load_moe_weights(layer, rank=rank, layer_idx=layer_idx)
        wrapped = RoutedOnlyWrapper(layer)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(x_flat.to(dt))
        outputs = executor.collect()

        our_out = outputs[0]
        if gpu_routed_out.dim() == 3:
            gpu_routed_out = gpu_routed_out.squeeze(0)
        diff = (our_out.float() - gpu_routed_out.float()).abs()
        print(f"  Neuron routed out: max={our_out.float().abs().max():.6f}", flush=True)
        print(f"  Diff layer{layer_idx} routed (Neuron vs GPU): max={diff.max():.6f} mean={diff.mean():.6f}", flush=True)
        assert diff.max() < 1.0, f"Routed experts layer{layer_idx} diff too large: {diff.max():.6f}"
    finally:
        executor.shutdown()


class RoutedWithGpuAffinitiesWrapper(nn.Module):
    """Wraps MoE to test moe_cte with GPU's routing decision (bypasses our router).
    Input is [hidden_states; gpu_affinities] concatenated along dim=-1.
    hidden_states: [T, 4096], gpu_affinities: [T, 512] -> input: [T, 4608]
    """
    def __init__(self, layer):
        super().__init__()
        self.experts = layer.mlp.experts
        self.rank = dist.get_rank()

    def forward(self, combined_input):
        """Input: [T_local, 4096+512] = hidden_states concat gpu_affinities (SP shard)."""
        hidden_states = combined_input[:, :4096].contiguous()
        expert_affinities = combined_input[:, 4096:].contiguous()  # [T_local, 512]

        rank = torch.tensor(self.rank, device=hidden_states.device)
        experts = self.experts

        # No all_gather needed — all ranks already have full T tokens
        if experts.ep_degree > 1:
            ep_rank = (rank % (experts.ep_degree * experts.tp_degree)) // experts.tp_degree
            local_expert_indices = (
                torch.arange(experts.num_local_experts, device=hidden_states.device, dtype=torch.int32)
                + ep_rank.to(torch.int32) * experts.num_local_experts
            )
            expert_affinities = NF.get_local_expert_affinities(expert_affinities, local_expert_indices)

        (expert_affinities_masked, token_position_to_id, block_to_expert, conditions) = NF.build_blockwise_mapping(
            expert_affinities=expert_affinities,
            num_local_experts=experts.num_local_experts,
            num_experts_per_token=experts.num_experts_per_token,
            block_size=experts.block_size,
            moe_group=experts.ep_tp_group,
            tp_degree=experts.tp_degree,
            padding_mask=None,
        )

        num_tokens = hidden_states.shape[0]
        num_static_block = math.ceil(
            num_tokens * experts.num_experts_per_token / experts.ep_degree / experts.block_size
        )

        routed_output = NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=experts.gate_up_proj_weight.reshape(
                experts.num_local_experts, experts.hidden_size, 2, experts.intermediate_size_per_rank,
            ),
            down_proj_weight=experts.down_proj_weight,
            activation_function=ActFnType.SiLU,
            block_size=experts.block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
            num_static_block=num_static_block,
        )

        # All-reduce to sum partial results from all ranks
        if experts.moe_group.world_size > 1:
            routed_output = experts.moe_group.all_reduce(routed_output)

        return routed_output


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("layer_idx", [0, 1, 2])
@pytest.mark.usefixtures("dist_cleanup")
def test_routed_experts_gpu_affinities(world_size, layer_idx):
    """Routed experts with GPU's routing decision: isolates moe_cte error."""
    dt = torch.bfloat16
    gpu_dumps = "/home/hnchn/debug_tensors/gpu_dumps"
    input_path = os.path.join(gpu_dumps, f"layer{layer_idx}_moe_input.pt")
    ref_output_path = os.path.join(gpu_dumps, f"layer{layer_idx}_routed_experts_output.pt")
    scores_path = os.path.join(gpu_dumps, f"layer{layer_idx}_router_scores.pt")
    indices_path = os.path.join(gpu_dumps, f"layer{layer_idx}_router_indices.pt")

    for p in [input_path, ref_output_path, scores_path, indices_path]:
        if not os.path.exists(p):
            pytest.skip(f"Missing: {p}")

    x = torch.load(input_path)  # [1, 8, 4096] bf16 — already normed
    gpu_routed_out = torch.load(ref_output_path)  # [8, 4096] bf16
    gpu_scores = torch.load(scores_path)  # [8, 10]
    gpu_indices = torch.load(indices_path)  # [8, 10]

    # Reconstruct expert_affinities [8, 512] from GPU scores+indices
    T = gpu_scores.shape[0]
    E = 512
    gpu_affinities = torch.zeros(T, E, dtype=torch.float32)
    gpu_affinities.scatter_(1, gpu_indices.long(), gpu_scores.float())

    print(f"\n  Layer {layer_idx} moe_cte with GPU affinities", flush=True)
    print(f"  Input: shape={list(x.shape)} max={x.float().abs().max():.6f}", flush=True)
    print(f"  GPU routed output: max={gpu_routed_out.float().abs().max():.6f}", flush=True)
    print(f"  GPU affinities: shape={list(gpu_affinities.shape)} nonzero_per_row={(gpu_affinities > 0).sum(dim=-1).float().mean():.1f}", flush=True)

    # Combine hidden_states and affinities into single input [T, 4096+512]
    x_flat = x.squeeze(0) if x.dim() == 3 else x  # [T, 4096]
    T = x_flat.shape[0]
    combined_input = torch.cat([x_flat.float(), gpu_affinities], dim=-1).to(dt)  # [T, 4608]

    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vllm_config = get_current_vllm_config()
        vllm_config.parallel_config.enable_expert_parallel = True

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = layer_idx + 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layer = Qwen3_5MoeDecoderLayer(config, batch_size=1, layer_idx=layer_idx).to(dt).eval()
        _load_moe_weights(layer, rank=rank, layer_idx=layer_idx)
        wrapped = RoutedWithGpuAffinitiesWrapper(layer)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        # All ranks get same input (no SP — model uses all_reduce for MoE)
        executor.dispatch(combined_input)
        outputs = executor.collect()

        our_out = outputs[0]
        if our_out.dim() == 3:
            our_out = our_out.squeeze(0)
        if gpu_routed_out.dim() == 3:
            gpu_routed_out = gpu_routed_out.squeeze(0)

        neuron_f = our_out.float()
        gpu_f = gpu_routed_out.float()
        diff = (neuron_f - gpu_f).abs()

        # Basic stats
        print(f"  Neuron out: max={neuron_f.abs().max():.6f} mean={neuron_f.abs().mean():.6f}", flush=True)
        print(f"  GPU out:    max={gpu_f.abs().max():.6f} mean={gpu_f.abs().mean():.6f}", flush=True)
        print(f"  Abs diff:   max={diff.max():.6f} mean={diff.mean():.6f}", flush=True)

        # Relative error (vs GPU magnitude)
        gpu_norm = gpu_f.abs().max()
        if gpu_norm > 0:
            print(f"  Relative error (max_diff / gpu_max): {diff.max() / gpu_norm:.4f}", flush=True)

        # Per-token L2 relative error
        for t in range(min(8, neuron_f.shape[0])):
            n_tok = neuron_f[t]
            g_tok = gpu_f[t]
            l2_diff = (n_tok - g_tok).norm()
            l2_gpu = g_tok.norm()
            rel = l2_diff / l2_gpu if l2_gpu > 0 else float('inf')
            cos = torch.nn.functional.cosine_similarity(n_tok.unsqueeze(0), g_tok.unsqueeze(0)).item()
            print(f"    token {t}: L2_diff={l2_diff:.6f} L2_gpu={l2_gpu:.6f} rel_err={rel:.4f} cos_sim={cos:.6f}", flush=True)
    finally:
        executor.shutdown()


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("layer_idx", [0, 1, 2])
@pytest.mark.usefixtures("dist_cleanup")
def test_shared_expert_real_inputs(world_size, layer_idx):
    """Shared expert only with real inputs: HF vs Neuron."""
    dt = torch.bfloat16
    debug_dir = "/home/hnchn/debug_tensors"
    input_path = os.path.join(debug_dir, f"hf_moe_input_layer{layer_idx}.pt")

    if not os.path.exists(input_path):
        pytest.skip(f"Run test_3layers_neuron first to dump MoE inputs")

    x = torch.load(input_path)  # [1, 8, 4096] bf16
    print(f"\n  Layer {layer_idx} shared expert input: shape={list(x.shape)} max={x.float().abs().max():.6f}", flush=True)

    # HF reference
    config_hf = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if hasattr(config_hf, "text_config"):
        config_hf.text_config.num_hidden_layers = layer_idx + 1
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, config=config_hf, torch_dtype=dt, trust_remote_code=True,
    ).eval()

    if hasattr(hf_model.model, "layers"):
        hf_layer = hf_model.model.layers[layer_idx]
    elif hasattr(hf_model.model, "model"):
        hf_layer = hf_model.model.model.layers[layer_idx]

    with torch.no_grad():
        # HF shared expert: norm → shared_expert → gate
        hf_normed = hf_layer.post_attention_layernorm(x)
        hf_shared = hf_layer.mlp.shared_expert(hf_normed.squeeze(0) if hf_normed.dim() == 3 else hf_normed)
        hf_shared_gated = torch.sigmoid(hf_layer.mlp.shared_expert_gate(hf_normed.squeeze(0) if hf_normed.dim() == 3 else hf_normed)) * hf_shared
        ref_out = hf_shared_gated
    print(f"  HF shared expert out: max={ref_out.float().abs().max():.6f}", flush=True)
    del hf_model

    # Our shared expert on Neuron
    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vllm_config = get_current_vllm_config()
        vllm_config.parallel_config.enable_expert_parallel = True

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = layer_idx + 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layer = Qwen3_5MoeDecoderLayer(config, batch_size=1, layer_idx=layer_idx).to(dt).eval()
        _load_moe_weights(layer, rank=rank, layer_idx=layer_idx)
        wrapped = SharedExpertWrapper(layer)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(x.squeeze(0).to(dt))
        outputs = executor.collect()

        our_out = outputs[0]
        if our_out.dim() == 2:
            our_out = our_out.unsqueeze(0)
        ref = ref_out.unsqueeze(0) if ref_out.dim() == 2 else ref_out
        diff = (our_out.float() - ref.float()).abs()
        print(f"  Our shared expert out: max={our_out.float().abs().max():.6f}", flush=True)
        print(f"  Shared expert diff layer{layer_idx}: max={diff.max():.6f} mean={diff.mean():.6f}", flush=True)
        assert diff.max() < 1.0, f"Shared expert layer{layer_idx} diff too large: {diff.max():.6f}"
    finally:
        executor.shutdown()
