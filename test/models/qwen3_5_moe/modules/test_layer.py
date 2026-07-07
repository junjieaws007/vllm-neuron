# SPDX-License-Identifier: Apache-2.0
"""Test 1 decoder layer: HF (unsharded) vs CPU sharded vs Neuron sharded.

Tests first layer (linear_attention = DeltaNet + MoE):
  1. HF reference: unsharded on CPU
  2. Our implementation: CPU sharded (TP=64, no compile)
  3. Our implementation: Neuron sharded (TP=64, compiled)
"""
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
from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeDecoderLayer, Qwen3_5MoeRotaryEmbedding, Qwen3_5MoeModel
from vllm_neuron.model.qwen3_5_moe.config import Qwen3_5MoeConfig
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.executor import MPExecutor
from vllm_neuron.utils.weight_loader import get_weight_loader
from vllm_neuron import envs

MODEL_PATH = "/kaena/models/Qwen3.5-397B-A17B"


def _get_hf_reference(dt=torch.bfloat16):
    """Load HF model with 1 layer, run first layer, return output."""
    config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if hasattr(config, "text_config"):
        config.text_config.num_hidden_layers = 1
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, config=config, torch_dtype=dt, trust_remote_code=True,
    ).eval()
    return model


def _run_hf_layer(model, x):
    """Run HF's first decoder layer on input x."""
    with torch.no_grad():
        if hasattr(model.model, "layers"):
            layers = model.model.layers
        elif hasattr(model, "model") and hasattr(model.model, "model"):
            layers = model.model.model.layers
        else:
            layers = model.layers
        layer = layers[0]
        # For linear_attention layer, HF forward signature:
        # forward(hidden_states, position_embeddings=None, attention_mask=None, ...)
        out = layer(x, position_embeddings=None, attention_mask=None)
        if isinstance(out, tuple):
            out = out[0]
    return out


def _load_layer_weights(layer, rank):
    """Load weights into decoder layer using load_state_dict(assign=True), same as model_bf16."""
    index_path = os.path.join(MODEL_PATH, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    ckpt_prefix = "model.language_model.layers.0"
    state_dict = {}

    for param_name, param in layer.named_parameters():
        ckpt_key = f"{ckpt_prefix}.{param_name}"
        if ckpt_key not in weight_map:
            continue
        filepath = os.path.join(MODEL_PATH, weight_map[ckpt_key])
        with safe_open(filepath, framework="pt", device="cpu") as f:
            slice_obj = f.get_slice(ckpt_key)
            loader = get_weight_loader(param)
            loaded = loader.load([slice_obj], rank)
            state_dict[param_name] = loaded

    # MoE expert weights use different checkpoint naming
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
        # Get the param to determine its weight_loader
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
            loaded = loader.load([slice_obj], rank)
            state_dict[our_name] = loaded

    # Shared expert gate_up (concat of gate_proj + up_proj)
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
                    loaded = loader.load([fg.get_slice(shared_gate_key), fu.get_slice(shared_up_key)], rank)
                    state_dict["mlp.experts.shared_gate_up_proj_weight"] = loaded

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
                    loaded = loader.load([f.get_slice(shared_down_key)], rank)
                    state_dict["mlp.experts.shared_down_proj_weight"] = loaded

    result = layer.load_state_dict(state_dict, strict=False, assign=True)
    # Check for dtype mismatches after loading
    if dist.get_rank() == 0:
        for name, param in layer.named_parameters():
            if param.dtype != torch.bfloat16 and param.dtype != torch.float32:
                print(f"  WARN: {name} has dtype {param.dtype}", flush=True)


class LayerWrapper(nn.Module):
    """Wraps DecoderLayer to accept single hidden_states input (for MPExecutor)."""
    def __init__(self, layer, seq_len=8):
        super().__init__()
        self.layer = layer
        self.seq_len = seq_len
        self.rank = dist.get_rank()

    def forward(self, hidden_states):
        # All ranks get full sequence — no SP
        positions = torch.arange(self.seq_len, device=hidden_states.device)
        position_embeddings = (torch.zeros(1, self.seq_len, 1, device=hidden_states.device), torch.zeros(1, self.seq_len, 1, device=hidden_states.device))
        rank = torch.tensor(self.rank, device=hidden_states.device)
        out = self.layer(hidden_states, positions=positions, position_embeddings=position_embeddings, rank=rank)
        return out


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_layer_neuron(world_size):
    """1 decoder layer: HF unsharded vs Neuron compiled sharded (TP=64)."""
    dt = torch.bfloat16
    cpu_mode = envs.VLLM_NEURON_CPU_MODE

    # HF reference
    print("\n  Loading HF model...", flush=True)
    hf_model = _get_hf_reference(dt)

    torch.manual_seed(42)
    T_real = 256
    x = torch.randn(1, T_real, 4096, dtype=dt)

    print("  Running HF layer...", flush=True)
    ref_out = _run_hf_layer(hf_model, x)
    print(f"  HF out: shape={list(ref_out.shape)} max={ref_out.float().abs().max():.6f} mean={ref_out.float().mean():.6f}", flush=True)
    del hf_model

    # Our sharded on Neuron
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
        _load_layer_weights(layer, rank=rank)
        wrapped = LayerWrapper(layer, seq_len=T_real)
        if cpu_mode:
            return wrapped
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        # All ranks get full input (no SP for DeltaNet)
        executor.dispatch(x.squeeze(0).to(dt))
        outputs = executor.collect()

        our_out = outputs[0].unsqueeze(0)  # [1, T, 4096]
        diff = (our_out.float() - ref_out.float()).abs()
        print(f"  Our out: shape={list(our_out.shape)} max={our_out.float().abs().max():.6f} mean={our_out.float().mean():.6f}", flush=True)
        print(f"  Diff:    max={diff.max():.6f} mean={diff.mean():.6f}", flush=True)
        assert diff.max() < 5.0, f"Layer Neuron diff too large: {diff.max():.6f}"
    finally:
        executor.shutdown()


class ThreeLayerWrapper(nn.Module):
    """Wraps N decoder layers."""
    def __init__(self, layers, seq_len=8):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.seq_len = seq_len
        self.rank = dist.get_rank()

    def forward(self, hidden_states):
        # All ranks get full sequence — no SP
        positions = torch.arange(self.seq_len, device=hidden_states.device)
        position_embeddings = (torch.zeros(1, self.seq_len, 1, device=hidden_states.device), torch.zeros(1, self.seq_len, 1, device=hidden_states.device))
        rank = torch.tensor(self.rank, device=hidden_states.device)
        all_hidden = []
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions=positions, position_embeddings=position_embeddings, rank=rank)
            all_hidden.append(hidden_states)
        return torch.stack(all_hidden, dim=0)  # [num_layers, T, D]


def _load_layer_weights_idx(layer, rank, layer_idx):
    """Load weights for a specific layer index — same as _load_layer_weights but for any layer."""
    index_path = os.path.join(MODEL_PATH, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    ckpt_prefix = f"model.language_model.layers.{layer_idx}"
    state_dict = {}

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


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("num_layers", [1, 2, 3])
@pytest.mark.usefixtures("dist_cleanup")
def test_3layers_neuron(world_size, num_layers):
    """N decoder layers (SP, 64 tokens): HF vs Neuron."""
    dt = torch.bfloat16

    # HF reference
    print(f"\n  Loading HF model ({num_layers} layers)...", flush=True)
    config_hf = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if hasattr(config_hf, "text_config"):
        config_hf.text_config.num_hidden_layers = num_layers
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, config=config_hf, torch_dtype=dt, trust_remote_code=True,
    ).eval()

    # Random input (256 tokens, hidden_size=4096) — needs >= 128 for moe_cte kernel (block_size=256)
    torch.manual_seed(42)
    T_total = 256
    x = torch.randn(1, T_total, 4096, dtype=dt)

    # Save input for GPU comparison
    debug_dir = "/home/hnchn/debug_tensors"
    os.makedirs(debug_dir, exist_ok=True)
    torch.save(x, os.path.join(debug_dir, "test_input.pt"))

    with torch.no_grad():
        # Hook to capture MoE input at each layer
        moe_inputs = {}
        def make_moe_hook(layer_idx):
            def hook(module, inp):
                moe_inputs[layer_idx] = inp[0].clone()
            return hook

        hf_hooks = []
        if hasattr(hf_model.model, "layers"):
            layers = hf_model.model.layers
        elif hasattr(hf_model.model, "model") and hasattr(hf_model.model.model, "layers"):
            layers = hf_model.model.model.layers
        else:
            layers = hf_model.layers
        for i in range(num_layers):
            h = layers[i].mlp.register_forward_pre_hook(make_moe_hook(i))
            hf_hooks.append(h)

        hf_out = hf_model(inputs_embeds=x, output_hidden_states=True)
        for h in hf_hooks:
            h.remove()

        # Save MoE inputs
        debug_dir = "/home/hnchn/debug_tensors"
        os.makedirs(debug_dir, exist_ok=True)
        for i, moe_inp in moe_inputs.items():
            torch.save(moe_inp, os.path.join(debug_dir, f"hf_moe_input_layer{i}.pt"))
            print(f"  HF MoE input layer{i}: max={moe_inp.float().abs().max():.6f}", flush=True)

        # hidden_states[0] = input (x), hidden_states[i+1] = after layer i
        ref_per_layer = []
        for i in range(num_layers):
            ref_per_layer.append(hf_out.hidden_states[i + 1])
    for i, r in enumerate(ref_per_layer):
        print(f"  HF layer{i} out: max={r.float().abs().max():.6f}", flush=True)
    del hf_model

    # Our sharded on Neuron
    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vllm_config = get_current_vllm_config()
        vllm_config.parallel_config.enable_expert_parallel = True

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = num_layers
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)

        layers = []
        for i in range(num_layers):
            layer = Qwen3_5MoeDecoderLayer(config, batch_size=1, layer_idx=i).to(dt).eval()
            _load_layer_weights_idx(layer, rank=rank, layer_idx=i)
            layers.append(layer)

        wrapped = ThreeLayerWrapper(layers, seq_len=T_total)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        # All ranks get full input (no SP for DeltaNet)
        executor.dispatch(x.squeeze(0).to(dt))
        outputs = executor.collect(timeout=1200)

        our_all = outputs[0]  # [num_layers, T, D]
        print(f"\n  === Per-layer comparison (Neuron vs CPU HF) ===", flush=True)
        max_diff = 0.0
        for i in range(num_layers):
            our_layer_i = our_all[i].unsqueeze(0).float()  # [1, 64, D]
            ref_layer_i = ref_per_layer[i].float()
            diff_i = (our_layer_i - ref_layer_i).abs()
            layer_max = diff_i.max().item()
            max_diff = max(max_diff, layer_max)
            print(f"  Layer {i}: diff max={layer_max:.6f} mean={diff_i.mean():.6f} rel_max={layer_max / ref_layer_i.abs().max():.4f}", flush=True)

        # Compare against GPU HF results (if available)
        print(f"\n  === Per-layer comparison (Neuron vs GPU HF) ===", flush=True)
        gpu_dumps_dir = "/home/hnchn/debug_tensors/gpu_dumps"
        for i in range(num_layers):
            gpu_path = os.path.join(gpu_dumps_dir, f"hf_gpu_layer{i}_out.pt")
            if os.path.exists(gpu_path):
                gpu_layer_i = torch.load(gpu_path).unsqueeze(0).float()
                our_layer_i = our_all[i].unsqueeze(0).float()
                if gpu_layer_i.shape != our_layer_i.shape:
                    print(f"  Layer {i}: shape mismatch GPU={list(gpu_layer_i.shape)} Neuron={list(our_layer_i.shape)} (re-run GPU)", flush=True)
                    continue
                diff_gpu = (our_layer_i - gpu_layer_i).abs()
                rel = diff_gpu.max() / gpu_layer_i.abs().max()
                print(f"  Layer {i}: Neuron vs GPU max={diff_gpu.max():.6f} mean={diff_gpu.mean():.6f} rel_max={rel:.4f}", flush=True)
            else:
                print(f"  Layer {i}: GPU file not found", flush=True)

        # Compare CPU HF vs GPU HF
        print(f"\n  === Per-layer comparison (CPU HF vs GPU HF) ===", flush=True)
        for i in range(num_layers):
            gpu_path = os.path.join(gpu_dumps_dir, f"hf_gpu_layer{i}_out.pt")
            if os.path.exists(gpu_path):
                gpu_layer_i = torch.load(gpu_path).unsqueeze(0).float()
                ref_layer_i = ref_per_layer[i].float()
                if gpu_layer_i.shape != ref_layer_i.shape:
                    print(f"  Layer {i}: shape mismatch GPU={list(gpu_layer_i.shape)} HF={list(ref_layer_i.shape)} (re-run GPU)", flush=True)
                    continue
                diff_cpu_gpu = (ref_layer_i - gpu_layer_i).abs()
                print(f"  Layer {i}: CPU vs GPU max={diff_cpu_gpu.max():.6f} mean={diff_cpu_gpu.mean():.6f}", flush=True)

        assert max_diff < 6.0, f"{num_layers}-layer diff too large: {max_diff:.6f}"
    finally:
        executor.shutdown()


class PreMoEWrapper(nn.Module):
    """Wraps DecoderLayer to return output before MoE (after DeltaNet + residual)."""
    def __init__(self, layer, seq_len=8):
        super().__init__()
        self.layer = layer
        self.seq_len = seq_len

    def forward(self, hidden_states):
        # DecoderLayer forward up to MoE
        residual = hidden_states
        hidden_states = self.layer.input_layernorm(hidden_states)
        hidden_states = self.layer.linear_attn(hidden_states, is_decode=False)
        hidden_states = residual + hidden_states
        return hidden_states


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_layer_pre_moe(world_size):
    """1 decoder layer up to MoE: HF vs Neuron."""
    dt = torch.bfloat16

    # HF reference — run only norm + linear_attn + residual
    print("\n  Loading HF model...", flush=True)
    hf_model = _get_hf_reference(dt)

    torch.manual_seed(42)
    x = torch.randn(1, 8, 4096, dtype=dt)

    print("  Running HF layer (pre-MoE)...", flush=True)
    with torch.no_grad():
        if hasattr(hf_model.model, "layers"):
            hf_layer = hf_model.model.layers[0]
        else:
            hf_layer = hf_model.model.model.layers[0]
        residual = x
        hf_hidden = hf_layer.input_layernorm(x)
        hf_hidden = hf_layer.linear_attn(hf_hidden, attention_mask=None)
        if isinstance(hf_hidden, tuple):
            hf_hidden = hf_hidden[0]
        ref_out = residual + hf_hidden
    print(f"  HF pre-MoE out: shape={list(ref_out.shape)} max={ref_out.float().abs().max():.6f} mean={ref_out.float().mean():.6f}", flush=True)
    del hf_model

    # Our sharded on Neuron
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
        _load_layer_weights(layer, rank=rank)
        wrapped = PreMoEWrapper(layer)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(x.squeeze(0).to(dt))
        outputs = executor.collect()

        our_out = outputs[0].unsqueeze(0)
        diff = (our_out.float() - ref_out.float()).abs()
        print(f"  Our pre-MoE out: shape={list(our_out.shape)} max={our_out.float().abs().max():.6f} mean={our_out.float().mean():.6f}", flush=True)
        print(f"  Diff:    max={diff.max():.6f} mean={diff.mean():.6f}", flush=True)
        assert diff.max() < 1.0, f"Layer pre-MoE diff too large: {diff.max():.6f}"
    finally:
        executor.shutdown()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])


class FourLayerWrapper(nn.Module):
    """Wraps Qwen3_5MoeModel (embed + 4 layers + norm) — same as model_bf16 forward."""
    def __init__(self, model, seq_len=8):
        super().__init__()
        self.model = model
        self.seq_len = seq_len
        self.block_size = 128

    def forward(self, input_ids):
        positions = torch.arange(self.seq_len, device=input_ids.device, dtype=torch.int32)
        rank = torch.tensor(dist.get_rank(), device=input_ids.device, dtype=torch.int32)

        # attn_metadata for full_attention layer (layer 3)
        attn_metadata = {
            "layers.3.self_attn": {
                "slot_mapping": positions.long(),
                "block_size": self.block_size,
                "block_table_tensor": torch.zeros(1, 1, dtype=torch.long, device=input_ids.device),
                "max_query_len": self.seq_len,
                "decode_token_threshold": 0,
                "cached_seq_len": 0,
                "kv_segment_size": None,
            }
        }

        # Inline Qwen3_5MoeModel.forward to capture per-layer outputs
        hidden_states = self.model.embed_tokens(input_ids, scatter_tokens=True, rank=rank)
        # After scatter, each rank has seq_len/world_size tokens
        # Positions must match the scattered tokens
        tokens_per_rank = self.seq_len // 64
        start = rank * tokens_per_rank
        positions = torch.arange(tokens_per_rank, device=input_ids.device, dtype=torch.int32) + start
        position_embeddings = self.model.rotary_emb(positions, device=hidden_states.device, dtype=hidden_states.dtype)

        # Run all 3 layers
        for decoder_layer in self.model.layers:
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=None,
                rank=rank,
                is_decode=False,
            )

        return hidden_states


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_4layers_neuron(world_size):
    """Full 4-layer model (embed + layers + norm) on Neuron vs HF."""
    dt = torch.bfloat16

    # HF reference (4 layers)
    print("\n  Loading HF model (4 layers)...", flush=True)
    config_hf = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if hasattr(config_hf, "text_config"):
        config_hf.text_config.num_hidden_layers = 4
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, config=config_hf, torch_dtype=dt, trust_remote_code=True,
    ).eval()

    # Use real tokenized input — generate exactly 4096 tokens (no padding)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    base_prompt = "I am gonna keep counting forever, 1 2 3 4 5 6 7 8 9 10. "
    # Repeat to get >= 4096 tokens then truncate
    long_prompt = base_prompt * 300
    input_ids = tokenizer(long_prompt, return_tensors="pt").input_ids[0][:4096]  # exactly 4096

    print(f"  Input tokens: {input_ids.shape[0]}", flush=True)

    with torch.no_grad():
        hf_out = hf_model(input_ids.unsqueeze(0), output_hidden_states=True)
        # Compare position_embeddings: compute cos for first 64 positions
        # HF's rotary emb is at model.model.rotary_emb or model.model.model.rotary_emb
        if hasattr(hf_model.model, "rotary_emb"):
            hf_rotary = hf_model.model.rotary_emb
        elif hasattr(hf_model.model, "model") and hasattr(hf_model.model.model, "rotary_emb"):
            hf_rotary = hf_model.model.model.rotary_emb
        else:
            hf_rotary = None
        # Just use first 64 positions for rank 0 comparison
        pos_ids = torch.arange(64, dtype=torch.long).unsqueeze(0)
        if hf_rotary is not None:
            hf_embed = hf_out.hidden_states[0]  # [1, 4096, 4096] bf16
            hf_cos, hf_sin = hf_rotary(hf_embed, pos_ids)
            ref_hidden = hf_cos[0, :64, :]  # [64, dim]
        else:
            ref_hidden = torch.zeros(64, 128)
    # Compare after 1 layer instead of RoPE
    # Save per-layer outputs for comparison
    ref_per_layer = []
    for layer_i in range(4):
        h = hf_out.hidden_states[layer_i + 1][0, :64, :]  # after layer i, first 64 tokens
        ref_per_layer.append(h)
        print(f"  HF layer{layer_i} out: max={h.float().abs().max():.6f}", flush=True)
    ref_hidden = ref_per_layer[-1]  # last layer for final comparison
    print(f"  HF hidden (final): shape={list(ref_hidden.shape)} max={ref_hidden.float().abs().max():.6f}", flush=True)
    del hf_model

    # Our model on Neuron
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeModel

    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vllm_config = get_current_vllm_config()
        vllm_config.parallel_config.enable_expert_parallel = True

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = 4
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        if rank == 0:
            print(f"  [config] rope_theta={config.rope_theta} partial_rotary_factor={config.partial_rotary_factor} mrope_section={config.mrope_section} head_dim={config.head_dim}", flush=True)

        model = Qwen3_5MoeModel(config, batch_size=1).to(dt).eval()

        # Load weights same as model_bf16's load_weights
        _load_model_weights(model, rank=rank)

        wrapped = FourLayerWrapper(model, seq_len=input_ids.shape[0])
        wrapped = wrapped.to("neuron:0")

        # # Bind KV cache on device
        # for layer in wrapped.model.layers:
        #     if layer.self_attn is not None:
        #         layer.self_attn.k_cache = torch.zeros(
        #             1, layer.self_attn.num_key_value_heads_per_rank, 128, config.head_dim,
        #             dtype=dt, device="neuron:0"
        #         )
        #         layer.self_attn.v_cache = torch.zeros(
        #             1, layer.self_attn.num_key_value_heads_per_rank, 128, config.head_dim,
        #             dtype=dt, device="neuron:0"
        #         )

        # # Compile each layer separately (like real model splits into subgraphs)
        # wrapped.model.embed_tokens = torch.compile(wrapped.model.embed_tokens, fullgraph=True, backend="vllm_neuron")
        # for i, layer in enumerate(wrapped.model.layers):
        #     wrapped.model.layers[i] = torch.compile(layer, fullgraph=True, backend="vllm_neuron")
        # wrapped.model.norm = torch.compile(wrapped.model.norm, fullgraph=True, backend="vllm_neuron")

        return torch.compile(wrapped, fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(input_ids)
        outputs = executor.collect(timeout=1200)

        our_hidden = outputs[0].float()
        ref = ref_hidden.float()
        min_d = min(our_hidden.shape[-1], ref.shape[-1])
        diff = (our_hidden[:, :min_d] - ref[:, :min_d]).abs()
        print(f"\n  === 4-layer comparison (first 64 tokens) ===", flush=True)
        print(f"  HF out: shape={list(ref_hidden.shape)} max={ref.abs().max():.6f}", flush=True)
        print(f"  Our out: shape={list(our_hidden.shape)} max={our_hidden.abs().max():.6f}", flush=True)
        print(f"  Diff:    max={diff.max():.6f} mean={diff.mean():.6f}", flush=True)
        max_pos = diff.max(dim=-1).values.argmax().item()
        print(f"  Max diff at token pos {max_pos}", flush=True)
        assert diff.max() < 5.0, f"4-layer diff too large: {diff.max():.6f}"
    finally:
        executor.shutdown()


def _load_model_weights(model, rank):
    """Load weights for Qwen3_5MoeModel using same approach as model_bf16."""
    index_path = os.path.join(MODEL_PATH, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    state_dict = {}

    # Embedding
    ckpt_key = "model.language_model.embed_tokens.weight"
    if ckpt_key in weight_map:
        filepath = os.path.join(MODEL_PATH, weight_map[ckpt_key])
        with safe_open(filepath, framework="pt", device="cpu") as f:
            slice_obj = f.get_slice(ckpt_key)
            loader = get_weight_loader(model.embed_tokens.weight)
            state_dict["embed_tokens.weight"] = loader.load([slice_obj], rank)

    # Final norm
    ckpt_key = "model.language_model.norm.weight"
    if ckpt_key in weight_map:
        filepath = os.path.join(MODEL_PATH, weight_map[ckpt_key])
        with safe_open(filepath, framework="pt", device="cpu") as f:
            slice_obj = f.get_slice(ckpt_key)
            loader = get_weight_loader(model.norm.weight)
            state_dict["norm.weight"] = loader.load([slice_obj], rank)

    # Per-layer weights
    for layer_idx in range(len(model.layers)):
        _load_layer_weights_into_dict(model.layers[layer_idx], rank, layer_idx, weight_map, state_dict, f"layers.{layer_idx}")

    model.load_state_dict(state_dict, strict=False, assign=True)


def _load_layer_weights_into_dict(layer, rank, layer_idx, weight_map, state_dict, prefix):
    """Load layer weights into state_dict with given prefix."""
    ckpt_prefix = f"model.language_model.layers.{layer_idx}"

    for param_name, param in layer.named_parameters():
        ckpt_key = f"{ckpt_prefix}.{param_name}"
        if ckpt_key not in weight_map:
            continue
        filepath = os.path.join(MODEL_PATH, weight_map[ckpt_key])
        with safe_open(filepath, framework="pt", device="cpu") as f:
            slice_obj = f.get_slice(ckpt_key)
            loader = get_weight_loader(param)
            state_dict[f"{prefix}.{param_name}"] = loader.load([slice_obj], rank)

    # MoE weights with different checkpoint naming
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
            state_dict[f"{prefix}.{our_name}"] = loader.load([slice_obj], rank)

    # Shared expert gate_up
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
                    state_dict[f"{prefix}.mlp.experts.shared_gate_up_proj_weight"] = loader.load(
                        [fg.get_slice(shared_gate_key), fu.get_slice(shared_up_key)], rank
                    )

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
                    state_dict[f"{prefix}.mlp.experts.shared_down_proj_weight"] = loader.load(
                        [f.get_slice(shared_down_key)], rank
                    )
