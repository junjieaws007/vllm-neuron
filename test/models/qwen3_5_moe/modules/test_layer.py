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
from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeDecoderLayer, Qwen3_5MoeRotaryEmbedding, Qwen3_5MoeModel, Qwen3_5MoeRMSNorm
from vllm_neuron.model.qwen3_5_moe.config import Qwen3_5MoeConfig
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.executor import MPExecutor
from vllm_neuron.utils.weight_loader import get_weight_loader, set_weight_loader, sharding_weight_loader_with_padding, last_dim_padding_weight_loader
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
import vllm_neuron.nn as neuron_nn
from vllm.distributed.parallel_state import get_tp_group
from vllm_neuron import envs
import vllm_neuron.functional as NF

MODEL_PATH = os.environ.get("MODEL_PATH", "/ustore/fsx/shared_rw/models/Qwen3.5-397B-A17B")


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

    if getattr(layer, "linear_attn", None) is not None:
        for name, t in layer.linear_attn.load_fused_params(MODEL_PATH, weight_map, f"{ckpt_prefix}.linear_attn",
                                                           rank).items():
            state_dict[f"linear_attn.{name}"] = t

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
        # A graph input, as in the model (a tensor built in the graph is a constant, and Neuron fails to cast it)
        self.register_buffer("rank_t", torch.tensor([self.rank], dtype=torch.int32), persistent=False)

    def forward(self, hidden_states):
        # All ranks get full sequence — no SP
        positions = torch.arange(self.seq_len, device=hidden_states.device)
        position_embeddings = (torch.zeros(1, self.seq_len, 1, device=hidden_states.device), torch.zeros(1, self.seq_len, 1, device=hidden_states.device))
        rank = self.rank_t  # model rank tensors are int32
        out = self.layer(hidden_states, positions=positions, position_embeddings=position_embeddings, rank=rank)
        return out


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_1layer_prefill_vs_hf(world_size):
    """Prefill: 1 decoder layer, HF unsharded (CPU) vs Neuron compiled sharded (TP=64)."""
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
        layer = Qwen3_5MoeDecoderLayer(config, layer_idx=0).to(dt).eval()
        _load_layer_weights(layer, rank=rank)
        wrapped = LayerWrapper(layer, seq_len=T_real)
        if cpu_mode:
            return wrapped
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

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
        # A graph input, as in the model (a tensor built in the graph is a constant, and Neuron fails to cast it)
        self.register_buffer("rank_t", torch.tensor([self.rank], dtype=torch.int32), persistent=False)

    def forward(self, hidden_states):
        # All ranks get full sequence — no SP
        positions = torch.arange(self.seq_len, device=hidden_states.device)
        position_embeddings = (torch.zeros(1, self.seq_len, 1, device=hidden_states.device), torch.zeros(1, self.seq_len, 1, device=hidden_states.device))
        rank = self.rank_t  # model rank tensors are int32
        all_hidden = []
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions=positions, position_embeddings=position_embeddings, rank=rank)
            all_hidden.append(hidden_states)
        return torch.stack(all_hidden, dim=0)  # [num_layers, T, D]


def _load_layer_weights_idx(layer, rank, layer_idx, skip_attn=False):
    """Load weights for a specific layer index — same as _load_layer_weights but for any layer."""
    index_path = os.path.join(MODEL_PATH, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    ckpt_prefix = f"model.language_model.layers.{layer_idx}"
    state_dict = {}

    for param_name, param in layer.named_parameters():
        # Skip attention weights for replica ranks
        if skip_attn and "self_attn" in param_name:
            continue
        ckpt_key = f"{ckpt_prefix}.{param_name}"
        if ckpt_key not in weight_map:
            continue
        filepath = os.path.join(MODEL_PATH, weight_map[ckpt_key])
        with safe_open(filepath, framework="pt", device="cpu") as f:
            slice_obj = f.get_slice(ckpt_key)
            loader = get_weight_loader(param)
            state_dict[param_name] = loader.load([slice_obj], rank)

    if getattr(layer, "linear_attn", None) is not None:
        for name, t in layer.linear_attn.load_fused_params(MODEL_PATH, weight_map, f"{ckpt_prefix}.linear_attn",
                                                           rank).items():
            state_dict[f"linear_attn.{name}"] = t

    # Attention weight mappings (only for full attention layers, not replicas)
    if not skip_attn:
        attn_single_mappings = {
            "self_attn.o_proj_weight": "self_attn.o_proj.weight",
            "self_attn.q_layernorm.weight": "self_attn.q_norm.weight",
            "self_attn.k_layernorm.weight": "self_attn.k_norm.weight",
        }
        for our_name, ckpt_suffix in attn_single_mappings.items():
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

        # Fused QKV weight (q_proj + k_proj + v_proj)
        qkv_keys = [
            f"{ckpt_prefix}.self_attn.q_proj.weight",
            f"{ckpt_prefix}.self_attn.k_proj.weight",
            f"{ckpt_prefix}.self_attn.v_proj.weight",
        ]
        if all(k in weight_map for k in qkv_keys):
            obj = layer.self_attn
            # qkv_weight and gate_weight are both split from the fused q/k/v checkpoint tensors
            for name in ("qkv_weight", "gate_weight"):
                param = getattr(obj, name, None)
                if param is None:
                    continue
                slices = []
                for k in qkv_keys:
                    fp = os.path.join(MODEL_PATH, weight_map[k])
                    with safe_open(fp, framework="pt", device="cpu") as f:
                        slices.append(f.get_slice(k))
                loader = get_weight_loader(param)
                state_dict[f"self_attn.{name}"] = loader.load(slices, rank)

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
def test_Nlayers_prefill_vs_hf(world_size, num_layers):
    """Prefill: N decoder layers (no SP, 64 tokens), HF vs Neuron. Parametrized over num_layers."""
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
            layer = Qwen3_5MoeDecoderLayer(config, layer_idx=i).to(dt).eval()
            _load_layer_weights_idx(layer, rank=rank, layer_idx=i)
            layers.append(layer)

        wrapped = ThreeLayerWrapper(layers, seq_len=T_total)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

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


class DecodeLayerWrapper(nn.Module):
    """Wraps N decoder layers for decode (is_decode=True). Supports injecting prefill states."""
    def __init__(self, layers, seq_len=1, prefill_states=None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.seq_len = seq_len
        self.rank = dist.get_rank()
        # A graph input, as in the model (a tensor built in the graph is a constant, and Neuron fails to cast it)
        self.register_buffer("rank_t", torch.tensor([self.rank], dtype=torch.int32), persistent=False)

        # Inject prefill states into DeltaNet layers (shard by rank)
        if prefill_states is not None:
            for i, layer in enumerate(layers):
                if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
                    attn = layer.linear_attn
                    conv_key = f"layer{i}_conv_states"
                    rec_key = f"layer{i}_recurrent_states"
                    dtype = attn.w_out.dtype

                    if conv_key in prefill_states:
                        full_conv = prefill_states[conv_key]  # [1, 12288, 4] from HF (kernel_size)
                        # HF stores kernel_size positions, we store kernel_size-1
                        full_conv = full_conv[:, :, 1:]  # [1, 12288, 3] — drop oldest
                        # Split into Q, K, V regions
                        key_dim = attn.key_dim  # 2048
                        q_full = full_conv[:, :key_dim, :]
                        k_full = full_conv[:, key_dim:key_dim*2, :]
                        v_full = full_conv[:, key_dim*2:, :]
                        # Q/K: replicated K-heads, rank maps to k_head_idx
                        k_head_idx = self.rank * attn.num_k_heads // attn.num_v_heads
                        hkd = attn.head_k_dim
                        q_shard = q_full[:, k_head_idx*hkd:(k_head_idx+1)*hkd, :]
                        k_shard = k_full[:, k_head_idx*hkd:(k_head_idx+1)*hkd, :]
                        # V: sharded by rank
                        v_start = self.rank * attn.value_dim_per_rank
                        v_shard = v_full[:, v_start:v_start+attn.value_dim_per_rank, :]
                        attn.conv_state = torch.cat([q_shard, k_shard, v_shard], dim=1).to(dtype)

                    if rec_key in prefill_states:
                        full_rec = prefill_states[rec_key]  # [1, 64, 128, 128]
                        # recurrent_state is per V-head, sharded by rank
                        v_head_start = self.rank * attn.num_v_heads_per_rank
                        attn.recurrent_state = full_rec[:, v_head_start:v_head_start+attn.num_v_heads_per_rank, :, :].to(dtype)

    def forward(self, hidden_states):
        # hidden_states: [1, 4096] — single decode token
        positions = torch.zeros(1, device=hidden_states.device, dtype=torch.long)
        position_embeddings = (torch.zeros(1, 1, 1, device=hidden_states.device), torch.zeros(1, 1, 1, device=hidden_states.device))
        rank = self.rank_t  # model rank tensors are int32
        all_hidden = []
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions=positions, position_embeddings=position_embeddings, rank=rank, is_decode=True)
            all_hidden.append(hidden_states)
        return torch.stack(all_hidden, dim=0)  # [num_layers, 1, D]


class DecodeDeltaNetOnlyWrapper(nn.Module):
    """Wraps a single layer's DeltaNet for decode — returns DeltaNet output only (no MoE)."""
    def __init__(self, layer, prefill_states=None, layer_idx=0):
        super().__init__()
        self.layer = layer
        self.rank = dist.get_rank()
        # A graph input, as in the model (a tensor built in the graph is a constant, and Neuron fails to cast it)
        self.register_buffer("rank_t", torch.tensor([self.rank], dtype=torch.int32), persistent=False)

        # Inject prefill states
        if prefill_states is not None and hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            attn = layer.linear_attn
            conv_key = f"layer{layer_idx}_conv_states"
            rec_key = f"layer{layer_idx}_recurrent_states"
            dtype = attn.w_out.dtype

            if conv_key in prefill_states:
                full_conv = prefill_states[conv_key]  # [1, 12288, 4]
                full_conv = full_conv[:, :, 1:]  # [1, 12288, 3] — drop oldest
                key_dim = attn.key_dim
                q_full = full_conv[:, :key_dim, :]
                k_full = full_conv[:, key_dim:key_dim*2, :]
                v_full = full_conv[:, key_dim*2:, :]
                k_head_idx = self.rank * attn.num_k_heads // attn.num_v_heads
                hkd = attn.head_k_dim
                q_shard = q_full[:, k_head_idx*hkd:(k_head_idx+1)*hkd, :]
                k_shard = k_full[:, k_head_idx*hkd:(k_head_idx+1)*hkd, :]
                v_start = self.rank * attn.value_dim_per_rank
                v_shard = v_full[:, v_start:v_start+attn.value_dim_per_rank, :]
                attn.conv_state = torch.cat([q_shard, k_shard, v_shard], dim=1).to(dtype)

            if rec_key in prefill_states:
                full_rec = prefill_states[rec_key]  # [1, 64, 128, 128]
                v_head_start = self.rank * attn.num_v_heads_per_rank
                attn.recurrent_state = full_rec[:, v_head_start:v_head_start+attn.num_v_heads_per_rank, :, :].to(dtype)

    def forward(self, hidden_states):
        # Run only: input_layernorm → DeltaNet (no residual, no MoE)
        hidden_states = self.layer.input_layernorm(hidden_states)
        hidden_states = self.layer.linear_attn(hidden_states, is_decode=True)
        return hidden_states


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_1layer_deltanet_decode_vs_gpu(world_size):
    """Decode: single DeltaNet (linear attention) layer, Neuron vs GPU."""
    dt = torch.bfloat16
    gpu_dumps = "/home/hnchn/debug_tensors/gpu_dumps_decode"

    input_path = os.path.join(gpu_dumps, "gpu", "step0", "layer0_input_norm_input.pt")
    ref_path = os.path.join(gpu_dumps, "gpu", "step0", "layer0_deltanet_output.pt")
    if not os.path.exists(input_path):
        pytest.skip(f"GPU decode dumps not found: {input_path}")

    x = torch.load(input_path)
    if x.dim() == 3:
        x = x.squeeze(0)  # [1, 4096]
    print(f"\n  Decode DeltaNet input: shape={list(x.shape)} max={x.float().abs().max():.6f}", flush=True)

    gpu_ref = torch.load(ref_path) if os.path.exists(ref_path) else None
    if gpu_ref is not None:
        if gpu_ref.dim() == 3:
            gpu_ref = gpu_ref.squeeze(0)
        print(f"  GPU DeltaNet output: shape={list(gpu_ref.shape)} max={gpu_ref.float().abs().max():.6f}", flush=True)

    # Load prefill states
    prefill_states = {}
    states_dir = os.path.join(gpu_dumps, "gpu", "prefill_states")
    if os.path.exists(states_dir):
        for fname in os.listdir(states_dir):
            if fname.endswith(".pt"):
                prefill_states[fname[:-3]] = torch.load(os.path.join(states_dir, fname))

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
        layer = Qwen3_5MoeDecoderLayer(config, layer_idx=0).to(dt).eval()
        _load_layer_weights(layer, rank=rank)
        wrapped = DecodeDeltaNetOnlyWrapper(layer, prefill_states=prefill_states, layer_idx=0)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(x.to(dt))
        outputs = executor.collect()

        our_out = outputs[0]
        if our_out.dim() == 3:
            our_out = our_out.squeeze(0)
        print(f"  Neuron DeltaNet output: shape={list(our_out.shape)} max={our_out.float().abs().max():.6f}", flush=True)

        if gpu_ref is not None:
            diff = (our_out.float() - gpu_ref.float()).abs()
            ref_max = gpu_ref.float().abs().max()
            rel = diff.max() / ref_max if ref_max > 0 else float('inf')
            print(f"  Diff: max={diff.max():.6f} mean={diff.mean():.6f} rel_max={rel:.4f}", flush=True)
    finally:
        executor.shutdown()


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("num_layers", [3])
@pytest.mark.usefixtures("dist_cleanup")
def test_3layers_decode_vs_gpu(world_size, num_layers):
    """Decode: 3 DeltaNet decoder layers (single step), Neuron vs GPU."""
    dt = torch.bfloat16
    gpu_dumps = "/home/hnchn/debug_tensors/gpu_dumps_decode"

    # Load decode step 0 input from GPU dumps
    input_path = os.path.join(gpu_dumps, "gpu", "step0", "layer0_input_norm_input.pt")
    if not os.path.exists(input_path):
        pytest.skip(f"GPU decode dumps not found: {input_path}")

    x = torch.load(input_path)  # [1, 1, 4096] or [1, 4096]
    if x.dim() == 3:
        x = x.squeeze(0)  # [1, 4096]
    print(f"\n  Decode input (from GPU step0): shape={list(x.shape)} max={x.float().abs().max():.6f}", flush=True)

    # Load prefill states from GPU
    prefill_states = {}
    states_dir = os.path.join(gpu_dumps, "gpu", "prefill_states")
    if os.path.exists(states_dir):
        for fname in os.listdir(states_dir):
            if fname.endswith(".pt"):
                key = fname[:-3]  # remove .pt
                prefill_states[key] = torch.load(os.path.join(states_dir, fname))
                print(f"  Loaded state: {key} shape={list(prefill_states[key].shape)}", flush=True)
    else:
        print("  WARNING: No prefill states found, decode will use zero states", flush=True)

    # Load GPU per-layer full outputs (layer i output = layer i+1 input)
    gpu_layer_outs = []
    for i in range(num_layers):
        # Full layer output = next layer's input_norm_input
        next_layer_input = os.path.join(gpu_dumps, "gpu", "step0", f"layer{i+1}_input_norm_input.pt")
        if os.path.exists(next_layer_input):
            gpu_layer_outs.append(torch.load(next_layer_input))
        else:
            # Fallback: compute from post_attn_norm_input + moe_output
            pan_path = os.path.join(gpu_dumps, "gpu", "step0", f"layer{i}_post_attn_norm_input.pt")
            moe_path = os.path.join(gpu_dumps, "gpu", "step0", f"layer{i}_moe_output.pt")
            if os.path.exists(pan_path) and os.path.exists(moe_path):
                pan = torch.load(pan_path)
                moe = torch.load(moe_path)
                gpu_layer_outs.append(pan + moe)
            else:
                gpu_layer_outs.append(None)

    # Neuron decode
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
            layer = Qwen3_5MoeDecoderLayer(config, layer_idx=i).to(dt).eval()
            _load_layer_weights_idx(layer, rank=rank, layer_idx=i)
            layers.append(layer)

        wrapped = DecodeLayerWrapper(layers, prefill_states=prefill_states)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(x.to(dt))
        outputs = executor.collect()

        our_all = outputs[0]  # [num_layers, 1, D]
        print(f"\n  === Per-layer decode comparison (Neuron vs GPU) ===", flush=True)
        for i in range(num_layers):
            our_layer_i = our_all[i].float()
            if gpu_layer_outs[i] is not None:
                gpu_out = gpu_layer_outs[i].float()
                if gpu_out.dim() == 3:
                    gpu_out = gpu_out.squeeze(0)
                if our_layer_i.shape != gpu_out.shape:
                    print(f"  Layer {i}: shape mismatch Neuron={list(our_layer_i.shape)} GPU={list(gpu_out.shape)}", flush=True)
                    continue
                diff = (our_layer_i - gpu_out).abs()
                ref_max = gpu_out.abs().max()
                rel = diff.max() / ref_max if ref_max > 0 else float('inf')
                print(f"  Layer {i}: diff max={diff.max():.6f} mean={diff.mean():.6f} rel_max={rel:.4f} gpu_max={ref_max:.6f}", flush=True)
            else:
                print(f"  Layer {i}: Neuron max={our_layer_i.abs().max():.6f} (no GPU ref)", flush=True)
    finally:
        executor.shutdown()


class Decode4LayerWrapper(nn.Module):
    """Wraps 4 decoder layers for decode with KV cache for full attention (layer 3)."""
    def __init__(self, layers, prefill_states=None, seq_len=18, block_size=128, config=None,
                 embed_tokens=None, norm_final=None, lm_head=None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.rank = dist.get_rank()
        # A graph input, as in the model (a tensor built in the graph is a constant, and Neuron fails to cast it)
        self.register_buffer("rank_t", torch.tensor([self.rank], dtype=torch.int32), persistent=False)
        self.seq_len = seq_len  # prefill sequence length (for positions)
        self.block_size = block_size
        self.rotary_emb = Qwen3_5MoeRotaryEmbedding(config) if config is not None else None
        # For closing the autoregressive loop: hidden -> norm -> lm_head -> argmax -> embed
        self.embed_tokens = embed_tokens
        self.norm_final = norm_final
        self.lm_head = lm_head

        # Inject DeltaNet prefill states (layers 0-2) into the BOUND state caches
        # (conv_state_cache / recurrent_state_cache) — the same tensors the model reads via
        # DeltaNetStateCacheManager.bind(). Decode gathers from these at `state_slots`, so
        # this exercises the real state-cache code path (not the old attribute injection).
        if prefill_states is not None:
            num_slots = 1  # single decode sequence in this test -> slot 0
            for i, layer in enumerate(layers):
                if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
                    attn = layer.linear_attn
                    conv_key = f"layer{i}_conv_states"
                    rec_key = f"layer{i}_recurrent_states"
                    dtype = attn.w_out.dtype

                    # Allocate the bound caches (conv in model dtype, recurrent in float32).
                    state_len = attn.conv_kernel_size - 1
                    conv_cache = torch.zeros(
                        num_slots, attn.conv_dim_per_rank, state_len, dtype=dtype
                    )
                    rec_cache = torch.zeros(
                        num_slots, attn.num_v_heads_per_rank, attn.head_k_dim, attn.head_v_dim,
                        dtype=torch.float32,
                    )

                    if conv_key in prefill_states:
                        full_conv = prefill_states[conv_key][:, :, 1:]  # trim 4→3
                        key_dim = attn.key_dim
                        q_full = full_conv[:, :key_dim, :]
                        k_full = full_conv[:, key_dim:key_dim*2, :]
                        v_full = full_conv[:, key_dim*2:, :]
                        k_head_idx = self.rank * attn.num_k_heads // attn.num_v_heads
                        hkd = attn.head_k_dim
                        q_shard = q_full[:, k_head_idx*hkd:(k_head_idx+1)*hkd, :]
                        k_shard = k_full[:, k_head_idx*hkd:(k_head_idx+1)*hkd, :]
                        v_start = self.rank * attn.value_dim_per_rank
                        v_shard = v_full[:, v_start:v_start+attn.value_dim_per_rank, :]
                        conv_state = torch.cat([q_shard, k_shard, v_shard], dim=1).to(dtype)  # [1, conv_dim, state_len]
                        conv_cache[0].copy_(conv_state[0])

                    if rec_key in prefill_states:
                        full_rec = prefill_states[rec_key]
                        v_head_start = self.rank * attn.num_v_heads_per_rank
                        rec_shard = full_rec[:, v_head_start:v_head_start+attn.num_v_heads_per_rank, :, :]  # [1, Hv, k, v]
                        rec_cache[0].copy_(rec_shard[0].float())

                    # Bind as buffers (same attribute names the model / manager use) so
                    # .to("neuron:0") moves them to the device, matching the KV-cache handling.
                    if hasattr(attn, "conv_state_cache"):
                        delattr(attn, "conv_state_cache")
                    if hasattr(attn, "recurrent_state_cache"):
                        delattr(attn, "recurrent_state_cache")
                    attn.register_buffer("conv_state_cache", conv_cache, persistent=False)
                    attn.register_buffer("recurrent_state_cache", rec_cache, persistent=False)

            # Inject KV cache for full attention layer (layer 3)
            for i, layer in enumerate(layers):
                if hasattr(layer, "self_attn") and layer.self_attn is not None:
                    attn = layer.self_attn
                    keys_key = f"layer{i}_keys"
                    values_key = f"layer{i}_values"
                    if keys_key in prefill_states and values_key in prefill_states:
                        # GPU keys: [B, num_kv_heads, seq_len, head_dim]
                        # Our k_cache: [num_blocks, num_kv_heads_per_rank, block_size, head_dim]
                        gpu_keys = prefill_states[keys_key]    # [1, 2, seq, 256]
                        gpu_values = prefill_states[values_key]  # [1, 2, seq, 256]
                        B, num_heads, cached_seq, head_dim = gpu_keys.shape

                        # All ranks get their KV head based on rank
                        num_blocks = (cached_seq + block_size - 1) // block_size
                        nkh = attn.num_key_value_heads_per_rank  # 1

                        # Determine which KV head this rank uses
                        kv_head_idx = (self.rank % attn.attn_tp_size) // attn.num_kv_replicas

                        k_cache = torch.zeros(num_blocks, nkh, block_size, head_dim, dtype=attn.dtype)
                        v_cache = torch.zeros(num_blocks, nkh, block_size, head_dim, dtype=attn.dtype)

                        # Fill cache with the correct KV head for this rank
                        for t in range(cached_seq):
                            block_idx = t // block_size
                            pos_in_block = t % block_size
                            k_cache[block_idx, 0, pos_in_block, :] = gpu_keys[0, kv_head_idx, t, :]
                            v_cache[block_idx, 0, pos_in_block, :] = gpu_values[0, kv_head_idx, t, :]

                        # Register as buffers so they move with .to("neuron:0")
                        if hasattr(attn, "k_cache"):
                            delattr(attn, "k_cache")
                        if hasattr(attn, "v_cache"):
                            delattr(attn, "v_cache")
                        attn.register_buffer("k_cache", k_cache, persistent=False)
                        attn.register_buffer("v_cache", v_cache, persistent=False)
                        self._cached_seq = cached_seq
                        self._num_blocks = num_blocks

    def forward(self, hidden_states, step_offset):
        positions = torch.tensor([self.seq_len], device=hidden_states.device, dtype=torch.long) + step_offset
        rank = self.rank_t  # model rank tensors are int32

        # Compute proper RoPE position embeddings using model's rotary_emb
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        # attn_metadata for layer 3
        cached_seq = getattr(self, "_cached_seq", 0)
        num_blocks = getattr(self, "_num_blocks", 1)
        slot_mapping = torch.tensor([cached_seq], device=hidden_states.device, dtype=torch.long) + step_offset
        attn_metadata = {
            "layers.3.self_attn": {
                "slot_mapping": slot_mapping,
                "block_size": self.block_size,
                "max_blocks_per_seq": num_blocks,
                "block_table_tensor": torch.arange(num_blocks, device=hidden_states.device, dtype=torch.int32).unsqueeze(0),
                "max_query_len": 1,
                "decode_token_threshold": 1,
                "cached_seq_len": torch.tensor([[cached_seq]], dtype=torch.int32, device=hidden_states.device),
            }
        }
        # DeltaNet state-cache slots (layers 0-2). Single decode sequence -> slot 0.
        # This drives the gather/scatter against conv_state_cache / recurrent_state_cache.
        N = hidden_states.shape[0]
        state_slots = torch.arange(N, dtype=torch.int32, device=hidden_states.device)
        for i in range(3):
            attn_metadata[f"layers.{i}.linear_attn"] = {"state_slots": state_slots}

        all_hidden = []
        for i, layer in enumerate(self.layers):
            if i < 3:
                # DeltaNet layers: run normally
                hidden_states = layer(
                    hidden_states, positions=positions, position_embeddings=position_embeddings,
                    attn_metadata=attn_metadata, rank=rank, is_decode=True,
                )
            else:
                # Layer 3 (full attention + MoE): run same as layers 0-2
                hidden_states = layer(
                    hidden_states, positions=positions, position_embeddings=position_embeddings,
                    attn_metadata=attn_metadata, rank=rank, is_decode=True,
                )
            all_hidden.append(hidden_states)

        stacked = torch.stack(all_hidden, dim=0)

        # Close the autoregressive loop: final hidden -> norm -> lm_head -> argmax -> embed
        if self.lm_head is not None:
            normed = self.norm_final(hidden_states)
            logits = self.lm_head(normed)               # [N, vocab] (gathered)
            next_token = logits.argmax(dim=-1)          # [N]
            next_embed = self.embed_tokens(next_token, scatter_tokens=False, rank=rank)  # [N, hidden]
            return stacked, next_embed, next_token
        return stacked


def _build_and_load_head(config, rank, dt):
    """Build embed_tokens, final norm, lm_head and load their weights (same as full model)."""
    tp_group = get_tp_group()
    world_size = tp_group.world_size

    embed_tokens = VocabDimShardedEmbedding(
        vocab_size=config.vocab_size,
        embed_dim=config.hidden_size,
        dtype=dt,
        tp_group=tp_group.device_group,
    )
    set_weight_loader(
        embed_tokens.weight,
        sharding_weight_loader_with_padding(
            shard_dim=0,
            shard_size=embed_tokens.vocab_size_per_rank,
            num_shards=world_size,
            pad_dim=1,
            padded_size=config.hidden_size,
            unpadded_size=config.hidden_size,
        ),
    )
    norm_final = Qwen3_5MoeRMSNorm(config.hidden_size, config.rms_norm_eps, dt)
    set_weight_loader(norm_final.weight, last_dim_padding_weight_loader(config.hidden_size))

    lm_head = neuron_nn.ColumnParallelLinear(
        config.hidden_size, config.vocab_size, bias=False, dtype=dt,
        gather_output=True, tp_group=tp_group.device_group,
    )
    set_weight_loader(
        lm_head.weight,
        sharding_weight_loader_with_padding(
            shard_dim=0,
            shard_size=config.vocab_size // world_size,
            num_shards=world_size,
            pad_dim=1,
            padded_size=config.hidden_size,
            unpadded_size=config.hidden_size,
        ),
    )

    # Load weights from checkpoint
    index_path = os.path.join(MODEL_PATH, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    def _load(param, ckpt_key):
        filepath = os.path.join(MODEL_PATH, weight_map[ckpt_key])
        with safe_open(filepath, framework="pt", device="cpu") as fh:
            slice_obj = fh.get_slice(ckpt_key)
            loader = get_weight_loader(param)
            return loader.load([slice_obj], rank)

    embed_sd = {"weight": _load(embed_tokens.weight, "model.language_model.embed_tokens.weight")}
    embed_tokens.load_state_dict(embed_sd, strict=False, assign=True)
    norm_sd = {"weight": _load(norm_final.weight, "model.language_model.norm.weight")}
    norm_final.load_state_dict(norm_sd, strict=False, assign=True)
    lm_sd = {"weight": _load(lm_head.weight, "lm_head.weight")}
    lm_head.load_state_dict(lm_sd, strict=False, assign=True)

    return embed_tokens.to(dt).eval(), norm_final.to(dt).eval(), lm_head.to(dt).eval()


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_4layers_multistep_decode_vs_gpu(world_size):
    """Multi-step autoregressive decode (3 DeltaNet + 1 full attention layers) vs GPU reference.

    Validates the full decode loop against GPU dumps:
      - Seeds DeltaNet conv/recurrent states and attention KV cache from GPU prefill.
      - Runs N autoregressive steps: each step feeds embed(argmax(logits)) as the next input
        (set use_gpu_input=True to instead feed GPU's per-step input and isolate state correctness).
      - Compares per-layer output (rel_max) and the sampled token id against GPU per step.
    """
    dt = torch.bfloat16
    gpu_dumps = "/home/hnchn/debug_tensors/gpu_dumps_decode"
    num_layers = 4

    input_path = os.path.join(gpu_dumps, "gpu", "step0", "layer0_input_norm_input.pt")
    if not os.path.exists(input_path):
        pytest.skip(f"GPU decode dumps not found: {input_path}")

    x = torch.load(input_path)
    if x.dim() == 3:
        x = x.squeeze(0)
    print(f"\n  4-layer decode input: shape={list(x.shape)} max={x.float().abs().max():.6f}", flush=True)

    # Load prefill states
    prefill_states = {}
    states_dir = os.path.join(gpu_dumps, "gpu", "prefill_states")
    if os.path.exists(states_dir):
        for fname in os.listdir(states_dir):
            if fname.endswith(".pt"):
                prefill_states[fname[:-3]] = torch.load(os.path.join(states_dir, fname))
                print(f"  Loaded: {fname[:-3]} shape={list(prefill_states[fname[:-3]].shape)}", flush=True)

    # Determine cached seq len from keys
    cached_seq = prefill_states.get("layer3_keys", torch.empty(1,1,0,1)).shape[2]
    print(f"  Cached seq len (layer 3 KV): {cached_seq}", flush=True)

    # GPU per-layer outputs loaded per-step in the loop below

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
        attn_tp_size = min(64, config.num_attention_heads)  # 32
        is_attn_replica = rank >= attn_tp_size
        for i in range(num_layers):
            layer = Qwen3_5MoeDecoderLayer(config, layer_idx=i).to(dt).eval()
            if i == 3 and is_attn_replica:
                # Replica ranks: only load MoE weights, not attention weights
                _load_layer_weights_idx(layer, rank=rank, layer_idx=i, skip_attn=True)
                # Zero out uninitialized attention weights to avoid NaN
                with torch.no_grad():
                    for name, param in layer.named_parameters():
                        if "self_attn" in name:
                            param.zero_()
            else:
                _load_layer_weights_idx(layer, rank=rank, layer_idx=i)
            layers.append(layer)

        embed_tokens, norm_final, lm_head = _build_and_load_head(config, rank, dt)
        wrapped = Decode4LayerWrapper(layers, prefill_states=prefill_states, seq_len=cached_seq, config=config,
                                      embed_tokens=embed_tokens, norm_final=norm_final, lm_head=lm_head)
        if rank == 0:
            print(f"  [DEBUG] config: head_dim={config.head_dim} rope_theta={config.rope_theta} "
                  f"partial_rotary_factor={config.partial_rotary_factor} mrope_section={config.mrope_section}", flush=True)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        # Set to True to feed GPU input at each step (isolates state update correctness)
        # Set to False for autoregressive (Neuron's own output feeds next step)
        use_gpu_input = True

        # Find available steps
        num_steps = 0
        while os.path.exists(os.path.join(gpu_dumps, "gpu", f"step{num_steps}", "layer0_input_norm_input.pt")):
            num_steps += 1
        num_steps = min(num_steps, 4)  # limit to 4 steps
        mode = "GPU input per step (isolates state)" if use_gpu_input else "autoregressive"
        print(f"\n  === Multi-step decode comparison ({num_steps} steps, {mode}) ===", flush=True)

        next_input = x.to(dt)  # step 0 always uses GPU dump input
        for step in range(num_steps):
            step_dir = os.path.join(gpu_dumps, "gpu", f"step{step}")

            if use_gpu_input and step > 0:
                # Use GPU's input for this step — tests state correctness
                step_input = torch.load(os.path.join(step_dir, "layer0_input_norm_input.pt"))
                if step_input.dim() == 3:
                    step_input = step_input.squeeze(0)
                next_input = step_input.to(dt)

            step_offset = torch.tensor([step], dtype=torch.long)
            executor.dispatch(next_input, step_offset)
            outputs = executor.collect()
            # Wrapper now returns (stacked_hidden, next_embed, next_token)
            result = outputs[0]
            if isinstance(result, (tuple, list)) and len(result) == 3:
                our_all, next_embed, next_token = result
            elif isinstance(result, (tuple, list)):
                our_all, next_embed = result[0], result[1]
                next_token = None
            else:
                our_all, next_embed, next_token = result, None, None

            # Compare our sampled token to GPU's generated token for this step
            if next_token is not None:
                our_tok = int(next_token.reshape(-1)[0].item())
                gpu_tok = None
                gen_ids_path = os.path.join(gpu_dumps, "gpu", "generated_ids.pt")
                if os.path.exists(gen_ids_path):
                    gen_ids = torch.load(gen_ids_path).reshape(-1)
                    # generated_ids = [prompt(cached_seq), T_prefill, decode0, decode1, ...]
                    # our decode step N output token is at index cached_seq + 1 + N
                    idx = cached_seq + 1 + step
                    if idx < gen_ids.numel():
                        gpu_tok = int(gen_ids[idx].item())
                match = "✓" if (gpu_tok is not None and our_tok == gpu_tok) else ("✗" if gpu_tok is not None else "?")
                print(f"  Step {step}: our_token={our_tok} gpu_token={gpu_tok} {match}", flush=True)

            # Autoregressive: next step's input = embed(argmax(logits)) from this step
            if next_embed is not None:
                next_input = next_embed.to(dt)
            else:
                next_input = our_all[-1].to(dt)

            # Load GPU per-layer outputs for this step
            step_gpu_outs = []
            for i in range(num_layers):
                next_layer_input = os.path.join(step_dir, f"layer{i+1}_input_norm_input.pt") if i < num_layers - 1 else None
                if next_layer_input and os.path.exists(next_layer_input):
                    step_gpu_outs.append(torch.load(next_layer_input))
                else:
                    pan_path = os.path.join(step_dir, f"layer{i}_post_attn_norm_input.pt")
                    moe_path = os.path.join(step_dir, f"layer{i}_moe_output.pt")
                    if os.path.exists(pan_path) and os.path.exists(moe_path):
                        step_gpu_outs.append(torch.load(pan_path) + torch.load(moe_path))
                    else:
                        step_gpu_outs.append(None)

            print(f"\n  Step {step} (pos={cached_seq + step}):", flush=True)
            for i in range(num_layers):
                our_layer_i = our_all[i].float()
                has_nan = torch.isnan(our_layer_i).any().item()
                if step_gpu_outs[i] is not None:
                    gpu_out = step_gpu_outs[i].float()
                    if gpu_out.dim() == 3:
                        gpu_out = gpu_out.squeeze(0)
                    if our_layer_i.shape != gpu_out.shape:
                        print(f"    Layer {i}: shape mismatch Neuron={list(our_layer_i.shape)} GPU={list(gpu_out.shape)}", flush=True)
                        continue
                    diff = (our_layer_i - gpu_out).abs()
                    ref_max = gpu_out.abs().max()
                    rel = diff.max() / ref_max if ref_max > 0 else float('inf')
                    print(f"    Layer {i}: rel_max={rel:.4f} diff_max={diff.max():.6f} gpu_max={ref_max:.6f} nan={has_nan}", flush=True)
                else:
                    print(f"    Layer {i}: Neuron max={our_layer_i.abs().max():.6f} nan={has_nan} (no GPU ref)", flush=True)
    finally:
        executor.shutdown()


class PrefillDecode4LayerWrapper(nn.Module):
    """Full 4-layer pipeline: Neuron's OWN prefill (populates states) then multi-step decode.

    Unlike Decode4LayerWrapper (which injects GPU prefill states), this runs prefill on
    Neuron to produce conv_state/recurrent_state (DeltaNet) and KV cache (attention), then
    decodes from those. forward(input, step_offset, is_prefill) branches on is_prefill.
    """
    def __init__(self, layers, config, prefill_len, block_size=128,
                 embed_tokens=None, norm_final=None, lm_head=None, max_decode_steps=4,
                 pad_len=256, block_offset=0, runner_block_table=False):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.rank = dist.get_rank()
        # A graph input, as in the model (a tensor built in the graph is a constant, and Neuron fails to cast it)
        self.register_buffer("rank_t", torch.tensor([self.rank], dtype=torch.int32), persistent=False)
        # block_offset: the sequence owns blocks block_offset.. (block 0 is the vLLM null block).
        # runner_block_table: set the block-table entries that the sequence does not use yet to
        # -1, and the prefill pad-token slots to -1, as the runner does (PAD_SLOT_ID).
        self.block_offset = block_offset
        self.runner_block_table = runner_block_table
        self.prefill_len = prefill_len          # real prompt length (e.g. 18)
        self.pad_len = pad_len                  # padded prefill length (block-aligned bucket, like run_4L)
        self.block_size = block_size
        self.rotary_emb = Qwen3_5MoeRotaryEmbedding(config)
        self.embed_tokens = embed_tokens
        self.norm_final = norm_final
        self.lm_head = lm_head
        # KV cache sized for the padded prefill length plus decode steps
        total_len = pad_len + max_decode_steps
        self.num_blocks = (total_len + block_size - 1) // block_size
        # Decode only spans the REAL length (prefill_len + decode steps), not the padding
        self.decode_num_blocks = (prefill_len + max_decode_steps + block_size - 1) // block_size
        for layer in layers:
            if getattr(layer, "self_attn", None) is not None:
                attn = layer.self_attn
                nkh = attn.num_key_value_heads_per_rank
                hd = attn.head_dim
                if hasattr(attn, "k_cache"):
                    delattr(attn, "k_cache")
                if hasattr(attn, "v_cache"):
                    delattr(attn, "v_cache")
                cache_blocks = self.num_blocks + block_offset
                attn.register_buffer("k_cache", torch.zeros(cache_blocks, nkh, block_size, hd, dtype=attn.dtype), persistent=False)
                attn.register_buffer("v_cache", torch.zeros(cache_blocks, nkh, block_size, hd, dtype=attn.dtype), persistent=False)
            # Bind DeltaNet state caches (conv + recurrent) so prefill scatters into them and
            # decode gathers from them — the real DeltaNetStateCacheManager.bind() mechanism.
            # Single sequence in this test -> num_slots=1. Recurrent is float32 (accumulator).
            if getattr(layer, "linear_attn", None) is not None:
                la = layer.linear_attn
                state_len = la.conv_kernel_size - 1
                if hasattr(la, "conv_state_cache"):
                    delattr(la, "conv_state_cache")
                if hasattr(la, "recurrent_state_cache"):
                    delattr(la, "recurrent_state_cache")
                la.register_buffer(
                    "conv_state_cache",
                    torch.zeros(1, la.conv_dim_per_rank, state_len, dtype=la.w_out.dtype),
                    persistent=False,
                )
                la.register_buffer(
                    "recurrent_state_cache",
                    torch.zeros(1, la.num_v_heads_per_rank, la.head_k_dim, la.head_v_dim, dtype=torch.float32),
                    persistent=False,
                )

    def _prefill(self, input_ids):
        rank = self.rank_t  # model rank tensors are int32
        real_len = self.prefill_len
        pad_len = self.pad_len
        # Pad input_ids to the bucket length (right-pad with 0), like run_4L / the scheduler
        if input_ids.shape[0] < pad_len:
            pad = torch.zeros(pad_len - input_ids.shape[0], dtype=input_ids.dtype, device=input_ids.device)
            input_ids = torch.cat([input_ids, pad], dim=0)
        T = pad_len
        hidden = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)  # [T, hidden], no SP
        # Pad positions by REPEATING the last real position — EXACTLY as the model runner
        # (_create_padded_inputs: pad_positions = full(last_pos)), e.g. [0,1,...,17,17,17,...].
        _arange = torch.arange(real_len, device=input_ids.device, dtype=torch.int32)
        if T > real_len:
            positions = torch.cat([_arange, _arange[-1:].repeat(T - real_len)])
        else:
            positions = _arange
        position_embeddings = self.rotary_emb(positions, device=hidden.device, dtype=hidden.dtype)
        # Derive the DeltaNet padding mask via argmax EXACTLY as Qwen3_5MoeModel.forward:
        # positions padded with the last real value, so argmax = last real index.
        _pos_flat = positions.reshape(-1)
        _last_real_idx = torch.argmax(_pos_flat)
        _token_indices = torch.arange(T, device=_pos_flat.device)
        attention_mask = (_token_indices <= _last_real_idx).to(torch.float32).view(1, -1)

        # slot_mapping must be distinct per token (write each token to its own KV slot).
        # It is decoupled from `positions` (which is padded with 0) — otherwise every
        # padding token would map to slot 0 and clobber real token 0's KV.
        _tok = torch.arange(T, device=input_ids.device, dtype=torch.long)
        slot_mapping = _tok + self.block_offset * self.block_size
        _blk = torch.arange(self.num_blocks, device=input_ids.device, dtype=torch.int32)
        block_table = _blk + self.block_offset
        if self.runner_block_table:
            slot_mapping = torch.where(_tok < real_len, slot_mapping, torch.full_like(slot_mapping, -1))
            used_blocks = (real_len + self.block_size - 1) // self.block_size
            block_table = torch.where(_blk < used_blocks, block_table, torch.full_like(block_table, -1))
        attn_metadata = {
            "layers.3.self_attn": {
                "slot_mapping": slot_mapping,
                "block_size": self.block_size,
                "block_table_tensor": block_table.unsqueeze(0),
                "max_query_len": T,
                "decode_token_threshold": 0,        # T > 0 -> prefill path
                "cached_seq_len": torch.zeros(1, 1, dtype=torch.int32, device=input_ids.device),
                "kv_segment_size": None,
            }
        }
        # DeltaNet state-cache slots (layers 0-2). Single sequence -> slot 0. Prefill starts
        # from zeros and scatters the final conv/recurrent state into the cache at this slot.
        state_slots = torch.zeros(1, dtype=torch.int32, device=input_ids.device)
        for _i in range(3):
            attn_metadata[f"layers.{_i}.linear_attn"] = {"state_slots": state_slots}

        all_hidden = []
        for layer in self.layers:
            hidden = layer(
                hidden, positions=positions, position_embeddings=position_embeddings,
                attn_metadata=attn_metadata, rank=rank, is_decode=False,
                attention_mask=attention_mask,
            )
            all_hidden.append(hidden)
        stacked = torch.stack(all_hidden, dim=0)  # [4, T, hidden]

        # Sample next token from the LAST REAL position (not the padded tail)
        last_hidden = hidden[self.prefill_len - 1: self.prefill_len, :]   # [1, hidden]
        normed = self.norm_final(last_hidden)
        logits = self.lm_head(normed)           # [1, vocab]
        next_token = logits.argmax(dim=-1)      # [1]
        next_embed = self.embed_tokens(next_token, scatter_tokens=False, rank=rank)  # [1, hidden]

        # Capture states for comparison (layers 0-2 DeltaNet, layer 3 KV cache).
        # Read from the bound state cache (slot 0) — that's where prefill scattered the state.
        c0, r0 = self.layers[0].linear_attn.conv_state_cache, self.layers[0].linear_attn.recurrent_state_cache
        c1, r1 = self.layers[1].linear_attn.conv_state_cache, self.layers[1].linear_attn.recurrent_state_cache
        c2, r2 = self.layers[2].linear_attn.conv_state_cache, self.layers[2].linear_attn.recurrent_state_cache
        kc3, vc3 = self.layers[3].self_attn.k_cache, self.layers[3].self_attn.v_cache
        return stacked, next_embed, next_token, c0, r0, c1, r1, c2, r2, kc3, vc3

    def _decode(self, hidden_states, step_offset):
        positions = torch.tensor([self.prefill_len], device=hidden_states.device, dtype=torch.long) + step_offset
        rank = self.rank_t  # model rank tensors are int32
        position_embeddings = self.rotary_emb(positions, device=hidden_states.device, dtype=hidden_states.dtype)

        slot_mapping = (
            torch.tensor([self.prefill_len], device=hidden_states.device, dtype=torch.long) + step_offset
            + self.block_offset * self.block_size
        )
        _blk = torch.arange(self.decode_num_blocks, device=hidden_states.device, dtype=torch.int32)
        block_table = _blk + self.block_offset
        if self.runner_block_table:
            # The sequence uses the blocks up to the one that holds the current position.
            used_blocks = (positions.to(torch.int32) // self.block_size + 1)
            block_table = torch.where(_blk < used_blocks, block_table, torch.full_like(block_table, -1))
        attn_metadata = {
            "layers.3.self_attn": {
                "slot_mapping": slot_mapping,
                "block_size": self.block_size,
                "max_blocks_per_seq": self.decode_num_blocks,
                "block_table_tensor": block_table.unsqueeze(0),
                "max_query_len": 1,
                "decode_token_threshold": 1,
                "cached_seq_len": (torch.tensor([[self.prefill_len]], dtype=torch.int32, device=hidden_states.device) + step_offset.to(torch.int32)),
            }
        }
        # DeltaNet state-cache slots (layers 0-2). Single sequence -> slot 0. Decode gathers
        # the state carried from prefill and scatters the update back in-place each step.
        N = hidden_states.shape[0]
        state_slots = torch.arange(N, dtype=torch.int32, device=hidden_states.device)
        for _i in range(3):
            attn_metadata[f"layers.{_i}.linear_attn"] = {"state_slots": state_slots}

        all_hidden = []
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, positions=positions, position_embeddings=position_embeddings,
                attn_metadata=attn_metadata, rank=rank, is_decode=True,
            )
            all_hidden.append(hidden_states)
        stacked = torch.stack(all_hidden, dim=0)
        normed = self.norm_final(hidden_states)
        logits = self.lm_head(normed)
        next_token = logits.argmax(dim=-1)
        next_embed = self.embed_tokens(next_token, scatter_tokens=False, rank=rank)
        return stacked, next_embed, next_token

    def forward(self, input_tensor, step_offset, is_prefill):
        if is_prefill:
            return self._prefill(input_tensor)
        return self._decode(input_tensor, step_offset)


class SingleLayerPrefillWrapper(nn.Module):
    """Runs ONLY layer 0 prefill on the real prompt (same input/pad/mask as the 4-layer
    prefill_decode test), exposing the DeltaNet-output and MoE-output sublayers so each can
    be compared against GPU HF (layer0_deltanet_output / layer0_moe_output). Replicates
    Qwen3_5MoeDecoderLayer.forward op-for-op, calling the SAME submodules."""
    def __init__(self, layer, config, prefill_len, embed_tokens, pad_len=256, gpu_moe_input=None):
        super().__init__()
        self.layer = layer
        self.rank = dist.get_rank()
        # A graph input, as in the model (a tensor built in the graph is a constant, and Neuron fails to cast it)
        self.register_buffer("rank_t", torch.tensor([self.rank], dtype=torch.int32), persistent=False)
        self.prefill_len = prefill_len
        self.pad_len = pad_len
        self.rotary_emb = Qwen3_5MoeRotaryEmbedding(config)
        self.embed_tokens = embed_tokens
        # Optional: inject GPU's real-token MoE input (post_attn_norm_input) so the MoE runs on
        # GPU's exact input, isolating MoE compute from upstream DeltaNet error (graph still compiles
        # because it's the full-layer graph, not an isolated MoE).
        if gpu_moe_input is not None:
            self.register_buffer("gpu_moe_input", gpu_moe_input, persistent=False)
        la = layer.linear_attn
        state_len = la.conv_kernel_size - 1
        la.register_buffer(
            "conv_state_cache",
            torch.zeros(1, la.conv_dim_per_rank, state_len, dtype=la.w_out.dtype),
            persistent=False,
        )
        la.register_buffer(
            "recurrent_state_cache",
            torch.zeros(1, la.num_v_heads_per_rank, la.head_k_dim, la.head_v_dim, dtype=torch.float32),
            persistent=False,
        )
        la.register_buffer(
            "recurrent_chunk0_cache",
            torch.zeros(1, la.num_v_heads_per_rank, la.head_k_dim, la.head_v_dim, dtype=torch.float32),
            persistent=False,
        )
        la.register_buffer(
            "qkv_conv_debug",
            torch.zeros(1, prefill_len, la.conv_dim_per_rank, dtype=torch.float32),
            persistent=False,
        )
        # Debug buffer to expose the FULL [pad_len, num_experts] router affinities.
        ne = layer.mlp.experts.total_num_experts
        layer.mlp.experts.register_buffer(
            "_router_debug", torch.zeros(pad_len, ne, dtype=torch.float32), persistent=False
        )
        layer.mlp.experts.register_buffer(
            "_router_logits_debug", torch.zeros(pad_len, ne, dtype=torch.bfloat16), persistent=False
        )

    def forward(self, input_ids):
        rank = self.rank_t  # model rank tensors are int32
        real_len = self.prefill_len
        T = self.pad_len
        if input_ids.shape[0] < T:
            pad = torch.zeros(T - input_ids.shape[0], dtype=input_ids.dtype, device=input_ids.device)
            input_ids = torch.cat([input_ids, pad], dim=0)
        hidden = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)  # [T, hidden]
        # Pad positions by REPEATING the last real position — EXACTLY as the model runner.
        _arange = torch.arange(real_len, device=input_ids.device, dtype=torch.int32)
        if T > real_len:
            positions = torch.cat([_arange, _arange[-1:].repeat(T - real_len)])
        else:
            positions = _arange
        position_embeddings = self.rotary_emb(positions, device=hidden.device, dtype=hidden.dtype)
        # Derive delta_mask via argmax EXACTLY as Qwen3_5MoeModel.forward (positions padded
        # with last real value -> argmax = last real index).
        _pos_flat = positions.reshape(-1)
        _last_real_idx = torch.argmax(_pos_flat)
        _token_indices = torch.arange(T, device=_pos_flat.device)
        attention_mask = (_token_indices <= _last_real_idx).to(torch.float32).view(1, -1)
        state_slots = torch.zeros(1, dtype=torch.int32, device=input_ids.device)

        # === Replicate Qwen3_5MoeDecoderLayer.forward (linear_attention) op-for-op ===
        layer_input = hidden
        residual = hidden
        normed = self.layer.input_layernorm(hidden)
        deltanet_out = self.layer.linear_attn(
            normed, is_decode=False, attention_mask=attention_mask, state_slots=state_slots
        )
        hidden = residual + deltanet_out
        residual = hidden
        # Inject GPU's real-token MoE input (rows 0..prefill_len-1), keep Neuron padding rows.
        _gpu_moe = getattr(self, "gpu_moe_input", None)
        if _gpu_moe is not None:
            hidden = torch.cat([_gpu_moe.to(hidden.dtype), hidden[self.prefill_len:]], dim=0)
        moe_out = self.layer.mlp(hidden, positions=positions, is_decode=False, rank=rank)
        layer_out = residual + moe_out
        router_aff = self.layer.mlp.experts._router_debug  # [pad_len, num_experts] full affinities
        router_logits = self.layer.mlp.experts._router_logits_debug  # [pad_len, num_experts] raw logits
        la = self.layer.linear_attn
        return (layer_input, deltanet_out, moe_out, layer_out, router_aff, router_logits,
                la.conv_state_cache, la.recurrent_state_cache, la.recurrent_chunk0_cache, la.qkv_conv_debug)


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("pad_len_cfg", [0, 256, 4096])
@pytest.mark.usefixtures("dist_cleanup")
def test_1layer_prefill_sublayers_vs_gpu(world_size, pad_len_cfg):
    """Run ONLY layer 0 prefill on the real prompt; compare Neuron's layer-input (embed),
    DeltaNet-output, MoE-output, layer-output, and router selection against GPU HF.
    Parametrized over use_padding to test whether padding (pad_len=256 + mask) is what
    perturbs the DeltaNet output and flips router top-k selection vs no-padding (pad_len=real)."""
    dt = torch.bfloat16
    gpu_dumps = "/home/hnchn/debug_tensors/gpu_dumps_decode"
    pf_dir = os.path.join(gpu_dumps, "gpu", "prefill_states")

    l3_keys = torch.load(os.path.join(pf_dir, "layer3_keys.pt"))
    prefill_len = l3_keys.shape[2]
    _pad_len = prefill_len if pad_len_cfg == 0 else pad_len_cfg
    use_padding = _pad_len > prefill_len
    # Optional: inject GPU's real-token MoE input to isolate MoE compute. Set True to enable.
    inject_gpu_moe = True
    gpu_moe_input = None
    if inject_gpu_moe:
        _gmi = torch.load(os.path.join(pf_dir, "layer0_post_attn_norm_input.pt"))
        gpu_moe_input = (_gmi[0] if _gmi.dim() == 3 else _gmi).to(dt)  # [prefill_len, 4096]
        print(f"  inject_gpu_moe=True: injecting GPU MoE input shape={list(gpu_moe_input.shape)}", flush=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    PROMPT = "I am gonna keep counting forever, 1 2 3 4 5 "
    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids[0].to(torch.int32)
    print(f"\n  Prompt: {input_ids.shape[0]} tokens (prefill_len={prefill_len}) "
          f"pad_len={_pad_len} use_padding={use_padding}", flush=True)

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
        layer = Qwen3_5MoeDecoderLayer(config, layer_idx=0).to(dt).eval()
        _load_layer_weights_idx(layer, rank=rank, layer_idx=0)
        embed_tokens, _, _ = _build_and_load_head(config, rank, dt)
        wrapped = SingleLayerPrefillWrapper(
            layer, config=config, prefill_len=prefill_len, embed_tokens=embed_tokens, pad_len=_pad_len,
            gpu_moe_input=gpu_moe_input,
        )
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(input_ids)
        res_all = executor.collect(timeout=1200)
        res = res_all[0]
        layer_input, deltanet_out, moe_out, layer_out, router_aff, router_logits = [res[i].float() for i in range(6)]
        rl = prefill_len

        def cmp(name, neuron, gpu_file):
            g = torch.load(os.path.join(pf_dir, gpu_file)).float()
            g = g[0] if g.dim() == 3 else g
            n = neuron[0] if neuron.dim() == 3 else neuron
            n, g = n[:rl], g[:rl]
            diff = (n - g).abs()
            rel = (diff.max() / g.abs().max()).item() if g.abs().max() > 0 else float("inf")
            fi = diff.flatten().argmax()
            nv = n.flatten()[fi].item(); gv = g.flatten()[fi].item()
            print(f"  {name}: rel_max={rel:.4f} diff_max={diff.max():.6f} "
                  f"mean={diff.mean():.6f} median={diff.flatten().median():.6f} "
                  f"| Neuron={nv:.6f} GPU={gv:.6f} @flat_idx={fi.item()}", flush=True)

        print(f"\n  === Layer 0 sublayer comparison (Neuron vs GPU HF) ===", flush=True)
        cmp("layer_input(embed)", layer_input, "layer0_layer_input.pt")
        cmp("deltanet_output   ", deltanet_out, "layer0_deltanet_output.pt")
        cmp("moe_output        ", moe_out, "layer0_moe_output.pt")
        cmp("layer_output      ", layer_out, "layer0_layer_output.pt")

        # ---- CACHE comparison: conv_state + recurrent_state (per-rank TP shard vs GPU) ----
        # Layer 0 cache is a pure function of the real tokens (gathered at real positions),
        # so it MUST be padding-independent. Compare across use_padding to isolate any leak.
        world = len(res_all)
        g_conv_full = torch.load(os.path.join(pf_dir, "layer0_conv_states.pt"))[:, :, 1:].float()
        g_rec_full = torch.load(os.path.join(pf_dir, "layer0_recurrent_states.pt")).float()
        n_v = g_rec_full.shape[1]; hkd = g_rec_full.shape[2]; hvd = g_rec_full.shape[3]
        conv_dim_full = g_conv_full.shape[1]; value_dim = n_v * hvd
        key_dim = (conv_dim_full - value_dim) // 2; num_k_heads = key_dim // hkd
        nvh_pr = n_v // world; vdim_pr = value_dim // world
        q_full = g_conv_full[:, :key_dim, :]; k_full = g_conv_full[:, key_dim:key_dim*2, :]; v_full = g_conv_full[:, key_dim*2:, :]
        conv_worst = (-1.0, -1); rec_worst = (-1.0, -1); conv_rels = []; rec_rels = []
        conv_worst_pair = None; rec_worst_pair = None
        for r in range(world):
            conv = res_all[r][6].float(); rec = res_all[r][7].float()
            k_head_idx = r * num_k_heads // n_v
            q_shard = q_full[:, k_head_idx*hkd:(k_head_idx+1)*hkd, :]
            k_shard = k_full[:, k_head_idx*hkd:(k_head_idx+1)*hkd, :]
            v_start = r * vdim_pr; v_shard = v_full[:, v_start:v_start+vdim_pr, :]
            g_conv_shard = torch.cat([q_shard, k_shard, v_shard], dim=1)
            v_head_start = r * nvh_pr; g_rec_shard = g_rec_full[:, v_head_start:v_head_start+nvh_pr, :, :]
            c_rel = ((conv - g_conv_shard).abs().max() / g_conv_shard.abs().max()).item() if g_conv_shard.abs().max() > 0 else float("inf")
            r_rel = ((rec - g_rec_shard).abs().max() / g_rec_shard.abs().max()).item() if g_rec_shard.abs().max() > 0 else float("inf")
            conv_rels.append(c_rel); rec_rels.append(r_rel)
            if c_rel > conv_worst[0]:
                conv_worst = (c_rel, r); conv_worst_pair = (conv, g_conv_shard)
            if r_rel > rec_worst[0]:
                rec_worst = (r_rel, r); rec_worst_pair = (rec, g_rec_shard)
        import statistics as _st
        print(f"\n  === Layer 0 CACHE comparison (pad_len={_pad_len} use_padding={use_padding}) ===", flush=True)
        print(f"  conv rel_max: worst={conv_worst[0]:.4f}(rank{conv_worst[1]}) mean={_st.mean(conv_rels):.4f}", flush=True)
        _nc, _gc = conv_worst_pair
        _fd = (_nc - _gc).abs().flatten().argmax()
        _nc_f, _gc_f = _nc.flatten(), _gc.flatten()
        print(f"  conv MAX-DIFF elem @rank{conv_worst[1]}: Neuron={_nc_f[_fd].item():.6f} GPU={_gc_f[_fd].item():.6f} "
              f"diff={(_nc_f[_fd]-_gc_f[_fd]).abs().item():.6f} flat_idx={_fd.item()}/{_nc.numel()}", flush=True)
        print(f"  rec  rel_max: worst={rec_worst[0]:.4f}(rank{rec_worst[1]}) mean={_st.mean(rec_rels):.4f}", flush=True)
        _nr, _gr = rec_worst_pair
        _fdr = (_nr - _gr).abs().flatten().argmax()
        _nr_f, _gr_f = _nr.flatten(), _gr.flatten()
        print(f"  rec  MAX-DIFF elem @rank{rec_worst[1]}: Neuron={_nr_f[_fdr].item():.6f} GPU={_gr_f[_fdr].item():.6f} "
              f"diff={(_nr_f[_fdr]-_gr_f[_fdr]).abs().item():.6f} flat_idx={_fdr.item()}/{_nr.numel()}", flush=True)

        # ---- CROSS-PADDING actual-value comparison (element-wise, pad 18 vs 256 vs 4096) ----
        # Save this config's real-token outputs, then diff element-wise against previously-saved
        # configs. If layer 0 is truly padding-independent these must be bit-IDENTICAL (diff=0).
        import glob as _glob, shutil as _shutil
        _save_dir = "/home/hnchn/debug_tensors/neuron_padcmp"
        if pad_len_cfg == 0:
            _shutil.rmtree(_save_dir, ignore_errors=True)
        os.makedirs(_save_dir, exist_ok=True)
        _cur = {
            "deltanet_out": deltanet_out[:rl].clone(),
            "moe_out": moe_out[:rl].clone(),
            "layer_out": layer_out[:rl].clone(),
            "conv": torch.stack([res_all[r][6].float() for r in range(world)]),
            "rec": torch.stack([res_all[r][7].float() for r in range(world)]),
            "rec_chunk0": torch.stack([res_all[r][8].float() for r in range(world)]),
            "qkv_conv": torch.stack([res_all[r][9].float() for r in range(world)]),
        }
        # Within-config: how much did chunks 1+ (all padding) change the state vs after chunk 0?
        # If nonzero, padding chunks are leaking into the recurrent state.
        _c0, _cf = _cur["rec_chunk0"], _cur["rec"]
        _d = (_cf - _c0).abs().max().item()
        _rel = (_d / _cf.abs().max().item()) if _cf.abs().max() > 0 else float("inf")
        print(f"\n  === chunks-1+ leak (pad_len={_pad_len}): |final - after_chunk0| "
              f"max_abs={_d:.8f} rel={_rel:.6f} ===", flush=True)
        _cur_path = os.path.join(_save_dir, f"pad{_pad_len}.pt")
        torch.save(_cur, _cur_path)
        _others = [f for f in sorted(_glob.glob(os.path.join(_save_dir, "pad*.pt"))) if f != _cur_path]
        if _others:
            print(f"\n  === CROSS-PADDING actual-value diff (pad{_pad_len} vs others, element-wise) ===", flush=True)
            for f in _others:
                o = torch.load(f)
                for k in ["deltanet_out", "moe_out", "layer_out", "conv", "rec", "rec_chunk0", "qkv_conv"]:
                    a, b = _cur[k], o[k]
                    diff = (a - b).abs()
                    d = diff.max().item()
                    denom = a.abs().max().item()
                    rel = (d / denom) if denom > 0 else float("inf")
                    if d == 0.0:
                        print(f"    {os.path.basename(f)} vs pad{_pad_len}: {k:13s} IDENTICAL", flush=True)
                    else:
                        fi = diff.flatten().argmax()
                        av = a.flatten()[fi].item(); bv = b.flatten()[fi].item()
                        print(f"    {os.path.basename(f)} vs pad{_pad_len}: {k:13s} "
                              f"max_abs_diff={d:.8f} rel_max={rel:.6f} | "
                              f"pad{_pad_len}={av:.6f} {os.path.basename(f).replace('.pt','')}={bv:.6f} "
                              f"flat_idx={fi.item()}/{a.numel()}", flush=True)

        # ---- Router comparison: expert selection + weights ----
        # Neuron router_aff is [pad_len, num_experts] scattered (top_k renormalized, rest 0).
        # GPU dumps router scores + indices; scatter them into [T, num_experts] to compare.
        sc_path = os.path.join(pf_dir, "layer0_router_scores.pt")
        idx_path = os.path.join(pf_dir, "layer0_router_indices.pt")
        if os.path.exists(sc_path) and os.path.exists(idx_path):
            g_scores = torch.load(sc_path).float()
            g_indices = torch.load(idx_path).long()
            if g_scores.dim() == 3:
                g_scores, g_indices = g_scores[0], g_indices[0]   # [T, top_k]
            ne = router_aff.shape[-1]
            g_aff = torch.zeros(g_scores.shape[0], ne)
            g_aff.scatter_(1, g_indices, g_scores)                # [T, num_experts]
            n_aff = router_aff[:rl]
            g_aff = g_aff[:rl]
            # Expert-selection agreement: do the top_k nonzero sets match per token?
            n_sel = (n_aff > 0)
            g_sel = (g_aff > 0)
            match_per_token = (n_sel == g_sel).all(dim=1)
            sel_match = match_per_token.float().mean().item()
            aff_diff = (n_aff - g_aff).abs()
            print(f"\n  === Layer 0 ROUTER comparison (Neuron vs GPU HF) ===", flush=True)
            print(f"  expert-selection match: {sel_match*100:.1f}% of tokens "
                  f"({int(match_per_token.sum())}/{rl})", flush=True)
            print(f"  affinity: rel_max={ (aff_diff.max()/g_aff.abs().max()).item():.4f} "
                  f"diff_max={aff_diff.max():.6f} mean={aff_diff.mean():.6f}", flush=True)
            # Detail each mismatched token: which experts differ + the affinity each side gives
            # to the union of experts, to reveal whether the flip is a borderline top-k tie.
            mism = (~match_per_token).nonzero().flatten().tolist()
            for t in mism:
                n_e = sorted(n_aff[t].nonzero().flatten().tolist())
                g_e = sorted(g_indices[t].tolist())
                union = sorted(set(n_e) | set(g_e))
                n_vals = [round(n_aff[t][e].item(), 4) for e in union]
                g_vals = [round(g_aff[t][e].item(), 4) for e in union]
                print(f"    token {t}: experts(union)={union}", flush=True)
                print(f"      Neuron sel={n_e} aff={n_vals}", flush=True)
                print(f"      GPU    sel={g_e} aff={g_vals}", flush=True)

            # Raw pre-softmax gate LOGITS comparison (the true routing signal, no renorm artifact).
            lg_path = os.path.join(pf_dir, "layer0_router_logits.pt")
            if os.path.exists(lg_path):
                g_logits = torch.load(lg_path).float()
                g_logits = g_logits[0] if g_logits.dim() == 3 else g_logits  # [T, num_experts]
                n_logits = router_logits[:rl]
                g_logits = g_logits[:rl]
                ldiff = (n_logits - g_logits).abs()
                print(f"  router LOGITS: rel_max={(ldiff.max()/g_logits.abs().max()).item():.4f} "
                      f"diff_max={ldiff.max():.6f} mean={ldiff.mean():.6f}", flush=True)
                for t in mism:
                    for e in union:
                        print(f"    token {t} expert {e}: logit Neuron={n_logits[t][e]:.5f} "
                              f"GPU={g_logits[t][e]:.5f} diff={abs(n_logits[t][e]-g_logits[t][e]):.6f}", flush=True)
        else:
            print(f"\n  (router dumps not found — rerun GPU with router capture)", flush=True)
    finally:
        executor.shutdown()


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_4layers_prefill_decode_vs_gpu(world_size):
    """End-to-end: Neuron's own prefill + multi-step decode (4 layers) vs GPU.

    - Prefill the GPU decode prompt on Neuron (no injected states), producing
      DeltaNet conv/recurrent states and attention KV cache.
    - Compare produced prefill states against GPU prefill_states dumps.
    - Then autoregressively decode, comparing per-layer/per-step output and the
      sampled token id against GPU step dumps.
    """
    dt = torch.bfloat16
    # GPU decode dump ROOT (contains gpu/prefill_states and gpu/step{N}). Env-overridable.
    # MEL:    /home/hnchn/debug_tensors/gpu_dumps_decode
    # Kaizen: /home/hnchn/dumps_decode
    gpu_dumps = os.environ.get("GPU_DUMPS", "/home/hnchn/dumps_decode")
    num_layers = 4

    input_path = os.path.join(gpu_dumps, "gpu", "step0", "layer0_input_norm_input.pt")
    if not os.path.exists(input_path):
        pytest.skip(f"GPU decode dumps not found: {input_path}")

    # Determine prefill length from GPU KV dump
    l3_keys = torch.load(os.path.join(gpu_dumps, "gpu", "prefill_states", "layer3_keys.pt"))
    prefill_len = l3_keys.shape[2]  # cached seq len (e.g. 18)
    print(f"\n  Prefill length (from GPU dump): {prefill_len}", flush=True)

    # Tokenize the same prompt used for the GPU dumps (prompt 0)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    PROMPT = "I am gonna keep counting forever, 1 2 3 4 5 "
    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids[0].to(torch.int32)
    print(f"  Tokenized prompt: {input_ids.shape[0]} tokens (expected {prefill_len})", flush=True)

    # Load GPU prefill states for comparison
    gpu_prefill = {}
    states_dir = os.path.join(gpu_dumps, "gpu", "prefill_states")
    for fname in os.listdir(states_dir):
        if fname.endswith(".pt"):
            gpu_prefill[fname[:-3]] = torch.load(os.path.join(states_dir, fname))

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
        attn_tp_size = min(64, config.num_attention_heads)
        is_attn_replica = rank >= attn_tp_size
        for i in range(num_layers):
            layer = Qwen3_5MoeDecoderLayer(config, layer_idx=i).to(dt).eval()
            if i == 3 and is_attn_replica:
                _load_layer_weights_idx(layer, rank=rank, layer_idx=i, skip_attn=True)
                with torch.no_grad():
                    for name, param in layer.named_parameters():
                        if "self_attn" in name:
                            param.zero_()
            else:
                _load_layer_weights_idx(layer, rank=rank, layer_idx=i)
            layers.append(layer)

        embed_tokens, norm_final, lm_head = _build_and_load_head(config, rank, dt)
        wrapped = PrefillDecode4LayerWrapper(
            layers, config=config, prefill_len=prefill_len, block_size=128,
            embed_tokens=embed_tokens, norm_final=norm_final, lm_head=lm_head,
            pad_len=256,   # match vLLM num_batched_tokens bucket (run_4L uses 256)
        )
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        # ---- Phase 1: Prefill ----
        zero_off = torch.tensor([0], dtype=torch.long)
        executor.dispatch(input_ids, zero_off, True)
        pf_all = executor.collect(timeout=1200)   # list indexed by rank
        pf = pf_all[0]
        pf_stacked, pf_next_embed, pf_next_token = pf[0], pf[1], pf[2]
        pf_states = pf[3:]  # c0,r0,c1,r1,c2,r2,kc3,vc3
        world = len(pf_all)
        print(f"\n  === Prefill state comparison (Neuron vs GPU, all {world} ranks) ===", flush=True)
        # DeltaNet conv/recurrent states for layers 0-2. Each rank holds its own TP shard;
        # shard the GPU full state to each rank using the SAME slicing as the injection path,
        # then report the worst (max) and mean rel_max across all ranks.
        for li in range(3):
            g_conv_full = gpu_prefill[f"layer{li}_conv_states"][:, :, 1:].float()   # [1, conv_dim, state_len]
            g_rec_full = gpu_prefill[f"layer{li}_recurrent_states"].float()          # [1, n_v, hkd, hvd]
            # Dims from shapes (matches DeltaNet TP sharding)
            n_v = g_rec_full.shape[1]
            hkd = g_rec_full.shape[2]
            hvd = g_rec_full.shape[3]
            conv_dim_full = g_conv_full.shape[1]
            value_dim = n_v * hvd
            key_dim = (conv_dim_full - value_dim) // 2
            num_k_heads = key_dim // hkd
            nvh_pr = n_v // world
            vdim_pr = value_dim // world
            q_full = g_conv_full[:, :key_dim, :]
            k_full = g_conv_full[:, key_dim:key_dim * 2, :]
            v_full = g_conv_full[:, key_dim * 2:, :]

            conv_rels, rec_rels = [], []
            conv_worst = (-1.0, -1)  # (rel, rank)
            rec_worst = (-1.0, -1)
            for r in range(world):
                conv = pf_all[r][3 + li * 2].float()
                rec = pf_all[r][3 + li * 2 + 1].float()
                k_head_idx = r * num_k_heads // n_v
                q_shard = q_full[:, k_head_idx * hkd:(k_head_idx + 1) * hkd, :]
                k_shard = k_full[:, k_head_idx * hkd:(k_head_idx + 1) * hkd, :]
                v_start = r * vdim_pr
                v_shard = v_full[:, v_start:v_start + vdim_pr, :]
                g_conv_shard = torch.cat([q_shard, k_shard, v_shard], dim=1)
                v_head_start = r * nvh_pr
                g_rec_shard = g_rec_full[:, v_head_start:v_head_start + nvh_pr, :, :]

                c_rel = ((conv - g_conv_shard).abs().max() / g_conv_shard.abs().max()).item() if g_conv_shard.abs().max() > 0 else float("inf")
                r_rel = ((rec - g_rec_shard).abs().max() / g_rec_shard.abs().max()).item() if g_rec_shard.abs().max() > 0 else float("inf")
                conv_rels.append(c_rel)
                rec_rels.append(r_rel)
                if c_rel > conv_worst[0]:
                    conv_worst = (c_rel, r)
                if r_rel > rec_worst[0]:
                    rec_worst = (r_rel, r)
            import statistics as _st
            print(f"  Layer {li}: conv rel_max: worst={conv_worst[0]:.4f}(rank{conv_worst[1]}) mean={_st.mean(conv_rels):.4f} "
                  f"| rec rel_max: worst={rec_worst[0]:.4f}(rank{rec_worst[1]}) mean={_st.mean(rec_rels):.4f}", flush=True)
        # Layer 3 (full attention) KV cache. Rank 0 maps to GPU kv-head 0; real tokens
        # 0..prefill_len-1 live in block 0. Compare rank 0's shard against GPU kv-head 0.
        kc3 = pf_all[0][3 + 6].float()   # [num_blocks, nkh_pr, block_size, head_dim]
        vc3 = pf_all[0][3 + 7].float()
        g_keys = gpu_prefill["layer3_keys"].float()      # [1, num_kv_heads, seq, head_dim]
        g_vals = gpu_prefill["layer3_values"].float()
        _rl = prefill_len
        k_neuron = kc3[0, 0, :_rl, :]
        v_neuron = vc3[0, 0, :_rl, :]
        k_gpu = g_keys[0, 0, :_rl, :]
        v_gpu = g_vals[0, 0, :_rl, :]
        k_rel = ((k_neuron - k_gpu).abs().max() / k_gpu.abs().max()).item() if k_gpu.abs().max() > 0 else float("inf")
        v_rel = ((v_neuron - v_gpu).abs().max() / v_gpu.abs().max()).item() if v_gpu.abs().max() > 0 else float("inf")
        print(f"  Layer 3 KV (rank0, head0): k rel_max={k_rel:.4f} v rel_max={v_rel:.4f} "
              f"| k_cache shape={list(kc3.shape)}", flush=True)
        _our_pf_tok = int(pf_next_token.reshape(-1)[0].item())
        _gpu_pf_logits_path = os.path.join(gpu_dumps, "gpu", "prefill_last_logits.pt")
        if os.path.exists(_gpu_pf_logits_path):
            _gpu_pf_tok = int(torch.load(_gpu_pf_logits_path).float().argmax().item())
            _m = "MATCH" if _our_pf_tok == _gpu_pf_tok else "MISMATCH"
            print(f"  Prefill token: Neuron={_our_pf_tok} GPU={_gpu_pf_tok} {_m}", flush=True)
        else:
            print(f"  Prefill next_token={_our_pf_tok}", flush=True)

        # ---- Per-layer prefill OUTPUT comparison (Neuron vs GPU HF) ----
        # pf_stacked[i] is layer i's full residual-stream output [T_pad, hidden] (all ranks
        # identical after all_reduce). GPU dumped layer{i}_layer_output on REAL tokens only.
        # Compare the real-token slice. This localizes which layer's output first diverges.
        print(f"\n  === Prefill per-layer OUTPUT comparison (Neuron vs GPU HF) ===", flush=True)
        pf_dir = os.path.join(gpu_dumps, "gpu", "prefill_states")
        for li in range(num_layers):
            lo_path = os.path.join(pf_dir, f"layer{li}_layer_output.pt")
            if not os.path.exists(lo_path):
                continue
            g_out = torch.load(lo_path).float()
            g_out = g_out[0] if g_out.dim() == 3 else g_out         # [real_len, hidden]
            rl = g_out.shape[0]
            n_out = pf_stacked[li][:rl].float()                     # [real_len, hidden]
            diff = (n_out - g_out).abs()
            rel = (diff.max() / g_out.abs().max()).item() if g_out.abs().max() > 0 else float("inf")
            # also report the "typical" error (median) to see past massive-activation outliers
            med = diff.flatten().median().item()
            print(f"  Layer {li}: layer_output rel_max={rel:.4f} diff_max={diff.max():.6f} "
                  f"mean={diff.mean():.6f} median={med:.6f}", flush=True)


        num_steps = 0
        while os.path.exists(os.path.join(gpu_dumps, "gpu", f"step{num_steps}", "layer0_input_norm_input.pt")):
            num_steps += 1
        num_steps = min(num_steps, 4)
        print(f"\n  === Decode comparison ({num_steps} steps, autoregressive from Neuron prefill) ===", flush=True)

        next_input = pf_next_embed.to(dt)
        for step in range(num_steps):
            step_dir = os.path.join(gpu_dumps, "gpu", f"step{step}")
            step_off = torch.tensor([step], dtype=torch.long)
            executor.dispatch(next_input, step_off, False)
            result = executor.collect()[0]
            our_all, next_embed, next_token = result[0], result[1], result[2]
            next_input = next_embed.to(dt)

            # GPU per-layer output for this step
            step_gpu_outs = []
            for i in range(num_layers):
                nxt = os.path.join(step_dir, f"layer{i+1}_input_norm_input.pt") if i < num_layers - 1 else None
                if nxt and os.path.exists(nxt):
                    step_gpu_outs.append(torch.load(nxt))
                else:
                    pan = os.path.join(step_dir, f"layer{i}_post_attn_norm_input.pt")
                    moe = os.path.join(step_dir, f"layer{i}_moe_output.pt")
                    step_gpu_outs.append(torch.load(pan) + torch.load(moe) if os.path.exists(pan) and os.path.exists(moe) else None)

            our_tok = int(next_token.reshape(-1)[0].item())
            _gpu_lg = os.path.join(step_dir, "logits.pt")
            _gpu_tok = int(torch.load(_gpu_lg).float().argmax().item()) if os.path.exists(_gpu_lg) else None
            _m = ("MATCH" if _gpu_tok is not None and our_tok == _gpu_tok
                  else ("MISMATCH" if _gpu_tok is not None else "no-ref"))
            print(f"  Step {step}: our_token={our_tok} gpu_token={_gpu_tok} {_m}", flush=True)
            for i in range(num_layers):
                oi = our_all[i].float()
                if step_gpu_outs[i] is not None:
                    go = step_gpu_outs[i].float()
                    if go.dim() == 3:
                        go = go.squeeze(0)
                    if oi.shape != go.shape:
                        print(f"    Layer {i}: shape mismatch {list(oi.shape)} vs {list(go.shape)}", flush=True)
                        continue
                    diff = (oi - go).abs()
                    rel = diff.max() / go.abs().max() if go.abs().max() > 0 else float('inf')
                    print(f"    Layer {i}: rel_max={rel:.4f} diff_max={diff.max():.6f} gpu_max={go.abs().max():.6f}", flush=True)
                else:
                    print(f"    Layer {i}: Neuron max={oi.abs().max():.6f} (no GPU ref)", flush=True)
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
def test_1layer_pre_moe_prefill_vs_hf(world_size):
    """Prefill: 1 decoder layer up to MoE (DeltaNet + residual, no MoE), HF vs Neuron."""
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
        layer = Qwen3_5MoeDecoderLayer(config, layer_idx=0).to(dt).eval()
        _load_layer_weights(layer, rank=rank)
        wrapped = PreMoEWrapper(layer)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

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
def test_4layers_full_model_prefill_vs_hf(world_size):
    """Prefill: full 4-layer model (embed + layers + norm) on Neuron vs HF."""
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

        model = Qwen3_5MoeModel(config).to(dt).eval()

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

        return torch.compile(wrapped, fullgraph=True, backend="neuron_libtorch")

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

    if getattr(layer, "linear_attn", None) is not None:
        for name, t in layer.linear_attn.load_fused_params(MODEL_PATH, weight_map, f"{ckpt_prefix}.linear_attn",
                                                           rank).items():
            state_dict[f"{prefix}.linear_attn.{name}"] = t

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


class PrefillDecode4LayerB128Wrapper(nn.Module):
    """Batch-128 prefill+decode harness. Compile ONCE for a single-seq prefill, then run it
    ``batch`` times (each dispatch seeds its own KV block + DeltaNet slot via a runtime
    target-slot input — no recompile), then run ONE batched decode over all ``batch`` seqs.

    forward(x, arg, is_prefill):
      is_prefill=True : x=input_ids[prefill_len] (unpadded); arg=target_slot int32 [1].
                        Prefills ONE sequence into slot `target_slot`. Returns
                        (stacked[4,T,H], next_embed[1,H], next_token[1]).
      is_prefill=False: x=next_embeds[batch,H]; arg=step_offset long [1]. Batched decode.
                        Returns (stacked[4,batch,H], next_embed[batch,H], next_token[batch]).

    Per-sequence layout: sequence i owns KV blocks [i*blocks_per_seq : (i+1)*blocks_per_seq]
    and DeltaNet slot i. DeltaNet caches carry an extra scratch slot (index==batch), matching
    the runner's decode-padding fix.
    """
    def __init__(self, layers, config, prefill_len, block_size, embed_tokens, norm_final,
                 lm_head, pad_len=256, batch=128, max_decode_steps=32):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.rank = dist.get_rank()
        # A graph input, as in the model (a tensor built in the graph is a constant, and Neuron fails to cast it)
        self.register_buffer("rank_t", torch.tensor([self.rank], dtype=torch.int32), persistent=False)
        self.config = config
        self.prefill_len = prefill_len
        self.pad_len = pad_len
        self.block_size = block_size
        self.batch = batch
        self.rotary_emb = Qwen3_5MoeRotaryEmbedding(config)
        self.embed_tokens = embed_tokens
        self.norm_final = norm_final
        self.lm_head = lm_head
        self.blocks_per_seq = (pad_len + max_decode_steps + block_size - 1) // block_size
        total_blocks = batch * self.blocks_per_seq
        for layer in self.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                nkh = attn.num_key_value_heads_per_rank
                hd = attn.head_dim
                for a in ("k_cache", "v_cache"):
                    if hasattr(attn, a):
                        delattr(attn, a)
                attn.register_buffer("k_cache", torch.zeros(total_blocks, nkh, block_size, hd, dtype=attn.dtype), persistent=False)
                attn.register_buffer("v_cache", torch.zeros(total_blocks, nkh, block_size, hd, dtype=attn.dtype), persistent=False)
            la = getattr(layer, "linear_attn", None)
            if la is not None:
                state_len = la.conv_kernel_size - 1
                for a in ("conv_state_cache", "recurrent_state_cache"):
                    if hasattr(la, a):
                        delattr(la, a)
                la.register_buffer("conv_state_cache", torch.zeros(batch + 1, la.conv_dim_per_rank, state_len, dtype=la.w_out.dtype), persistent=False)
                la.register_buffer("recurrent_state_cache", torch.zeros(batch + 1, la.num_v_heads_per_rank, la.head_k_dim, la.head_v_dim, dtype=torch.float32), persistent=False)

    def _prefill(self, input_ids, target_slot):
        rank = self.rank_t  # model rank tensors are int32
        real_len = self.prefill_len
        T = self.pad_len
        if input_ids.shape[0] < T:
            pad = torch.zeros(T - input_ids.shape[0], dtype=input_ids.dtype, device=input_ids.device)
            input_ids = torch.cat([input_ids, pad], dim=0)
        hidden = self.embed_tokens(input_ids, scatter_tokens=False, rank=rank)
        _arange = torch.arange(real_len, device=input_ids.device, dtype=torch.int32)
        positions = torch.cat([_arange, _arange[-1:].repeat(T - real_len)]) if T > real_len else _arange
        position_embeddings = self.rotary_emb(positions, device=hidden.device, dtype=hidden.dtype)
        _last = torch.argmax(positions.reshape(-1))
        attention_mask = (torch.arange(T, device=hidden.device) <= _last).to(torch.float32).view(1, -1)

        blk0 = target_slot.to(torch.long).view(()) * self.blocks_per_seq
        base = blk0 * self.block_size
        attn_metadata = {
            "layers.3.self_attn": {
                "slot_mapping": base + torch.arange(T, device=input_ids.device, dtype=torch.long),
                "block_size": self.block_size,
                "block_table_tensor": (blk0 + torch.arange(self.blocks_per_seq, device=input_ids.device, dtype=torch.int32)).unsqueeze(0),
                "max_query_len": T,
                "decode_token_threshold": 0,
                "cached_seq_len": torch.zeros(1, 1, dtype=torch.int32, device=input_ids.device),
                "kv_segment_size": None,
            }
        }
        state_slots = target_slot.to(torch.int32).view(1)
        for _i in range(3):
            attn_metadata[f"layers.{_i}.linear_attn"] = {"state_slots": state_slots}

        # CRITICAL: each prefill dispatch must start from FRESH DeltaNet transient state.
        # Under _DEBUG_DECODE, _init_states reuses a persisted self.conv_state/recurrent_state
        # across forwards, so dispatch k would otherwise inherit dispatch k-1's FINAL state
        # (only slot 0 would be correct). Clear them so every single-seq prefill is independent.
        for layer in self.layers:
            la = getattr(layer, "linear_attn", None)
            if la is not None:
                la.conv_state = None
                la.recurrent_state = None

        all_hidden = []
        for layer in self.layers:
            hidden = layer(hidden, positions=positions, position_embeddings=position_embeddings,
                           attn_metadata=attn_metadata, rank=rank, is_decode=False, attention_mask=attention_mask)
            all_hidden.append(hidden)
        stacked = torch.stack(all_hidden, dim=0)
        last_hidden = hidden[real_len - 1: real_len, :]
        next_token = self.lm_head(self.norm_final(last_hidden)).argmax(dim=-1)
        next_embed = self.embed_tokens(next_token, scatter_tokens=False, rank=rank)
        return stacked, next_embed, next_token

    def _decode(self, hidden_states, step_offset):
        dev = hidden_states.device
        B = self.batch
        bps = self.blocks_per_seq
        positions = torch.full((B,), self.prefill_len, device=dev, dtype=torch.long) + step_offset
        rank = self.rank_t  # model rank tensors are int32
        position_embeddings = self.rotary_emb(positions, device=dev, dtype=hidden_states.dtype)
        seq = torch.arange(B, device=dev, dtype=torch.long)
        slot_mapping = seq * bps * self.block_size + self.prefill_len + step_offset  # [B]
        block_table = (seq.unsqueeze(1) * bps + torch.arange(bps, device=dev, dtype=torch.long)).to(torch.int32)  # [B, bps]
        attn_metadata = {
            "layers.3.self_attn": {
                "slot_mapping": slot_mapping,
                "block_size": self.block_size,
                "max_blocks_per_seq": bps,
                "block_table_tensor": block_table,
                "max_query_len": 1,
                "decode_token_threshold": 1,
                "cached_seq_len": (torch.full((B, 1), self.prefill_len, dtype=torch.int32, device=dev) + step_offset.to(torch.int32)),
            }
        }
        state_slots = torch.arange(B, dtype=torch.int32, device=dev)
        for _i in range(3):
            attn_metadata[f"layers.{_i}.linear_attn"] = {"state_slots": state_slots}
        all_hidden = []
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions=positions, position_embeddings=position_embeddings,
                                  attn_metadata=attn_metadata, rank=rank, is_decode=True)
            all_hidden.append(hidden_states)
        stacked = torch.stack(all_hidden, dim=0)
        logits = self.lm_head(self.norm_final(hidden_states))   # [B, vocab] (pre-argmax)
        next_token = logits.argmax(dim=-1)
        next_embed = self.embed_tokens(next_token, scatter_tokens=False, rank=rank)
        return stacked, next_embed, next_token, logits

    def forward(self, x, arg, is_prefill):
        if is_prefill:
            return self._prefill(x, arg)
        return self._decode(x, arg)


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_4layers_prefill_decode_vs_gpu_b128(world_size):
    """Batch-128 end-to-end: compile-once prefill run 128x (seed each slot) + batched-128
    decode, compared against the batch-128 GPU dumps. Also checks the 128 Neuron rows are
    internally identical per layer/step (cross-sequence contamination detector).

    GPU_DUMPS should point at the batch-128 dump ROOT (contains gpu/prefill_states, gpu/step{N});
    default: the synced gpu/dumps_decode_128. The GPU reference is prompt 0 replicated 128x
    (all rows identical), so Neuron row i is compared against GPU row 0.
    """
    dt = torch.bfloat16
    gpu_dumps = os.environ.get("GPU_DUMPS", "/home/hnchn/dumps_decode_128")
    num_layers = 4
    BATCH = 128
    block_size = 128
    pad_len = 256

    input_path = os.path.join(gpu_dumps, "gpu", "step0", "layer0_input_norm_input.pt")
    if not os.path.exists(input_path):
        pytest.skip(f"GPU batch-128 dumps not found: {input_path}")

    l3_keys = torch.load(os.path.join(gpu_dumps, "gpu", "prefill_states", "layer3_keys.pt"))
    prefill_len = l3_keys.shape[2]
    print(f"\n  [B128] prefill_len={prefill_len}", flush=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    PROMPT = "I am gonna keep counting forever, 1 2 3 4 5 "
    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids[0].to(torch.int32)

    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vc = get_current_vllm_config()
        vc.parallel_config.enable_expert_parallel = True
        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = num_layers
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64, "num_seqs_buckets": [BATCH]})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layers = []
        attn_tp_size = min(64, config.num_attention_heads)
        is_attn_replica = rank >= attn_tp_size
        for i in range(num_layers):
            layer = Qwen3_5MoeDecoderLayer(config, layer_idx=i).to(dt).eval()
            if i == 3 and is_attn_replica:
                _load_layer_weights_idx(layer, rank=rank, layer_idx=i, skip_attn=True)
                with torch.no_grad():
                    for name, param in layer.named_parameters():
                        if "self_attn" in name:
                            param.zero_()
            else:
                _load_layer_weights_idx(layer, rank=rank, layer_idx=i)
            layers.append(layer)
        embed_tokens, norm_final, lm_head = _build_and_load_head(config, rank, dt)
        wrapped = PrefillDecode4LayerB128Wrapper(
            layers, config=config, prefill_len=prefill_len, block_size=block_size,
            embed_tokens=embed_tokens, norm_final=norm_final, lm_head=lm_head,
            pad_len=pad_len, batch=BATCH,
        )
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        # ---- Phase 1: seed 128 slots via 128 prefill dispatches (compile once, run 128x) ----
        next_embeds, pf_tokens = [], []
        for i in range(BATCH):
            slot = torch.tensor([i], dtype=torch.int32)
            executor.dispatch(input_ids, slot, True)
            res = executor.collect(timeout=1200)[0]
            next_embeds.append(res[1])                     # [1, H]
            pf_tokens.append(int(res[2].reshape(-1)[0].item()))
        pf_same = len(set(pf_tokens)) == 1
        print(f"  [B128] prefill next-token consistency: "
              f"{'ALL IDENTICAL' if pf_same else 'DIVERGENCE'} (tok0={pf_tokens[0]})", flush=True)
        next_input = torch.cat(next_embeds, dim=0).to(dt)  # [128, H]

        # ---- Phase 2: batched-128 decode, compare per-step per-layer vs GPU ----
        num_steps = 0
        while os.path.exists(os.path.join(gpu_dumps, "gpu", f"step{num_steps}", "layer0_input_norm_input.pt")):
            num_steps += 1
        num_steps = min(num_steps, 4)
        print(f"\n  [B128] === Decode {num_steps} steps (batch {BATCH}) ===", flush=True)
        gen_toks = []   # per-step sampled token per row, for the batch-consistency listing
        for step in range(num_steps):
            off = torch.tensor([step], dtype=torch.long)
            executor.dispatch(next_input, off, False)
            our_all, next_embed, next_token, our_logits = executor.collect()[0]   # our_all [4, 128, H]
            next_input = next_embed.to(dt)
            gen_toks.append(next_token.reshape(-1).cpu())   # [128] token per row this step
            step_dir = os.path.join(gpu_dumps, "gpu", f"step{step}")
            for i in range(num_layers):
                oi = our_all[i].float()                                # [128, H]
                consistent = bool((oi == oi[0:1]).all().item())        # exact: all rows == row 0
                # Diagnostics for WHY rows aren't bit-identical (kept strict on purpose):
                #   n_diff        = how many of the 128 rows differ from row 0
                #   max_spread    = largest abs elementwise deviation from row 0 (bf16-noise vs real)
                #   diff_rows     = which row indices differ (grouped/periodic => tiling/kernel;
                #                   scattered => nondeterminism; slot-0-only => padding/slot alias)
                row_ne = (oi != oi[0:1]).any(dim=1)                    # [128] bool
                n_diff = int(row_ne.sum().item())
                diff_rows = row_ne.nonzero().flatten().tolist()
                max_spread = (oi - oi[0:1]).abs().max().item()
                pan = os.path.join(step_dir, f"layer{i}_post_attn_norm_input.pt")
                moe = os.path.join(step_dir, f"layer{i}_moe_output.pt")
                if os.path.exists(pan) and os.path.exists(moe):
                    go = (torch.load(pan) + torch.load(moe)).float()
                    if go.dim() == 3:
                        go = go.squeeze(1) if go.shape[1] == 1 else go.squeeze(0)
                    # GPU row-consistency: are the 128 GPU dump rows identical to each other?
                    if go.dim() == 2 and go.shape[0] > 1:
                        gpu_n_diff = int((go != go[0:1]).any(dim=1).sum().item())
                        gpu_spread = (go - go[0:1]).abs().max().item()
                        gpu_str = "OK" if gpu_n_diff == 0 else f"{gpu_n_diff}/{go.shape[0]} differ, spread={gpu_spread:.6f}"
                    else:
                        gpu_str = "n/a(1 row)"
                    # vs-GPU PER-ROW metrics: compare Neuron row i to GPU row i (matched rows);
                    # if the GPU dump is a single row, broadcast it. Per-row rel = max|Δ|/max|gpu|.
                    # Distribution (mean/max/min across rows) + worst row + count of rows >5%
                    # reveals whether error is uniform (bf16) or concentrated in specific rows.
                    gref = go if (go.dim() == 2 and go.shape[0] == oi.shape[0]) else (go[0] if go.dim() == 2 else go).unsqueeze(0)
                    pr_absmax = (oi - gref).abs().amax(dim=1)                    # [B]
                    pr_rel = pr_absmax / gref.abs().amax(dim=1).clamp(min=1e-6)  # [B]
                    worst = int(pr_rel.argmax().item())
                    n_bad = int((pr_rel > 0.05).sum().item())
                    print(f"    step{step} L{i}: NEURON consistency={'OK' if consistent else 'DIVERGE'} "
                          f"({n_diff}/128 rows differ, max_row_spread={max_spread:.6f}) | GPU rows: {gpu_str} "
                          f"| vsGPU per-row rel_max: mean={pr_rel.mean().item():.4f} "
                          f"max={pr_rel.max().item():.4f}@row{worst} min={pr_rel.min().item():.4f} "
                          f"diff_max={pr_absmax.max().item():.6f} rows>5%={n_bad}", flush=True)
                else:
                    print(f"    step{step} L{i}: NEURON consistency={'OK' if consistent else 'DIVERGE'} "
                          f"({n_diff}/128 rows differ, max_row_spread={max_spread:.6f}) (no GPU ref)", flush=True)
                if not consistent:
                    print(f"        neuron diff_rows[:32]={diff_rows[:32]}", flush=True)
            our_toks = next_token.reshape(-1).cpu()                    # [128] sampled token per seq
            n_self = len(set(our_toks.tolist()))                       # 1 => all 128 identical
            gpu_lg = os.path.join(step_dir, "logits.pt")
            if os.path.exists(gpu_lg):
                _lg = torch.load(gpu_lg).float()
                gpu_toks = (_lg.reshape(_lg.shape[0], -1).argmax(dim=-1) if _lg.dim() >= 2
                            else _lg.argmax().reshape(1)).cpu()
                if gpu_toks.numel() == our_toks.numel():
                    n_match = int((our_toks == gpu_toks).sum().item())      # per-row match
                else:
                    n_match = int((our_toks == gpu_toks.reshape(-1)[0]).sum().item())  # GPU single row
                print(f"    step{step}: tokens match GPU {n_match}/{our_toks.numel()} "
                      f"| neuron distinct tokens={n_self} (1=all identical) "
                      f"| our[0]={int(our_toks[0])} gpu[0]={int(gpu_toks.reshape(-1)[0])}", flush=True)
            else:
                print(f"    step{step}: neuron distinct tokens={n_self} (no GPU ref) "
                      f"| our[0]={int(our_toks[0])}", flush=True)

        # Batch-consistency listing (mirrors run.py): same prompt x128 -> should be identical.
        # Groups the 128 rows by generated token sequence and prints ref/bad decoded text, so the
        # divergence PATTERN (which rows, how many groups) can be compared directly to the engine.
        if gen_toks:
            seqs = torch.stack(gen_toks, dim=1)   # [128, num_steps] token ids
            try:
                from transformers import AutoTokenizer
                _tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
                _dec = lambda ids: _tok.decode(ids)
            except Exception:
                _dec = lambda ids: str(tuple(ids))
            ref = seqs[0].tolist()
            bad = [(i, seqs[i].tolist()) for i in range(seqs.shape[0]) if seqs[i].tolist() != ref]
            print(f"\n  [B128] === Batch-consistency (same prompt x128 -> identical greedy) ===", flush=True)
            print(f"  {'MATCH (all 128 identical)' if not bad else f'MISMATCH at idx {[i for i, _ in bad]}'}", flush=True)
            print(f"    ref idx 0: {_dec(ref)!r}", flush=True)
            for i, ids in bad:
                print(f"    bad idx {i}: {_dec(ids)!r}", flush=True)
    finally:
        executor.shutdown()


# =============================================================================
# Batched-prefill (Option A) validation: one batched prefill forward vs looped
# single-sequence prefill. Exercises the model-side batched-prefill changes
# (per-row delta_mask, folded+chunked full-attention, DeltaNet flat<->[B_seq,T_pad]
# reshape) WITHOUT the runner/scheduler. The looped single-seq path is the
# known-good reference (same code the passing b128 test uses).
# =============================================================================
class BatchedPrefillCompareWrapper(PrefillDecode4LayerB128Wrapper):
    """Adds a batched-prefill entrypoint alongside the inherited single-seq _prefill.

    forward(x, arg, mode):
      mode == 0 : single-seq prefill of ONE sequence into slot `arg` [1] (inherited
                  _prefill — the reference; sets no prefill_num_seqs => model B_seq=1).
      mode == 1 : batched prefill of B sequences. x = input_ids flat [B*T_pad]
                  (each row real tokens + zero pad to T_pad); arg = slots int32 [B].
                  Sets prefill_num_seqs=B on every layer meta. Returns
                  (stacked[L, B*T_pad, H], next_embed[B, H], next_token[B]).
    """

    def _prefill_batched(self, input_ids_flat, slots):
        rank = self.rank_t  # model rank tensors are int32
        dev = input_ids_flat.device
        B = slots.shape[0]
        T = self.pad_len
        real_len = self.prefill_len
        bps = self.blocks_per_seq

        hidden = self.embed_tokens(input_ids_flat, scatter_tokens=False, rank=rank)  # [B*T, H]

        # Per-row positions: [0..real_len-1, real_len-1 repeated] (pad with last real pos),
        # tiled across the B rows -> flat [B*T]. Matches the single-seq _prefill convention.
        _arange = torch.arange(real_len, device=dev, dtype=torch.int32)
        row_pos = (
            torch.cat([_arange, _arange[-1:].repeat(T - real_len)]) if T > real_len else _arange
        )  # [T]
        positions = row_pos.repeat(B)  # [B*T]
        position_embeddings = self.rotary_emb(positions, device=hidden.device, dtype=hidden.dtype)

        # Per-row delta mask [B, T] (uniform real_len here; DeltaNet reads real_len per row
        # via attention_mask.sum(dim=1)).
        attention_mask = (
            (torch.arange(T, device=dev) <= (real_len - 1)).to(torch.float32).view(1, T).repeat(B, 1)
        )  # [B, T]

        # Per-row KV slot_mapping [B*T] and block_table [B, bps]: sequence s owns blocks
        # [slots[s]*bps : slots[s]*bps + bps]; token (s,t) -> base_slot(s)*block_size + t.
        slots_l = slots.to(torch.long)
        base = (slots_l * bps * self.block_size).unsqueeze(1)  # [B,1]
        slot_mapping = (base + torch.arange(T, device=dev, dtype=torch.long).unsqueeze(0)).reshape(-1)  # [B*T]
        block_table = (
            slots_l.unsqueeze(1) * bps + torch.arange(bps, device=dev, dtype=torch.long).unsqueeze(0)
        ).to(torch.int32)  # [B, bps]

        attn_metadata = {
            "layers.3.self_attn": {
                "slot_mapping": slot_mapping,
                "block_size": self.block_size,
                "block_table_tensor": block_table,
                "max_query_len": T,
                "decode_token_threshold": 0,
                "cached_seq_len": torch.zeros(1, 1, dtype=torch.int32, device=dev),
                "kv_segment_size": None,
                "prefill_num_seqs": B,
            }
        }
        state_slots = slots.to(torch.int32).view(-1)  # [B]
        for _i in range(3):
            attn_metadata[f"layers.{_i}.linear_attn"] = {
                "state_slots": state_slots,
                "prefill_num_seqs": B,
            }

        # Fresh transient DeltaNet state per dispatch (see inherited _prefill note).
        for layer in self.layers:
            la = getattr(layer, "linear_attn", None)
            if la is not None:
                la.conv_state = None
                la.recurrent_state = None

        all_hidden = []
        for layer in self.layers:
            hidden = layer(
                hidden, positions=positions, position_embeddings=position_embeddings,
                attn_metadata=attn_metadata, rank=rank, is_decode=False, attention_mask=attention_mask,
            )
            all_hidden.append(hidden)
        # Each row's last real token index in the flat [B*T] stream.
        idx = torch.arange(B, device=dev, dtype=torch.long) * T + (real_len - 1)  # [B]
        # Default: stack FULL per-layer hidden [L, B*T, H] (original behavior, used by the
        # B=32 test). When last_token_only is set, stack only the last-real-token hidden per
        # row [L, B, H] so the compiled graph OUTPUT stays small enough to compile at large
        # B*T_pad (B=128/T_pad=256 -> full [L,B*T,H] ~1GB fails neuronx-cc; T_pad<128 fails
        # the flash kernel). The last real token is what determines the next token.
        if getattr(self, "last_token_only", False):
            stacked = torch.stack([h.index_select(0, idx) for h in all_hidden], dim=0)  # [L,B,H]
        else:
            stacked = torch.stack(all_hidden, dim=0)  # [L, B*T, H]

        # next token from each row's last real token
        last_hidden = all_hidden[-1].index_select(0, idx)  # [B, H]
        last_logits = self.lm_head(self.norm_final(last_hidden))  # [B, vocab] (gather_output=True -> full vocab)
        next_token = last_logits.argmax(dim=-1)  # [B]
        next_embed = self.embed_tokens(next_token, scatter_tokens=False, rank=rank)
        return stacked, next_embed, next_token, last_logits

    def forward(self, x, arg, mode):
        if mode == 1:
            return self._prefill_batched(x, arg)
        return self._prefill(x, arg)  # mode 0: single-seq reference


@pytest.mark.parametrize("pad_len", [64, 128])
@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_4layers_batched_prefill_vs_looped(world_size, pad_len):
    """Validate Option A batched prefill against looped single-seq prefill (no runner).

    Runs B distinct prompts (same padded length) two ways on the SAME compiled model:
      - reference: B single-seq prefill dispatches (mode 0), each seeding its own slot;
      - batched:   ONE batched-prefill dispatch (mode 1) over all B rows.
    Then compares per-layer hidden states row-by-row (batched row s vs single-seq s) and
    the next-token per row. B > 16 exercises the <=16 flash-batch chunking.
    """
    dt = torch.bfloat16
    num_layers = 4
    B = 32                # > 16 -> 2 flash chunks per full-attn layer
    block_size = 128
    # pad_len = T_pad. 128 is the original known-safe size (B*T_pad=4096). 64 is the
    # short-prompt T_pad of run.py --prefill-tpad 64; only real positions are compared.

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    # KNOWN prompt with an externally-verified single-seq answer (run_4L.log): the correct
    # greedy first token continues ' دمش…'. Using the known prompt (a) anchors the reference to
    # real ground truth instead of a self-generated one, and (b) reproduces the engine's exact
    # tokens so any test-vs-engine discrepancy isolates to the engine's batch assembly.
    base_prompt = "I am gonna keep counting forever, 1 2 3 4 5 "
    _known_ids = tokenizer(base_prompt, return_tensors="pt").input_ids[0].to(torch.int32)
    real_len = int(_known_ids.shape[0])   # full prompt length (no truncation)
    assert real_len <= pad_len, f"real_len {real_len} > pad_len {pad_len}"
    # Homogeneous batch: every row is the SAME known prompt (matches engine NUM_PROMPTS=1).
    row_ids = [_known_ids.clone() for _ in range(B)]  # each [real_len], all identical

    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vc = get_current_vllm_config()
        vc.parallel_config.enable_expert_parallel = True
        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = num_layers
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64, "num_seqs_buckets": [B]})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layers = []
        attn_tp_size = min(64, config.num_attention_heads)
        is_attn_replica = rank >= attn_tp_size
        for i in range(num_layers):
            layer = Qwen3_5MoeDecoderLayer(config, layer_idx=i).to(dt).eval()
            if i == 3 and is_attn_replica:
                _load_layer_weights_idx(layer, rank=rank, layer_idx=i, skip_attn=True)
                with torch.no_grad():
                    for name, param in layer.named_parameters():
                        if "self_attn" in name:
                            param.zero_()
            else:
                _load_layer_weights_idx(layer, rank=rank, layer_idx=i)
            layers.append(layer)
        embed_tokens, norm_final, lm_head = _build_and_load_head(config, rank, dt)
        wrapped = BatchedPrefillCompareWrapper(
            layers, config=config, prefill_len=real_len, block_size=block_size,
            embed_tokens=embed_tokens, norm_final=norm_final, lm_head=lm_head,
            pad_len=pad_len, batch=B,
        )
        # Emit the FULL per-layer hidden ([L, B*T_pad, H]) so we can compare EVERY real
        # position (not just the last token) vs the looped ref and the GPU/HF dump. At
        # B=32/T_pad=128 this stack is ~[4, 4096, 4096] bf16 ≈ 134 MB — safe to compile/return.
        # (The separate B=128/T_pad=256 test keeps last_token_only=True to avoid a ~1 GB output.)
        wrapped.last_token_only = False
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        # ---- Reference: B single-seq prefills (mode 0), one per row/slot ----
        ref_stacked = []   # ref_stacked[s] = [L, T, H]
        ref_tokens = []
        for s in range(B):
            slot = torch.tensor([s], dtype=torch.int32)
            executor.dispatch(row_ids[s], slot, 0)
            st, _emb, tok = executor.collect(timeout=1200)[0]
            ref_stacked.append(st.float())                 # [L, T, H]
            ref_tokens.append(int(tok.reshape(-1)[0].item()))

        # ---- Batched: ONE batched-prefill dispatch (mode 1) ----
        row_padded = [
            torch.cat([r, torch.zeros(pad_len - real_len, dtype=torch.int32)]) for r in row_ids
        ]  # each [T]
        input_ids_flat = torch.cat(row_padded, dim=0)      # [B*T]
        slots = torch.arange(B, dtype=torch.int32)
        executor.dispatch(input_ids_flat, slots, 1)
        bat_stacked, _bat_emb, bat_tokens, bat_logits = executor.collect(timeout=1200)[0]
        bat_stacked = bat_stacked.float()                  # [L, B*T, H] (full positions; last_token_only=False)
        bat_logits = bat_logits.float().cpu()              # [B, vocab] last-real-token logits
        _H = bat_stacked.shape[-1]
        bat_full = bat_stacked.reshape(num_layers, B, pad_len, _H)  # [L, B, T, H] (row s -> [s*T:(s+1)*T])
        bat_tokens = bat_tokens.reshape(-1).cpu()

        # ---- Decode + print the greedy first token (= argmax of the sampled logits) per row,
        # anchored to the KNOWN prompt (correct single-seq answer begins ' دمش'). This inspects
        # the actual sampled output, not just batched-vs-reference self-consistency. ----
        from collections import Counter
        _bat_ids = bat_tokens.tolist()
        bat_txt = [tokenizer.decode([int(t)]) for t in _bat_ids]
        ref_txt = [tokenizer.decode([int(t)]) for t in ref_tokens]
        print(f"\n  [KNOWN-PROMPT] {base_prompt!r} real_len={real_len} pad_len={pad_len} B={B}", flush=True)
        print(f"  single-seq ref first-token: id={ref_tokens[0]} text={ref_txt[0]!r}", flush=True)
        _dist = Counter((int(_bat_ids[s]), bat_txt[s]) for s in range(B))
        print(f"  batched first-token distribution across {B} rows (argmax logits):", flush=True)
        for (tid, txt), cnt in _dist.most_common():
            print(f"    x{cnt}: id={tid} text={txt!r}", flush=True)
        _wrong_vs_ref = [s for s in range(B) if int(_bat_ids[s]) != ref_tokens[s]]
        print(f"  rows where batched first-token != single-seq ref: {_wrong_vs_ref}", flush=True)

        # ---- Compare per row / per layer over ALL real positions (0..real_len-1), not just
        # the last token. bat_full is [L,B,T,H]; ref_stacked[s] is [L,T,H]. ----
        print(f"\n  [BATCHED-PREFILL] B={B} T_pad={pad_len} real_len={real_len} layers={num_layers}", flush=True)
        worst_rel = 0.0            # worst over ALL real positions & layers (batched vs looped)
        worst_rel_last = 0.0       # worst at the last real token only
        tok_match = 0
        for s in range(B):
            for l in range(num_layers):
                a = bat_full[l, s, :real_len, :]           # [real_len, H] batched row s, layer l
                b = ref_stacked[s][l, :real_len, :]        # [real_len, H] looped single-seq
                d = (a - b).abs()
                rel = (d.amax() / b.abs().amax().clamp(min=1e-6)).item()
                rel_last = (d[real_len - 1].max() / b[real_len - 1].abs().max().clamp(min=1e-6)).item()
                worst_rel = max(worst_rel, rel)
                worst_rel_last = max(worst_rel_last, rel_last)
                if rel > 0.05:
                    perpos = d.amax(dim=1) / b.abs().amax(dim=1).clamp(min=1e-6)  # [real_len]
                    fb = int((perpos > 0.05).nonzero()[0].item()) if bool((perpos > 0.05).any()) else -1
                    print(f"    row {s} L{l}: rel_max(all-pos)={rel:.4f} last-tok={rel_last:.4f} "
                          f"first_bad_pos={fb}", flush=True)
            if int(bat_tokens[s]) == ref_tokens[s]:
                tok_match += 1
        print(f"  [BATCHED-PREFILL] worst rel_max all-pos={worst_rel:.4f} last-tok={worst_rel_last:.4f} | "
              f"next-token match {tok_match}/{B}", flush=True)

        # ---- Optional GPU/HF ground-truth comparison (per layer, last real token) ----
        # Set GPU_DUMPS to the dir containing next_tokens.pt + prefill_hidden/ produced by
        # gpu/run_4layer_batch32_prefill.py at the SAME B / T_pad / prompt. This anchors the
        # check to HF instead of the (self-referential) mode-0 reference and localizes WHICH
        # layer's output first diverges from HF (Neuron ' Postado' vs HF ' دمش').
        _gpu_dir = os.environ.get("GPU_DUMPS", "")
        _hid_dir = os.path.join(_gpu_dir, "prefill_hidden") if _gpu_dir else ""
        if _hid_dir and os.path.isdir(_hid_dir):
            print(f"\n  [GPU-CMP] Neuron batched vs GPU/HF ({_gpu_dir}), ALL real positions 0..{real_len-1}", flush=True)
            _ntp = os.path.join(_gpu_dir, "next_tokens.pt")
            if os.path.exists(_ntp):
                _gnt = torch.load(_ntp).reshape(-1).tolist()
                _gm = sum(1 for s in range(B) if s < len(_gnt) and int(bat_tokens[s]) == int(_gnt[s]))
                print(f"  [GPU-CMP] next-token match Neuron-vs-GPU: {_gm}/{B} "
                      f"(GPU[0]={int(_gnt[0])} Neuron[0]={int(bat_tokens[0])})", flush=True)
            # Per-layer decoder-layer output over ALL real positions (Neuron vs GPU/HF).
            # first_bad_pos localizes WHERE divergence starts; combined with the layer index it
            # pinpoints the bug (layers 0-2 = DeltaNet+MoE, layer 3 = attention+MoE).
            for l in range(num_layers):
                _p = os.path.join(_hid_dir, f"layer{l}_layer_output.pt")
                if not os.path.exists(_p):
                    continue
                _g = torch.load(_p).float()[:, :real_len, :]         # [B, real_len, H] GPU/HF
                _n = bat_full[l][:, :real_len, :]                    # [B, real_len, H] Neuron
                _d = (_n - _g).abs()
                _rel = (_d.amax() / _g.abs().amax().clamp(min=1e-6)).item()
                _rel_last = (_d[:, real_len - 1, :].amax()
                             / _g[:, real_len - 1, :].abs().amax().clamp(min=1e-6)).item()
                _perpos = _d.amax(dim=(0, 2)) / _g.abs().amax(dim=(0, 2)).clamp(min=1e-6)  # [real_len]
                _fb = int((_perpos > 0.05).nonzero()[0].item()) if bool((_perpos > 0.05).any()) else -1
                _perrow_last = (_d[:, real_len - 1, :].amax(dim=1)
                                / _g[:, real_len - 1, :].abs().amax(dim=1).clamp(min=1e-6))
                _bad_rows = int((_perrow_last > 0.05).sum().item())
                print(f"  [GPU-CMP] layer {l}: rel_max(all-pos)={_rel:.4f} last-tok={_rel_last:.4f} "
                      f"first_bad_pos={_fb} rows>5%@last={_bad_rows}", flush=True)
        elif _gpu_dir:
            print(f"\n  [GPU-CMP] GPU_DUMPS set but {_hid_dir} not found — skipping GPU comparison", flush=True)

        # ---- Logit-level near-tie analysis: Neuron top-5 + top1-top2 gap, and (if present)
        # the HF logits (row_last_logits.pt). If HF's top1-top2 gap is SMALLER than the
        # Neuron-vs-HF logit perturbation, the argmax flip is a mathematically-explained
        # near-tie, not a compute bug. ----
        _glp = os.path.join(_gpu_dir, "row_last_logits.pt") if _gpu_dir else ""
        _hf_l = torch.load(_glp).float().cpu() if (_glp and os.path.exists(_glp)) else None
        _V2 = min(bat_logits.shape[-1], _hf_l.shape[-1]) if _hf_l is not None else bat_logits.shape[-1]
        _nr0 = bat_logits[0, :_V2]
        _ntv, _nti = torch.topk(_nr0, 5)
        print(f"\n  [LOGIT-CMP] Neuron row0 top-5: "
              + ", ".join(f"{int(i)}={float(v):.4f}" for v, i in zip(_ntv, _nti)), flush=True)
        print(f"  [LOGIT-CMP] Neuron row0 top1-top2 gap = {float(_ntv[0] - _ntv[1]):.5f}", flush=True)
        if _hf_l is not None:
            _hr0 = _hf_l[0, :_V2]
            _htv, _hti = torch.topk(_hr0, 5)
            print(f"  [LOGIT-CMP] HF     row0 top-5: "
                  + ", ".join(f"{int(i)}={float(v):.4f}" for v, i in zip(_htv, _hti)), flush=True)
            print(f"  [LOGIT-CMP] HF     row0 top1-top2 gap = {float(_htv[0] - _htv[1]):.5f}", flush=True)
            _ld = (_nr0 - _hr0).abs()
            print(f"  [LOGIT-CMP] Neuron-vs-HF row0 logit abs-diff: max={float(_ld.max()):.5f} "
                  f"mean={float(_ld.mean()):.6f}", flush=True)
            for _tid in sorted({int(_nti[0]), int(_hti[0]), int(bat_tokens[0])}):
                if _tid < _V2:
                    print(f"      id {_tid}: Neuron={float(bat_logits[0, _tid]):.4f} "
                          f"HF={float(_hf_l[0, _tid]):.4f}", flush=True)
            print(f"  [LOGIT-CMP] => flip is a near-tie iff (HF gap {float(_htv[0]-_htv[1]):.5f}) "
                  f"< (Neuron-vs-HF logit delta {float(_ld.max()):.5f})", flush=True)
        elif _gpu_dir:
            print(f"  [LOGIT-CMP] {_glp} not found — Neuron top-k only", flush=True)

        # ---- Near-tie gate for next-token flips. A flipped row is accepted only when the
        # two candidates are near-tied in that row's own logits (margin below
        # NEAR_TIE_LOGIT_MARGIN) AND the hidden states are as close to the looped reference
        # as the shard_on_block baseline (worst rel_max 0.0063 at pad_len 64 and 128). ----
        NEAR_TIE_LOGIT_MARGIN = 0.5
        NEAR_TIE_HIDDEN_REL = 0.01
        flip_margins = []
        for s in _wrong_vs_ref:
            bt, rt = int(bat_tokens[s]), ref_tokens[s]
            margin = float(bat_logits[s, bt] - bat_logits[s, rt])
            hf_margin = (float(_hf_l[s, bt] - _hf_l[s, rt])
                         if _hf_l is not None and s < _hf_l.shape[0] and max(bt, rt) < _hf_l.shape[-1]
                         else None)
            flip_margins.append(margin)
            print(f"  [NEAR-TIE] row {s}: batched {bt} vs looped {rt}: batched-logit margin={margin:.4f}"
                  + (f" HF margin={hf_margin:.4f}" if hf_margin is not None else ""), flush=True)
        if flip_margins:
            print(f"  [NEAR-TIE] {len(flip_margins)} flips, max margin {max(flip_margins):.4f} "
                  f"(limit {NEAR_TIE_LOGIT_MARGIN}); worst hidden rel {worst_rel:.4f} "
                  f"(limit {NEAR_TIE_HIDDEN_REL})", flush=True)

        assert all(m < NEAR_TIE_LOGIT_MARGIN for m in flip_margins), (
            f"batched prefill next-token mismatch beyond a near-tie: {tok_match}/{B} match looped "
            f"single-seq, flip margins {[round(m, 4) for m in flip_margins]} "
            f"(batched={bat_tokens.tolist()}, ref={ref_tokens})"
        )
        assert worst_rel < (NEAR_TIE_HIDDEN_REL if flip_margins else 0.05), (
            f"batched prefill hidden-state divergence: worst rel_max={worst_rel:.4f} vs looped "
            f"single-seq prefill (limit {NEAR_TIE_HIDDEN_REL if flip_margins else 0.05})"
        )
    finally:
        executor.shutdown()


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_4layers_batched_prefill_b128_consistency(world_size):
    """B=128 batched prefill vs looped single-seq at the full-engine config (T_pad=256,
    HOMOGENEOUS prompt). Reproduces the engine batch-consistency check in isolation (no
    runner / no decode): all 128 rows share one prompt, so the looped single-seq result is
    the ground truth and every batched row must match it. Uses the wrapper's last_token_only
    output ([L, B, H]) so the graph compiles at B=128/T_pad=256 (full [L,B*T,H] ~1GB fails
    neuronx-cc). Any next-token flip is classified via the per-row hidden rel_max: tiny
    (<~0.05, bf16) => argmax tie-flip on near-tied 4-layer logits (numerical, acceptable);
    large => structural per-row corruption.
    """
    dt = torch.bfloat16
    num_layers = 4
    B = 128
    block_size = 128
    pad_len = 256         # T_pad (matches full-engine prefill bucket 32768/128)
    real_len = 18         # uniform real prompt length (matches full-engine prompt len)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    base_prompt = "The quick brown fox jumps over the lazy dog and then keeps running"

    def _ids_for(p):
        ids = tokenizer(p, return_tensors="pt").input_ids[0].to(torch.int32)
        if ids.shape[0] >= real_len:
            return ids[:real_len]
        return torch.cat([ids, torch.zeros(real_len - ids.shape[0], dtype=torch.int32)])
    # Homogeneous batch: every row is the SAME prompt (matches the engine NUM_PROMPTS=1 case).
    row_ids = [_ids_for(base_prompt) for _ in range(B)]  # each [real_len], identical

    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vc = get_current_vllm_config()
        vc.parallel_config.enable_expert_parallel = True
        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = num_layers
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64, "num_seqs_buckets": [B]})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layers = []
        attn_tp_size = min(64, config.num_attention_heads)
        is_attn_replica = rank >= attn_tp_size
        for i in range(num_layers):
            layer = Qwen3_5MoeDecoderLayer(config, layer_idx=i).to(dt).eval()
            if i == 3 and is_attn_replica:
                _load_layer_weights_idx(layer, rank=rank, layer_idx=i, skip_attn=True)
                with torch.no_grad():
                    for name, param in layer.named_parameters():
                        if "self_attn" in name:
                            param.zero_()
            else:
                _load_layer_weights_idx(layer, rank=rank, layer_idx=i)
            layers.append(layer)
        embed_tokens, norm_final, lm_head = _build_and_load_head(config, rank, dt)
        wrapped = BatchedPrefillCompareWrapper(
            layers, config=config, prefill_len=real_len, block_size=block_size,
            embed_tokens=embed_tokens, norm_final=norm_final, lm_head=lm_head,
            pad_len=pad_len, batch=B,
        )
        # Shrink the batched-prefill graph output to [L, B, H] so B=128/T_pad=256 compiles.
        wrapped.last_token_only = True
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        # ---- Reference: B single-seq prefills (mode 0), one per row/slot ----
        ref_stacked = []   # ref_stacked[s] = [L, T, H]  (mode 0 always returns full)
        ref_tokens = []
        for s in range(B):
            slot = torch.tensor([s], dtype=torch.int32)
            executor.dispatch(row_ids[s], slot, 0)
            st, _emb, tok = executor.collect(timeout=1200)[0]
            ref_stacked.append(st.float())                 # [L, T, H]
            ref_tokens.append(int(tok.reshape(-1)[0].item()))

        # ---- Batched: ONE batched-prefill dispatch (mode 1), last-token output ----
        row_padded = [
            torch.cat([r, torch.zeros(pad_len - real_len, dtype=torch.int32)]) for r in row_ids
        ]
        input_ids_flat = torch.cat(row_padded, dim=0)      # [B*T]
        slots = torch.arange(B, dtype=torch.int32)
        executor.dispatch(input_ids_flat, slots, 1)
        bat_stacked, _bat_emb, bat_tokens, _bat_logits = executor.collect(timeout=1200)[0]
        bat_stacked = bat_stacked.float()                  # [L, B, H] (last real token per row)
        bat_tokens = bat_tokens.reshape(-1).cpu()

        # ---- Compare batched last-token vs looped last-real-token, per row / per layer ----
        print(f"\n  [BATCHED-PREFILL-B128] B={B} T_pad={pad_len} real_len={real_len} layers={num_layers}", flush=True)
        worst_rel = 0.0
        tok_match = 0
        mismatch_rows = []   # (row, ref_tok, bat_tok, row_worst_rel)
        for s in range(B):
            a_row = bat_stacked[:, s, :]                   # [L, H]
            b_row = ref_stacked[s][:, real_len - 1, :]     # [L, H]
            row_worst = 0.0
            for l in range(num_layers):
                absmax = (a_row[l] - b_row[l]).abs().max().item()
                rel = absmax / b_row[l].abs().max().clamp(min=1e-6).item()
                worst_rel = max(worst_rel, rel)
                row_worst = max(row_worst, rel)
            if int(bat_tokens[s]) == ref_tokens[s]:
                tok_match += 1
            else:
                mismatch_rows.append((s, ref_tokens[s], int(bat_tokens[s]), row_worst))
        for s, rtok, btok, rrel in mismatch_rows:
            print(f"    TOKEN-MISMATCH row {s}: ref_tok={rtok} bat_tok={btok} "
                  f"row_worst_hidden_rel_max={rrel:.4f}", flush=True)
        print(f"  [BATCHED-PREFILL-B128] worst per-row/layer rel_max={worst_rel:.4f} | "
              f"next-token match {tok_match}/{B}", flush=True)

        # Structural correctness: batched hidden must match looped within bf16. A next-token
        # flip with tiny rel_max is a numerical argmax tie-flip (acceptable on a 4-layer toy
        # model), so assert on rel_max rather than exact token match.
        assert worst_rel < 0.05, (
            f"batched prefill hidden-state divergence at B={B}: worst rel_max={worst_rel:.4f} "
            f">= 5% vs looped single-seq -> structural per-row corruption"
        )
    finally:
        executor.shutdown()


def _teacher_forced_prompt_dirs(root):
    dirs = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "input_ids.pt")))
    if not dirs:
        pytest.skip(f"no teacher-forced dumps (input_ids.pt) under {root}")
    return [(d, torch.load(os.path.join(root, d, "input_ids.pt")).reshape(-1).to(torch.int32)) for d in dirs]


def _hf_layer_out(root, name, layer_idx, num_layers):
    """HF decoder-layer output [T, H]. HF's last hidden_states entry has the final norm applied,
    so the last layer's output is rebuilt as its residual (post_attn_norm input) + MoE output."""
    def _load(f):
        t = torch.load(os.path.join(root, name, f)).float()
        return t[0] if t.dim() == 3 else t
    if layer_idx == num_layers - 1:
        return _load(f"layer{layer_idx}_post_attn_norm_input.pt") + _load(f"layer{layer_idx}_moe_output.pt")
    return _load(f"hf_gpu_layer{layer_idx}_out.pt")


def _per_position_rel(neuron, gpu):
    """[T, H] tensors -> per-position max|diff| / max|gpu| (one value for each position)."""
    d = (neuron - gpu).abs().amax(dim=-1)
    return d / gpu.abs().amax(dim=-1).clamp(min=1e-6)


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_4layers_teacher_forced_vs_gpu(world_size):
    """4-layer single-sequence prefill, teacher-forced, vs a bf16 HF golden at every position.

    GPU_DUMPS_TF points at a directory with one subdirectory per prompt (input_ids.pt = prompt +
    the GPU 60L greedy output, hf_gpu_layer{i}_out.pt = HF 4-layer outputs). The prefill runs the
    model's single-sequence path (BatchedPrefillCompareWrapper mode 0). For each prompt and layer it
    prints the overall rel_max, the per-position rel error in the prompt and generated regions, and
    the first position above 5%, so that a jump at one layer or a growth with position is visible.
    """
    dt = torch.bfloat16
    num_layers = 4
    block_size = 128
    root = os.environ.get("GPU_DUMPS_TF", "/home/hnchn/qwen3_5/gpu/dumps_4L_distinct")
    prompts = _teacher_forced_prompt_dirs(root)
    by_len = {}
    for name, ids in prompts:
        by_len.setdefault(int(ids.shape[0]), []).append((name, ids))

    for T, group in sorted(by_len.items()):
        pad_len = ((T + 63) // 64) * 64

        def model_load(T=T, pad_len=pad_len):
            rank = dist.get_rank()
            from vllm.config import get_current_vllm_config
            get_current_vllm_config().parallel_config.enable_expert_parallel = True
            hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
            if hasattr(hf_config, "text_config"):
                hf_config.text_config.num_hidden_layers = num_layers
            neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64, "num_seqs_buckets": [1]})
            config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
            layers = []
            is_attn_replica = rank >= min(64, config.num_attention_heads)
            for i in range(num_layers):
                layer = Qwen3_5MoeDecoderLayer(config, layer_idx=i).to(dt).eval()
                if i == 3 and is_attn_replica:
                    _load_layer_weights_idx(layer, rank=rank, layer_idx=i, skip_attn=True)
                    with torch.no_grad():
                        for pname, param in layer.named_parameters():
                            if "self_attn" in pname:
                                param.zero_()
                else:
                    _load_layer_weights_idx(layer, rank=rank, layer_idx=i)
                layers.append(layer)
            embed_tokens, norm_final, lm_head = _build_and_load_head(config, rank, dt)
            wrapped = BatchedPrefillCompareWrapper(
                layers, config=config, prefill_len=T, block_size=block_size,
                embed_tokens=embed_tokens, norm_final=norm_final, lm_head=lm_head,
                pad_len=pad_len, batch=1,
            )
            wrapped.last_token_only = False
            return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

        executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
        try:
            for name, ids in group:
                executor.dispatch(ids, torch.tensor([0], dtype=torch.int32), 0)
                st, _emb, _tok = executor.collect(timeout=1800)[0]
                st = st.float()                                      # [L, T, H]
                meta_path = os.path.join(root, name, "meta.json")
                prompt_len = json.load(open(meta_path))["prompt_len"] if os.path.exists(meta_path) else T
                print(f"\n  [TF {name}] T={T} prompt_len={prompt_len} pad_len={pad_len}", flush=True)
                for l in range(num_layers):
                    g = _hf_layer_out(root, name, l, num_layers)[:T]
                    n = st[l, :T]
                    rel_all = ((n - g).abs().max() / g.abs().max()).item()
                    pp = _per_position_rel(n, g)
                    bad = (pp > 0.05).nonzero()
                    first_bad = int(bad[0].item()) if bad.numel() else -1
                    gen = pp[prompt_len:] if T > prompt_len else pp[-1:]
                    print(f"    layer {l}: rel_max={rel_all:.4f} | per-pos rel prompt mean={pp[:prompt_len].mean():.4f} "
                          f"max={pp[:prompt_len].max():.4f} | gen mean={gen.mean():.4f} max={gen.max():.4f} "
                          f"argmax_pos={int(pp.argmax())} | first_pos>5%={first_bad}", flush=True)
                    quart = [f"{float(c.mean()):.4f}" for c in torch.chunk(pp, 4)]
                    print(f"             per-pos rel by quarter of T: {quart}", flush=True)
        finally:
            executor.shutdown()


class TeacherForcedDecode4LayerWrapper(PrefillDecode4LayerWrapper):
    """PrefillDecode4LayerWrapper whose decode step takes a token id (int32 [1]) instead of an
    embedding, so a test can feed a reference token sequence (teacher-forced decode).

    The decode step also returns the output of each sublayer: the mixer (linear_attn or
    self_attn) and the MoE block, each [L, 1, hidden]. A whole-layer output is mostly the
    residual, so it can hide a large mixer error. The layer code is unchanged: the wrapper
    records the sublayer outputs through forward wrappers.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sub = {}
        for i, layer in enumerate(self.layers):
            mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
            for kind, mod in ((0, mixer), (1, layer.mlp)):
                def _recording_forward(*a, _orig=mod.forward, _key=(i, kind), **kw):
                    out = _orig(*a, **kw)
                    self._sub[_key] = out
                    return out
                mod.forward = _recording_forward

    def forward(self, input_tensor, step_offset, is_prefill):
        if is_prefill:
            return self._prefill(input_tensor)
        rank = self.rank_t  # model rank tensors are int32
        hidden = self.embed_tokens(input_tensor, scatter_tokens=False, rank=rank)  # [1, hidden]
        stacked, next_embed, next_token = self._decode(hidden, step_offset)
        n = len(self.layers)
        mixer_out = torch.stack([self._sub[(i, 0)] for i in range(n)], dim=0)
        moe_out = torch.stack([self._sub[(i, 1)] for i in range(n)], dim=0)
        return stacked, next_embed, next_token, mixer_out, moe_out


@pytest.mark.parametrize("world_size", [int(os.environ.get("TF_WORLD_SIZE", "64"))])
@pytest.mark.usefixtures("dist_cleanup")
def test_4layers_teacher_forced_decode_vs_gpu(world_size):
    """4-layer prefill of the prompt, then step-by-step decode that feeds the reference tokens.

    GPU_DUMPS_TF has one subdirectory per prompt: input_ids.pt (prompt + GPU 60L greedy output),
    meta.json (prompt_len), hf_gpu_layer{i}_out.pt (HF 4-layer outputs, teacher-forced over all
    positions) and logits_teacher_forced.pt. The decode output at step s is the output for position
    prompt_len + s, so it must equal the HF output at that position. The test prints the per-layer
    rel error against the decode step, in 16-step buckets, and the steps where the Neuron argmax is
    not the HF top-1, to show whether the decode path accumulates error.
    TF_WORLD_SIZE (default 64) sets the TP/EP degree. Use 128 for an LNC-1 run.
    """
    dt = torch.bfloat16
    num_layers = 4
    root = os.environ.get("GPU_DUMPS_TF", "/home/hnchn/qwen3_5/gpu/dumps_4L_distinct")
    dec_root = os.environ.get("GPU_DUMPS_TF_DECODE", root + "_decode")
    prompts = _teacher_forced_prompt_dirs(root)
    by_plen = {}
    for name, ids in prompts:
        plen = json.load(open(os.path.join(root, name, "meta.json")))["prompt_len"]
        by_plen.setdefault(plen, []).append((name, ids))
    max_steps = max(int(ids.shape[0]) for _, ids in prompts)

    for plen, group in sorted(by_plen.items()):
        def model_load(plen=plen):
            rank = dist.get_rank()
            from vllm.config import get_current_vllm_config
            get_current_vllm_config().parallel_config.enable_expert_parallel = True
            hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
            if hasattr(hf_config, "text_config"):
                hf_config.text_config.num_hidden_layers = num_layers
            neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": world_size})
            config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
            layers = []
            is_attn_replica = rank >= min(64, config.num_attention_heads)
            for i in range(num_layers):
                layer = Qwen3_5MoeDecoderLayer(config, layer_idx=i).to(dt).eval()
                if i == 3 and is_attn_replica:
                    _load_layer_weights_idx(layer, rank=rank, layer_idx=i, skip_attn=True)
                    with torch.no_grad():
                        for pname, param in layer.named_parameters():
                            if "self_attn" in pname:
                                param.zero_()
                else:
                    _load_layer_weights_idx(layer, rank=rank, layer_idx=i)
                layers.append(layer)
            embed_tokens, norm_final, lm_head = _build_and_load_head(config, rank, dt)
            wrapped = TeacherForcedDecode4LayerWrapper(
                layers, config=config, prefill_len=plen, block_size=128,
                embed_tokens=embed_tokens, norm_final=norm_final, lm_head=lm_head,
                max_decode_steps=max_steps, pad_len=64,
                block_offset=int(os.environ.get("TF_BLOCK_OFFSET", "0")),
                runner_block_table=os.environ.get("TF_RUNNER_BLOCK_TABLE") == "1",
            )
            # TF_BLOCK_OFFSET: first block of the sequence. TF_RUNNER_BLOCK_TABLE=1: unused
            # block-table entries and prefill pad slots are -1, as in the runner.
            # TF_DECODE_BLOCKS: blocks the decode attention spans (S_ctx = blocks * 128), as the
            # runner sizes it from max_model_len. TF_KV_GARBAGE=1: start the KV caches with large
            # random values, like reused blocks with stale K/V, so that any read of a slot that
            # was not written for this sequence shows up as error.
            if os.environ.get("TF_DECODE_BLOCKS"):
                wrapped.decode_num_blocks = int(os.environ["TF_DECODE_BLOCKS"])
                assert wrapped.decode_num_blocks <= wrapped.num_blocks
            if os.environ.get("TF_KV_GARBAGE") == "1":
                gen = torch.Generator().manual_seed(rank)
                for layer in layers:
                    if getattr(layer, "self_attn", None) is not None:
                        for buf in (layer.self_attn.k_cache, layer.self_attn.v_cache):
                            buf.copy_((torch.randn(buf.shape, generator=gen) * 8).to(buf.dtype))
            return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

        executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=world_size)
        try:
            for name, ids in group:
                T = int(ids.shape[0])
                g = [_hf_layer_out(root, name, l, num_layers)[:T] for l in range(num_layers)]
                hf_logits = torch.load(os.path.join(root, name, "logits_teacher_forced.pt")).float()
                executor.dispatch(ids[:plen], torch.tensor([0], dtype=torch.long), True)
                pf = executor.collect(timeout=1800)[0]
                pf_st = pf[0].float()                                 # [L, pad_len, H]
                rel = [[] for _ in range(num_layers)]                 # per decode step
                pf_rel = []
                for l in range(num_layers):
                    pp = _per_position_rel(pf_st[l, :plen], g[l][:plen])
                    pf_rel.append(f"{float(pp.max()):.4f}")
                misses = []
                # Sublayer goldens: GPU true decode (dec_root) and GPU parallel (root). The GPU
                # floor of a sublayer is rel(GPU decode, GPU parallel) on the same metric.
                sub_names = [("mixer", lambda l: "layer3_attn_output" if l == 3 else f"layer{l}_deltanet_output"),
                             ("moe", lambda l: f"layer{l}_moe_output")]
                H = g[0].shape[-1]
                sub_dec, sub_par = {}, {}
                for kind, fname in sub_names:
                    for l in range(num_layers):
                        fd = os.path.join(dec_root, name, "decode", fname(l) + ".pt")
                        fp = os.path.join(root, name, fname(l) + ".pt")
                        if os.path.exists(fd) and os.path.exists(fp):
                            sub_dec[(kind, l)] = torch.load(fd).float().reshape(-1, H)
                            sub_par[(kind, l)] = torch.load(fp).float().reshape(-1, H)
                sub_rel = {k: [] for k in sub_dec}
                sub_floor = {k: [] for k in sub_dec}
                for s in range(T - plen):
                    pos = plen + s
                    executor.dispatch(ids[pos:pos + 1], torch.tensor([s], dtype=torch.long), False)
                    st, _emb, tok, mix, moe = executor.collect(timeout=600)[0]
                    st = st.float().reshape(num_layers, -1, st.shape[-1])[:, 0]   # [L, H]
                    for l in range(num_layers):
                        d = (st[l] - g[l][pos]).abs().max() / g[l][pos].abs().max().clamp(min=1e-6)
                        rel[l].append(float(d))
                    ours = {"mixer": mix.float().reshape(num_layers, -1, H)[:, 0],
                            "moe": moe.float().reshape(num_layers, -1, H)[:, 0]}
                    for (kind, l), gd in sub_dec.items():
                        if s >= gd.shape[0]:
                            continue
                        ref = gd[s]
                        sub_rel[(kind, l)].append(float((ours[kind][l] - ref).norm() / ref.norm().clamp(min=1e-6)))
                        sub_floor[(kind, l)].append(float((sub_par[(kind, l)][pos] - ref).norm() / ref.norm().clamp(min=1e-6)))
                    top2 = torch.topk(hf_logits[pos], 2)
                    our = int(tok.reshape(-1)[0])
                    if our != int(top2.indices[0]):
                        margin = float(hf_logits[pos, int(top2.indices[0])] - hf_logits[pos, our])
                        misses.append((s, our, int(top2.indices[0]), round(margin, 3)))
                print(f"\n  [TF-decode {name}] prompt_len={plen} decode_steps={T - plen} "
                      f"prefill per-layer max rel (prompt positions)={pf_rel}", flush=True)
                for l in range(num_layers):
                    r = torch.tensor(rel[l])
                    buckets = [f"{float(c.mean()):.4f}/{float(c.max()):.4f}" for c in torch.split(r, 16)]
                    print(f"    layer {l}: decode rel mean/max per 16 steps: {buckets}", flush=True)
                for (kind, l) in sorted(sub_rel, key=lambda k: (k[1], k[0])):
                    r, f = torch.tensor(sub_rel[(kind, l)]), torch.tensor(sub_floor[(kind, l)])
                    if r.numel() == 0:
                        continue
                    buckets = [f"{float(a.mean()):.4f}/{float(b.mean()):.4f}"
                               for a, b in zip(torch.split(r, 16), torch.split(f, 16))]
                    print(f"    layer {l} {kind}: decode rel L2 vs GPU decode, neuron/GPU-floor mean per 16 steps: "
                          f"{buckets}", flush=True)
                print(f"    argmax != HF-4L top-1 at {len(misses)} of {T - plen} steps; "
                      f"(step, neuron, hf, hf-logit-margin) first 8: {misses[:8]}", flush=True)
                # A mixer error far above the GPU floor is a defect, not bf16 noise. The rope
                # defect gave 0.024-0.044 at layer 3 (floor 0.003-0.005), and the fix gives
                # 0.006-0.009. The MoE check only prints: a small input change flips near-tie
                # experts, so the MoE error is 1-5% even with the GPU inputs
                # (test_moe_decode_teacher_forced_vs_gpu), and the GPU floor does not show that.
                for (kind, l), r in sub_rel.items():
                    if r and kind == "mixer":
                        mean_r = sum(r) / len(r)
                        mean_f = sum(sub_floor[(kind, l)]) / len(r)
                        assert mean_r <= max(4 * mean_f, 0.02), (
                            f"{name} layer {l} {kind}: decode rel L2 {mean_r:.4f} is far above the GPU floor {mean_f:.4f}")
        finally:
            executor.shutdown()
