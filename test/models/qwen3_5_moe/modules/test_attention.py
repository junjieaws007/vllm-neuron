# SPDX-License-Identifier: Apache-2.0
"""Test full attention layer (layer 3) decode: Neuron vs GPU reference."""
import pytest
import torch
import torch.nn as nn
import torch.distributed as dist
import sys
import os
import json

sys.path.insert(0, "/home/hnchn/private-vllm-neuron")

from safetensors import safe_open
from transformers import AutoConfig
from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeDecoderLayer, Qwen3_5MoeRotaryEmbedding
from vllm_neuron.model.qwen3_5_moe.config import Qwen3_5MoeConfig
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.executor import MPExecutor
from vllm_neuron.utils.weight_loader import get_weight_loader
from vllm_neuron import envs
import vllm_neuron.functional as NF

MODEL_PATH = "/kaena/models/Qwen3.5-397B-A17B"

_DEBUG_DECODE = bool(int(os.environ.get("DEBUG_DECODE", "0")))


def _load_layer_weights_idx(layer, rank, layer_idx, skip_attn=False):
    """Load weights for a specific layer index — same as full model's load_weights."""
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
            param = getattr(obj, "qkv_proj_weight", None)
            if param is not None:
                slices = []
                for k in qkv_keys:
                    fp = os.path.join(MODEL_PATH, weight_map[k])
                    with safe_open(fp, framework="pt", device="cpu") as f:
                        slices.append(f.get_slice(k))
                loader = get_weight_loader(param)
                state_dict["self_attn.qkv_proj_weight"] = loader.load(slices, rank)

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


class Decode4LayerWrapper(nn.Module):
    """Wraps 4 decoder layers for decode with KV cache for full attention (layer 3)."""
    def __init__(self, layers, prefill_states=None, seq_len=18, block_size=128, config=None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.rank = dist.get_rank()
        self.seq_len = seq_len  # prefill sequence length (for positions)
        self.block_size = block_size
        self.rotary_emb = Qwen3_5MoeRotaryEmbedding(config) if config is not None else None

        # Inject DeltaNet prefill states (layers 0-2)
        if prefill_states is not None:
            for i, layer in enumerate(layers):
                if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
                    attn = layer.linear_attn
                    conv_key = f"layer{i}_conv_states"
                    rec_key = f"layer{i}_recurrent_states"
                    dtype = attn.out_proj.weight.dtype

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
                        attn.conv_state = torch.cat([q_shard, k_shard, v_shard], dim=1).to(dtype)

                    if rec_key in prefill_states:
                        full_rec = prefill_states[rec_key]
                        v_head_start = self.rank * attn.num_v_heads_per_rank
                        attn.recurrent_state = full_rec[:, v_head_start:v_head_start+attn.num_v_heads_per_rank, :, :].to(dtype)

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

    def forward(self, hidden_states):
        positions = torch.tensor([self.seq_len], device=hidden_states.device, dtype=torch.long)
        rank = torch.tensor(self.rank, device=hidden_states.device)

        # Compute proper RoPE position embeddings using model's rotary_emb
        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        # attn_metadata for layer 3
        cached_seq = getattr(self, "_cached_seq", 0)
        num_blocks = getattr(self, "_num_blocks", 1)
        attn_metadata = {
            "layers.3.self_attn": {
                "slot_mapping": torch.tensor([cached_seq], device=hidden_states.device, dtype=torch.long),
                "block_size": self.block_size,
                "max_blocks_per_seq": num_blocks,
                "block_table_tensor": torch.arange(num_blocks, device=hidden_states.device, dtype=torch.int32).unsqueeze(0),
                "max_query_len": 1,
                "decode_token_threshold": 1,
                "cached_seq_len": torch.tensor([[cached_seq]], dtype=torch.int32, device=hidden_states.device),
            }
        }

        all_hidden = []
        for i, layer in enumerate(self.layers):
            if i < 3:
                # DeltaNet layers: run normally
                hidden_states = layer(
                    hidden_states, positions=positions, position_embeddings=position_embeddings,
                    attn_metadata=attn_metadata, rank=rank, is_decode=True,
                )
            else:
                # Layer 3: run NF.attention_decode directly
                # Replica ranks (>=32) produce zeros via mask
                attn = layer.self_attn
                attn_tp_size_t = torch.tensor(32, device=hidden_states.device)

                B = 1
                S_decode = 1
                S_ctx = num_blocks * self.block_size

                # Input norm
                hidden_normed = layer.input_layernorm(hidden_states)

                # Position embeddings
                cos, sin = position_embeddings
                rotary_dim = cos.shape[-1]
                half_d = attn.head_dim // 2
                if rotary_dim < half_d:
                    cos = torch.cat([cos, torch.ones_like(cos[:, :1]).expand(-1, half_d - rotary_dim)], dim=-1)
                    sin = torch.cat([sin, torch.zeros_like(sin[:, :1]).expand(-1, half_d - rotary_dim)], dim=-1)
                cos_kernel = cos.view(B, S_decode, half_d).permute(2, 0, 1).contiguous().to(attn.dtype)
                sin_kernel = sin.view(B, S_decode, half_d).permute(2, 0, 1).contiguous().to(attn.dtype)

                # Mask
                pos_ids = positions.view(1, B * S_decode)
                attention_mask = NF.gen_attention_decode_mask(
                    pos_ids=pos_ids.to(torch.float32),
                    bs=B, q_head=attn.num_attention_heads_per_rank,
                    s_active=S_decode, s_prior=S_ctx, start_pos=None, block_len=self.block_size,
                )

                # KV cache
                k_cache = attn.k_cache.squeeze(1) if attn.k_cache.dim() == 4 else attn.k_cache
                v_cache = attn.v_cache.squeeze(1) if attn.v_cache.dim() == 4 else attn.v_cache

                # QKV weights
                X = hidden_normed.view(B, S_decode, attn.hidden_size)
                q_size = attn.num_attention_heads_per_rank * attn.head_dim
                W_full = attn.qkv_proj_weight
                W_q_gate = W_full[:, :q_size * 2]
                W_kv = W_full[:, q_size * 2:]
                W_q_gate_reshaped = W_q_gate.view(attn.hidden_size, attn.num_attention_heads_per_rank, attn.head_dim * 2)
                W_q_only = W_q_gate_reshaped[:, :, :attn.head_dim].reshape(attn.hidden_size, q_size)
                W_gate = W_q_gate_reshaped[:, :, attn.head_dim:].reshape(attn.hidden_size, q_size)
                gate = torch.sigmoid((X @ W_gate).reshape(B * S_decode, -1))
                W_qkv_no_gate = torch.cat([W_q_only, W_kv], dim=1)

                W_q_norm = (1.0 + attn.q_layernorm.weight).view(attn.head_dim, 1)
                W_k_norm = (1.0 + attn.k_layernorm.weight).view(attn.head_dim, 1)

                block_table = torch.arange(num_blocks, device=hidden_states.device, dtype=torch.int32).unsqueeze(0)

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
                    softmax_scale=attn.scaling,
                    update_cache=False,
                    W_out=None,
                    transposed_out=False, out_in_sb=False,
                )

                # Apply gate and O projection (same as forward_decode)
                output = output.reshape(B * S_decode, -1)
                output = output * gate
                output = (output @ attn.o_proj_weight).reshape(B * S_decode, attn.hidden_size)

                # all_reduce across ranks
                if attn.attn_tp_size > 1:
                    output = attn.attn_group.all_reduce(output)

                # Return attention output for comparison with GPU
                hidden_states = output
            all_hidden.append(hidden_states)
        return torch.stack(all_hidden, dim=0)


@pytest.fixture
def dist_cleanup():
    """Cleanup distributed state after test."""
    yield
    if dist.is_initialized():
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_4layers_decode(world_size):
    """4 decoder layers in decode mode (3 DeltaNet + 1 full attention): Neuron vs GPU."""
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

    # Load GPU per-layer full outputs
    gpu_layer_outs = []
    for i in range(num_layers):
        if i == 3:
            # Layer 3: compare attention output only (not full layer)
            attn_path = os.path.join(gpu_dumps, "gpu", "step0", "layer3_attn_output.pt")
            if os.path.exists(attn_path):
                gpu_layer_outs.append(torch.load(attn_path))
            else:
                gpu_layer_outs.append(None)
        else:
            next_input = os.path.join(gpu_dumps, "gpu", "step0", f"layer{i+1}_input_norm_input.pt") if i < num_layers - 1 else None
            if next_input and os.path.exists(next_input):
                gpu_layer_outs.append(torch.load(next_input))
            else:
                pan_path = os.path.join(gpu_dumps, "gpu", "step0", f"layer{i}_post_attn_norm_input.pt")
                moe_path = os.path.join(gpu_dumps, "gpu", "step0", f"layer{i}_moe_output.pt")
                if os.path.exists(pan_path) and os.path.exists(moe_path):
                    gpu_layer_outs.append(torch.load(pan_path) + torch.load(moe_path))
                else:
                    gpu_layer_outs.append(None)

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
            layer = Qwen3_5MoeDecoderLayer(config, batch_size=1, layer_idx=i).to(dt).eval()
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

        wrapped = Decode4LayerWrapper(layers, prefill_states=prefill_states, seq_len=cached_seq, config=config)
        if rank == 0:
            print(f"  [DEBUG] config: head_dim={config.head_dim} rope_theta={config.rope_theta} "
                  f"partial_rotary_factor={config.partial_rotary_factor} mrope_section={config.mrope_section}", flush=True)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(x.to(dt))
        outputs = executor.collect()

        our_all = outputs[0]
        print(f"\n  === Per-layer 4-layer decode comparison (Neuron vs GPU) ===", flush=True)
        print(f"  Layers 0-2: full layer output (DeltaNet + MoE + residual) vs GPU next-layer input", flush=True)
        print(f"  Layer 3: attention output (gate + o_proj + all_reduce, no MoE) vs GPU layer3_attn_output", flush=True)
        for i in range(num_layers):
            our_layer_i = our_all[i].float()
            has_nan = torch.isnan(our_layer_i).any().item()
            has_inf = torch.isinf(our_layer_i).any().item()
            label = "DeltaNet+MoE" if i < 3 else "Attention only"
            print(f"  Layer {i} ({label}): Neuron out max={our_layer_i.abs().max():.6f} nan={has_nan} inf={has_inf} shape={list(our_layer_i.shape)}", flush=True)
            if gpu_layer_outs[i] is not None:
                gpu_out = gpu_layer_outs[i].float()
                if gpu_out.dim() == 3:
                    gpu_out = gpu_out.squeeze(0)
                if our_layer_i.shape != gpu_out.shape:
                    print(f"  Layer {i} ({label}): shape mismatch Neuron={list(our_layer_i.shape)} GPU={list(gpu_out.shape)}", flush=True)
                    continue
                diff = (our_layer_i - gpu_out).abs()
                ref_max = gpu_out.abs().max()
                rel = diff.max() / ref_max if ref_max > 0 else float('inf')
                print(f"  Layer {i} ({label}): diff max={diff.max():.6f} mean={diff.mean():.6f} rel_max={rel:.4f} gpu_max={ref_max:.6f}", flush=True)
            else:
                print(f"  Layer {i} ({label}): Neuron max={our_layer_i.abs().max():.6f} (no GPU ref)", flush=True)
    finally:
        executor.shutdown()
