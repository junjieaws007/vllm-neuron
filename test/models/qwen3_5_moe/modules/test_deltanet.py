# SPDX-License-Identifier: Apache-2.0
"""Tests for Qwen3.5 MoE DeltaNet: compare Neuron TP-sharded vs HF CPU reference."""

import pytest
import torch
import torch.nn as nn
import torch.distributed as dist

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet, _torch_chunk_gated_delta_rule, _torch_causal_conv1d, _l2norm, Qwen3_5MoeRMSNormGated
from vllm_neuron.model.qwen3_5_moe.config import Qwen3_5MoeConfig
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.executor import MPExecutor
from vllm_neuron.utils.weight_loader import get_weight_loader
from vllm_neuron import envs

from transformers import AutoConfig, AutoModelForCausalLM
from safetensors import safe_open
import json
import os


MODEL_PATH = "/kaena/models/Qwen3.5-397B-A17B"


def _get_hf_deltanet(dt: torch.dtype):
    """Load HF DeltaNet (layer 0) as CPU reference."""
    config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if hasattr(config, "text_config"):
        config.text_config.num_hidden_layers = 1

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, config=config, torch_dtype=dt,
        device_map="cpu", low_cpu_mem_usage=True,
    )
    model.eval()

    text_model = model.model if hasattr(model, 'model') else model
    if hasattr(text_model, 'model'):
        text_model = text_model.model

    return text_model.layers[0].linear_attn


def _load_deltanet_weights(deltanet: Qwen3_5MoeGatedDeltaNet, rank: int, layer_idx: int = 0):
    """Load weights into our DeltaNet using the actual weight loaders from safetensors."""
    index_path = os.path.join(MODEL_PATH, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    prefix = f"model.language_model.layers.{layer_idx}.linear_attn"

    for param_name, param in deltanet.named_parameters():
        ckpt_key = f"{prefix}.{param_name}"
        if ckpt_key not in weight_map:
            continue

        filepath = os.path.join(MODEL_PATH, weight_map[ckpt_key])
        with safe_open(filepath, framework="pt", device="cpu") as f:
            slice_obj = f.get_slice(ckpt_key)
            loader = get_weight_loader(param)
            loaded = loader.load([slice_obj], rank)
            param.data.copy_(loaded.to(param.dtype))
    for name, loaded in deltanet.load_fused_params(MODEL_PATH, weight_map, prefix, rank).items():
        param = getattr(deltanet, name)
        param.data.copy_(loaded.to(param.dtype))


def compute_tolerances(ref: torch.Tensor, dt: torch.dtype, tp: bool = False):
    """Compute tolerances based on output magnitude."""
    ref_f = ref.float()
    output_max = ref_f.abs().max().item()
    if dt == torch.bfloat16:
        bf16_ulp_floor = output_max * 2**-5
        if tp:
            return 5e-2, max(ref_f.abs().mean().item() * 5e-2, bf16_ulp_floor, 5e-3) + 1e-8
        return 2e-2, max(ref_f.abs().mean().item() * 2e-2, bf16_ulp_floor, 5e-3) + 1e-8
    if tp:
        return 1e-3, max(ref_f.abs().mean().item() * 1e-3, 1e-5) + 1e-8
    return 1e-4, max(ref_f.abs().mean().item() * 1e-4, 1e-6) + 1e-8


# --- TP test (multi-process on Neuron) ---


@pytest.mark.parametrize("world_size", [2, 4, 8, 16, 32, 64])
@pytest.mark.usefixtures("dist_cleanup")
def test_deltanet_weights(world_size):
    """Verify weight loading: load each rank's shard, reconstruct, compare against HF."""
    dt = torch.bfloat16

    # HF reference weights
    hf_deltanet = _get_hf_deltanet(dt)
    hf_sd = hf_deltanet.state_dict()

    from unittest.mock import MagicMock, patch

    hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if hasattr(hf_config, "text_config"):
        hf_config.text_config.num_hidden_layers = 1
    neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 1})
    config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)

    mock_group = MagicMock()
    mock_group.world_size = world_size
    mock_group.all_reduce = lambda x: x

    shards = []
    for rank in range(world_size):
        mock_group.rank = rank
        with patch("vllm_neuron.model.qwen3_5_moe.model_bf16.get_tp_group", return_value=mock_group):
            deltanet = Qwen3_5MoeGatedDeltaNet(config, layer_idx=0).to(dt)
        _load_deltanet_weights(deltanet, rank=rank)
        c0 = deltanet.conv_dim_per_rank  # w_in columns of in_proj_z
        shards.append(deltanet.w_in.data[:, c0:c0 + deltanet.value_dim_per_rank].t().clone())

    reconstructed = torch.cat(shards, dim=0)
    hf_weight = hf_sd["in_proj_z.weight"].to(dt)

    torch.testing.assert_close(
        reconstructed.float(), hf_weight.float(), rtol=1e-5, atol=1e-5,
        msg=f"in_proj_z weight reconstruction failed at TP={world_size}",
    )


@pytest.mark.parametrize("world_size", [2, 4, 8, 16, 32, 64])
@pytest.mark.usefixtures("dist_cleanup")
def test_deltanet_cpu_sharded(world_size):
    """Compare TP-sharded DeltaNet on CPU against HF reference. Tests sharding logic without Neuron."""
    dt = torch.bfloat16

    hf_deltanet = _get_hf_deltanet(dt)

    torch.manual_seed(42)
    x = torch.randn(1, 8, 4096, dtype=dt)

    # Capture HF intermediates via hooks
    hf_intermediates = {}
    def make_hook(name):
        def hook(module, inp, out):
            hf_intermediates[name] = out.detach().cpu().clone()
            # Also save input for projections
            if isinstance(inp, tuple):
                hf_intermediates[f"{name}_input"] = inp[0].detach().cpu().clone()
        return hook

    hf_hooks = []
    hf_hooks.append(hf_deltanet.in_proj_qkv.register_forward_hook(make_hook("in_proj_qkv")))
    hf_hooks.append(hf_deltanet.in_proj_z.register_forward_hook(make_hook("in_proj_z")))
    hf_hooks.append(hf_deltanet.in_proj_a.register_forward_hook(make_hook("in_proj_a")))
    hf_hooks.append(hf_deltanet.in_proj_b.register_forward_hook(make_hook("in_proj_b")))
    hf_hooks.append(hf_deltanet.out_proj.register_forward_hook(make_hook("out_proj")))
    hf_hooks.append(hf_deltanet.norm.register_forward_hook(make_hook("norm")))

    with torch.no_grad():
        ref_out = hf_deltanet(x)

    for h in hf_hooks:
        h.remove()

    # Save HF's norm input (= delta rule output) for all heads so our model can inject it
    debug_dir = "/home/hnchn/debug_tensors"
    if os.environ.get("INJECT_HF_DELTA"):
        hf_norm_input_full = hf_intermediates["norm_input"]  # [512, 128]
        os.makedirs(debug_dir, exist_ok=True)
        for rank in range(64):
            hf_delta_for_rank = hf_norm_input_full[rank::64, :]  # [8, 128] head=rank
            torch.save(hf_delta_for_rank, os.path.join(debug_dir, f"hf_delta_h{rank}.pt"))

    # Run our sharded version
    def model_load():
        rank = dist.get_rank()

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 1})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)

        deltanet = Qwen3_5MoeGatedDeltaNet(config, layer_idx=0).eval()
        _load_deltanet_weights(deltanet, rank=rank)
        return deltanet

    executor = MPExecutor(world_size=world_size, model_load=model_load, device="cpu")

    try:
        executor.dispatch(x.squeeze(0).to(dt))
        outputs = executor.collect()

        sharded_out = outputs[0].unsqueeze(0)
        print(f"\n  outputs[0]: dtype={outputs[0].dtype} shape={list(outputs[0].shape)} max={outputs[0].float().abs().max():.6f}")
        if len(outputs) > 1:
            out_diffs = [(outputs[i].float() - outputs[0].float()).abs().max().item() for i in range(1, min(4, len(outputs)))]
            print(f"  outputs consistency (ranks 1-3 vs 0): {out_diffs}")

        # Print comparison at each stage
        debug_dir = "/home/hnchn/debug_tensors"

        print("\n  === HF intermediate stats ===")
        for name, t in hf_intermediates.items():
            if "_input" not in name:
                print(f"    {name}: shape={list(t.shape)} mean={t.float().mean():.6f} max={t.float().abs().max():.6f}")

        print("\n  === Rank 0 vs HF projection comparison ===")
        hf_qkv = hf_intermediates["in_proj_qkv"]  # [1, 8, 12288]
        hf_v_proj = hf_qkv[:, :, 4096:]  # [1, 8, 8192]
        hf_v_rank0 = hf_v_proj[:, :, :128]

        rank0_qkv_path = os.path.join(debug_dir, "rank0_after_proj_qkv.pt")
        if os.path.exists(rank0_qkv_path):
            our_qkv = torch.load(rank0_qkv_path)  # [1, 8, 384]
            our_q = our_qkv[:, :, :128]
            our_k = our_qkv[:, :, 128:256]
            our_v = our_qkv[:, :, 256:]

            hf_q_rank0 = hf_qkv[:, :, :128]  # first K-head Q
            hf_k_rank0 = hf_qkv[:, :, 2048:2176]  # first K-head K

            q_diff = (hf_q_rank0.float() - our_q.float()).abs()
            k_diff = (hf_k_rank0.float() - our_k.float()).abs()
            v_diff = (hf_v_rank0.float() - our_v.float()).abs()

            print(f"    Q diff: max={q_diff.max():.6f} mean={q_diff.mean():.6f}")
            print(f"    K diff: max={k_diff.max():.6f} mean={k_diff.mean():.6f}")
            print(f"    V diff: max={v_diff.max():.6f} mean={v_diff.mean():.6f}")
        else:
            print(f"    (rank 0 tensors not found at {debug_dir})")

        # Compare Z
        rank0_z_path = os.path.join(debug_dir, "rank0_after_proj_z.pt")
        if os.path.exists(rank0_z_path):
            our_z = torch.load(rank0_z_path).reshape(1, 8, -1)
            hf_z = hf_intermediates["in_proj_z"][:, :, :128]
            z_diff = (hf_z.float() - our_z.float()).abs()
            print(f"    Z diff: max={z_diff.max():.6f} mean={z_diff.mean():.6f}")

        # Compare conv1d output
        rank0_conv_path = os.path.join(debug_dir, "rank0_after_conv.pt")
        if os.path.exists(rank0_conv_path):
            our_conv = torch.load(rank0_conv_path)  # [1, 8, 384]
            # HF conv output: need to run HF's conv manually on the same input
            # HF does: conv1d(in_proj_qkv output) with causal padding
            # We can't easily hook HF's conv since it's inline code, not a submodule call
            # Instead compare our conv Q/K/V against HF's post-conv Q/K/V
            # HF splits after conv: Q[2048], K[2048], V[8192]
            # But HF conv output isn't hooked... let's just print our conv stats
            print(f"    Our conv output (rank0): shape={list(our_conv.shape)} mean={our_conv.float().mean():.6f} max={our_conv.float().abs().max():.6f}")
            # To compare: manually run HF's conv on the projection output
            hf_qkv_for_conv = hf_intermediates["in_proj_qkv"]  # [1, 8, 12288]
            hf_conv_weight = hf_deltanet.conv1d.weight  # [12288, 1, 4]
            hf_qkv_t = hf_qkv_for_conv.transpose(1, 2)  # [1, 12288, 8]
            hf_padded = torch.nn.functional.pad(hf_qkv_t, (3, 0))  # causal pad
            hf_conv_out = torch.nn.functional.conv1d(hf_padded, hf_conv_weight, padding=0, groups=12288)
            hf_conv_out = torch.nn.functional.silu(hf_conv_out)
            hf_conv_out = hf_conv_out.transpose(1, 2)  # [1, 8, 12288]
            # Take rank 0 slice: Q[0:128] + K[2048:2176] + V[4096:4224]
            hf_conv_q0 = hf_conv_out[:, :, :128]
            hf_conv_k0 = hf_conv_out[:, :, 2048:2176]
            hf_conv_v0 = hf_conv_out[:, :, 4096:4224]
            hf_conv_rank0 = torch.cat([hf_conv_q0, hf_conv_k0, hf_conv_v0], dim=-1)

            conv_diff = (hf_conv_rank0.float() - our_conv.float()).abs()
            print(f"    HF conv (rank0 slice):   mean={hf_conv_rank0.float().mean():.6f} max={hf_conv_rank0.float().abs().max():.6f}")
            print(f"    Conv diff:               max={conv_diff.max():.6f} mean={conv_diff.mean():.6f}")

        # Compare delta rule output
        rank0_delta_path = os.path.join(debug_dir, "rank0_after_delta_rule.pt")
        if os.path.exists(rank0_delta_path):
            our_delta = torch.load(rank0_delta_path)  # [1, 8, 1, 128] (B, T, num_v_heads_per_rank, head_v_dim)
            # HF delta rule output: need to run manually
            # After conv, HF splits Q[2048] K[2048] V[8192], reshapes, expands K heads, L2 norms, runs delta rule
            # Let's compute HF's delta rule for V-head 0 only
            hf_conv_q = hf_conv_out[:, :, :2048].reshape(1, 8, 16, 128)  # [B, T, 16 K-heads, 128]
            hf_conv_k = hf_conv_out[:, :, 2048:4096].reshape(1, 8, 16, 128)
            hf_conv_v = hf_conv_out[:, :, 4096:].reshape(1, 8, 64, 128)  # [B, T, 64 V-heads, 128]

            # HF expands K heads: 16 → 64 (repeat 4x)
            hf_q_expanded = hf_conv_q.repeat_interleave(4, dim=2)  # [1, 8, 64, 128] bf16
            hf_k_expanded = hf_conv_k.repeat_interleave(4, dim=2)  # [1, 8, 64, 128] bf16

            # Gate and beta — exact same as HF's forward
            hf_a = hf_intermediates["in_proj_a"]  # [1, 8, 64] bf16
            hf_b = hf_intermediates["in_proj_b"]  # [1, 8, 64] bf16
            hf_beta = hf_b.sigmoid()  # bf16, exact HF: beta = b.sigmoid()
            hf_g = -hf_deltanet.A_log.float().exp() * torch.nn.functional.softplus(hf_a.float() + hf_deltanet.dt_bias)  # float32, exact HF

            # Run delta rule using HF's exact function with exact same args as HF passes
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import torch_chunk_gated_delta_rule as hf_torch_chunk_gated_delta_rule
            # Save delta rule inputs for cross-test verification
            torch.save({
                'query': hf_q_expanded, 'key': hf_k_expanded, 'value': hf_conv_v,
                'g': hf_g, 'beta': hf_beta,
            }, os.path.join(debug_dir, "delta_rule_inputs_all_heads.pt"))

            # Run delta rule exactly as HF model does — all 64 heads at once
            hf_delta_all, _ = hf_torch_chunk_gated_delta_rule(
                hf_q_expanded, hf_k_expanded, hf_conv_v,
                g=hf_g, beta=hf_beta,
                chunk_size=64, use_qk_l2norm_in_kernel=True,
            )
            hf_delta_h0 = hf_delta_all[:, :, 0, :]  # [1, 8, 128] — extract head 0

            # Keep hf_q_norm/hf_k_norm for other comparisons
            def l2norm(x, dim=-1, eps=1e-6):
                return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
            hf_q_norm = l2norm(hf_q_expanded.float()).to(hf_q_expanded.dtype)
            hf_k_norm = l2norm(hf_k_expanded.float()).to(hf_k_expanded.dtype)
            hf_v_float = hf_conv_v

            our_delta_flat = our_delta.reshape(1, 8, 128)  # [1, 8, 128]

            # Compare inputs to delta rule: load actual dumps from model_bf16
            from vllm_neuron.model.qwen3_5_moe.model_bf16 import _l2norm
            our_q_scaled_path = os.path.join(debug_dir, "delta_rule_query_scaled.pt")
            our_k_path = os.path.join(debug_dir, "delta_rule_key.pt")
            our_v_path = os.path.join(debug_dir, "delta_rule_value.pt")
            our_g_path = os.path.join(debug_dir, "delta_rule_g.pt")
            our_beta_path = os.path.join(debug_dir, "delta_rule_beta.pt")
            if os.path.exists(our_q_scaled_path):
                our_q_scaled = torch.load(our_q_scaled_path)  # [B, H, T, Dk] float32
                our_k_f32 = torch.load(our_k_path)
                our_v_f32 = torch.load(our_v_path)
                our_g_f32 = torch.load(our_g_path)
                our_beta_f32 = torch.load(our_beta_path)

                # HF reference: apply same transforms
                hf_q_f32 = hf_q_norm[:, :, 0:1, :].transpose(1, 2).contiguous().float() * (128 ** -0.5)
                hf_k_f32 = hf_k_norm[:, :, 0:1, :].transpose(1, 2).contiguous().float()
                hf_v_f32_h0 = hf_v_float[:, :, 0:1, :].transpose(1, 2).contiguous().float()
                hf_g_f32 = hf_g[:, :, 0:1].transpose(1, 2).contiguous().float()
                hf_beta_f32 = hf_beta[:, :, 0:1].transpose(1, 2).contiguous().float()

                # Print shapes
                print(f"    Our Q_scaled shape={list(our_q_scaled.shape)} HF Q shape={list(hf_q_f32.shape)}")
                print(f"    Our K shape={list(our_k_f32.shape)} HF K shape={list(hf_k_f32.shape)}")

                # Compare all inputs
                q_diff = (our_q_scaled[:, 0:1, :, :] - hf_q_f32).abs().max()
                k_diff = (our_k_f32[:, 0:1, :, :] - hf_k_f32).abs().max()
                v_diff = (our_v_f32[:, 0:1, :, :] - hf_v_f32_h0).abs().max()
                g_diff = (our_g_f32[:, 0:1, :] - hf_g_f32).abs().max()
                beta_diff = (our_beta_f32[:, 0:1, :] - hf_beta_f32).abs().max()
                print(f"    Delta rule INPUT diffs: Q_scaled={q_diff:.6f} K={k_diff:.6f} V={v_diff:.6f} g={g_diff:.6f} beta={beta_diff:.6f}")

                # Print first few values to compare
                print(f"    Our K[0,0,0,:5]={our_k_f32[0,0,0,:5].tolist()}")
                print(f"    HF  K[0,0,0,:5]={hf_k_f32[0,0,0,:5].tolist()}")

                # Check raw K (before L2) for all ranks
                max_raw_k_diff = 0.0
                worst_raw_rank = -1
                for r in range(world_size):
                    conv_path = os.path.join(debug_dir, f"rank{r}_after_conv.pt")
                    if os.path.exists(conv_path):
                        rank_conv = torch.load(conv_path)  # [1, 8, 384] bf16
                        rank_k_raw = rank_conv[:, :, 128:256]  # [1, 8, 128]
                        hf_k_raw_r = hf_k_expanded[:, :, r, :]  # [8, 128]
                        rdiff = (rank_k_raw.squeeze(0).float() - hf_k_raw_r.float()).abs().max().item()
                        if rdiff > max_raw_k_diff:
                            max_raw_k_diff = rdiff
                            worst_raw_rank = r
                print(f"    All ranks raw K (before L2) diff: max={max_raw_k_diff:.6f} worst_rank={worst_raw_rank}")

                # Check K after L2, before transpose (bf16 vs bf16, no cast)
                # hf_k_norm is [1, 8, 64, 128] bf16, rank dump is [1, 8, 1, 128] bf16
                max_k_l2_diff = 0.0
                worst_l2_rank = -1
                for r in range(world_size):
                    k_l2_path = os.path.join(debug_dir, f"rank{r}_key_after_l2.pt")
                    if os.path.exists(k_l2_path):
                        rank_k_l2 = torch.load(k_l2_path)  # [1, 8, 1, 128] bf16
                        hf_k_r = hf_k_norm[:, :, r:r+1, :]  # [1, 8, 1, 128] bf16
                        rdiff = (rank_k_l2.float() - hf_k_r.float()).abs().max().item()
                        if rdiff > max_k_l2_diff:
                            max_k_l2_diff = rdiff
                            worst_l2_rank = r
                print(f"    All ranks K after L2 (before transpose, bf16): max={max_k_l2_diff:.6f} worst_rank={worst_l2_rank}")

                # Check K after L2 + transpose + f32 (dump vs hf_k_norm transposed)
                hf_k_all = hf_k_norm.transpose(1, 2).contiguous().float()  # [1, 64, 8, 128]
                max_k_diff = 0.0
                worst_rank = -1
                for r in range(world_size):
                    k_path = os.path.join(debug_dir, f"rank{r}_delta_rule_key.pt")
                    if os.path.exists(k_path):
                        rank_k = torch.load(k_path)  # [1, 1, 8, 128] float32
                        hf_k_r = hf_k_all[:, r:r+1, :, :]  # [1, 1, 8, 128]
                        rdiff = (rank_k - hf_k_r).abs().max().item()
                        if rdiff > max_k_diff:
                            max_k_diff = rdiff
                            worst_rank = r
                print(f"    All ranks K (dump vs hf_k_norm): max={max_k_diff:.6f} worst_rank={worst_rank}")
                if worst_rank >= 0:
                    k_path = os.path.join(debug_dir, f"rank{worst_rank}_delta_rule_key.pt")
                    rank_k = torch.load(k_path)  # [1, 1, 8, 128]
                    hf_k_r = hf_k_all[:, worst_rank:worst_rank+1, :, :]
                    diff_map = (rank_k - hf_k_r).abs()
                    max_idx = diff_map.argmax()
                    t_idx = (max_idx.item() // 128) % 8
                    d_idx = max_idx.item() % 128
                    print(f"      rank{worst_rank} worst at t={t_idx} d={d_idx}: ours={rank_k[0,0,t_idx,d_idx]:.10f} HF={hf_k_r[0,0,t_idx,d_idx]:.10f}")
                    # Also check: recompute L2 norm on rank's raw K and compare
                    conv_path = os.path.join(debug_dir, f"rank{worst_rank}_after_conv.pt")
                    if os.path.exists(conv_path):
                        rank_conv = torch.load(conv_path)
                        rank_k_raw = rank_conv[:, :, 128:256]  # [1, 8, 128] bf16
                        print(f"      raw K[t={t_idx},d={d_idx}]={rank_k_raw[0, t_idx, d_idx].float():.10f}")
                        print(f"      HF raw K[t={t_idx},d={d_idx}]={hf_k_expanded[0, t_idx, worst_rank, d_idx].float():.10f}")

            delta_diff = (hf_delta_h0.float() - our_delta_flat.float()).abs()
            print(f"\n    HF delta rule (head 0):  mean={hf_delta_h0.mean():.6f} max={hf_delta_h0.abs().max():.6f}")
            print(f"    Our delta rule (rank 0): mean={our_delta_flat.float().mean():.6f} max={our_delta_flat.float().abs().max():.6f}")
            print(f"    Delta rule diff (head 0): max={delta_diff.max():.10f}")

            # Compare ALL heads' delta rule output
            # hf_delta_all is [1, 8, 64, 128] from the 64-head run
            # Load all ranks' delta rule outputs
            max_delta_diff = 0.0
            worst_delta_rank = -1
            for r in range(world_size):
                dr_path = os.path.join(debug_dir, f"rank{r}_after_delta_rule.pt")
                if os.path.exists(dr_path):
                    rank_delta = torch.load(dr_path).reshape(1, 8, 128)  # [1, 8, 128]
                    hf_h = hf_delta_all[:, :, r, :]  # [1, 8, 128]
                    rdiff = (rank_delta.float() - hf_h.float()).abs().max().item()
                    if rdiff > max_delta_diff:
                        max_delta_diff = rdiff
                        worst_delta_rank = r
            print(f"    Delta rule all heads: max={max_delta_diff:.10f} worst_rank={worst_delta_rank}")
            # Per-head breakdown (top 5)
            head_diffs = []
            for r in range(world_size):
                dr_path = os.path.join(debug_dir, f"rank{r}_after_delta_rule.pt")
                if os.path.exists(dr_path):
                    rank_delta = torch.load(dr_path).reshape(1, 8, 128)
                    hf_h = hf_delta_all[:, :, r, :]
                    head_diffs.append((rank_delta.float() - hf_h.float()).abs().max().item())
                else:
                    head_diffs.append(0.0)
            head_diffs_t = torch.tensor(head_diffs)
            nonzero = (head_diffs_t > 0).sum().item()
            top5 = head_diffs_t.topk(5)
            print(f"    {nonzero}/64 heads differ. Top 5: ", end="")
            for val, idx in zip(top5.values, top5.indices):
                print(f"h{idx.item()}={val.item():.6f} ", end="")
            print()

        # Compare norm output
        rank0_norm_path = os.path.join(debug_dir, "rank0_after_norm.pt")
        if os.path.exists(rank0_norm_path):
            our_norm = torch.load(rank0_norm_path)  # [1, 8, 128]
            # Compare norm inputs
            norm_hidden_path = os.path.join(debug_dir, "norm_input_hidden.pt")
            norm_gate_path = os.path.join(debug_dir, "norm_input_gate.pt")
            if os.path.exists(norm_hidden_path):
                our_norm_hidden = torch.load(norm_hidden_path)  # [8, 128]
                our_norm_gate = torch.load(norm_gate_path)  # [8, 128]

                # Sanity: compare our delta rule dump vs our norm input dump (should be identical)
                our_delta_reshaped = our_delta_flat.reshape(8, 128)  # from after_delta_rule dump
                self_diff = (our_delta_reshaped.float() - our_norm_hidden.float()).abs().max()
                print(f"\n    Self-check (our delta vs our norm input): {self_diff:.10f}")

                # HF's norm input: captured via norm hook input
                hf_norm_input = hf_intermediates.get("norm_input")  # [512, 128] — input to norm
                hf_norm_input = hf_intermediates.get("norm_input")  # [512, 128] — input to norm
                if hf_norm_input is not None:
                    hf_norm_hidden_h0 = hf_norm_input[0::64, :]  # head 0 hidden [8, 128]
                    hidden_diff = (our_norm_hidden.float() - hf_norm_hidden_h0.float()).abs().max()
                    delta_vs_hf = (our_delta_reshaped.float() - hf_norm_hidden_h0.float()).abs().max()
                    print(f"\n    Norm input hidden diff (our dump vs HF hook): {hidden_diff:.10f}")
                    print(f"    Delta output vs HF norm input: {delta_vs_hf:.10f}")
                    print(f"    Self-check: our delta == our norm_input: {self_diff:.10f}")
                    # Find where the diff is
                    diff_map = (our_norm_hidden.float() - hf_norm_hidden_h0.float()).abs()
                    max_idx = diff_map.argmax()
                    t_idx = max_idx.item() // 128
                    d_idx = max_idx.item() % 128
                    print(f"    Max diff at [t={t_idx}, d={d_idx}]: ours={our_norm_hidden[t_idx, d_idx].item():.10e} HF={hf_norm_hidden_h0[t_idx, d_idx].item():.10e}")
                    print(f"    Our norm_hidden[0,:5]={our_norm_hidden[0,:5].float().tolist()}")
                    print(f"    HF  norm_hidden[0,:5]={hf_norm_hidden_h0[0,:5].float().tolist()}")
                # Z comparison
                hf_z_full = hf_intermediates["in_proj_z"]  # [1, 8, 8192]
                hf_z_reshaped = hf_z_full.reshape(8, 64, 128)  # [T, H, D]
                hf_z_h0 = hf_z_reshaped[:, 0, :]  # [8, 128]
                z_diff = (our_norm_gate.float() - hf_z_h0.float()).abs().max()
                print(f"    Norm input gate (z) diff: {z_diff:.6f}")

            # Use HF's actual norm output from hook
            hf_norm_full = hf_intermediates.get("norm")  # [B*T*H, D] = [512, 128]
            if hf_norm_full is not None:
                # HF reshapes [B, T, H, D] → [B*T*H, D], so head 0 = indices [0, 64, 128, ...]
                hf_norm_h0 = hf_norm_full[0::64, :]  # every 64th = head 0, all 8 timesteps → [8, 128]
                hf_norm_h0 = hf_norm_h0.unsqueeze(0)  # [1, 8, 128]
                norm_diff = (hf_norm_h0.float() - our_norm.float()).abs()
                print(f"\n    HF norm (head 0):  mean={hf_norm_h0.float().mean():.6f} max={hf_norm_h0.float().abs().max():.6f}")
                print(f"    Our norm (rank 0): mean={our_norm.float().mean():.6f} max={our_norm.float().abs().max():.6f}")
                print(f"    Norm diff:         max={norm_diff.max():.6f} mean={norm_diff.mean():.6f}")

                # Test: run our norm with HF's exact input → should match HF's output exactly
                hf_norm_input_h0 = hf_norm_input[0::64, :]  # [8, 128] — HF's exact delta rule output for head 0
                hf_z_for_norm = hf_intermediates["in_proj_z"].reshape(8, 64, 128)[:, 0, :]  # [8, 128] head 0 gate
                our_norm_with_hf_input = hf_deltanet.norm(hf_norm_input_h0, hf_z_for_norm)
                norm_hf_input_diff = (our_norm_with_hf_input.float() - hf_norm_h0.squeeze(0).float()).abs().max()
                print(f"    Our norm(HF's exact input) vs HF norm output: {norm_hf_input_diff:.10f}")

        # Compare final output
        print(f"\n  HF output:  mean={ref_out.float().mean():.6f} max={ref_out.float().abs().max():.6f}")
        print(f"  Our output: mean={sharded_out.float().mean():.6f} max={sharded_out.float().abs().max():.6f}")
        diff = (sharded_out.float() - ref_out.float()).abs()
        print(f"  Diff:       max={diff.max():.6f} mean={diff.mean():.6f}")

        # Save for comparison with Neuron TP test
        torch.save(sharded_out, os.path.join(debug_dir, "cpu_sharded_out.pt"))
        torch.save(ref_out, os.path.join(debug_dir, "hf_ref_out.pt"))

        # Load all ranks' out_proj dumps
        all_out_projs = []
        for r in range(world_size):
            path = os.path.join(debug_dir, f"rank{r}_after_out_proj.pt")
            if os.path.exists(path):
                all_out_projs.append(torch.load(path))
        if len(all_out_projs) == world_size:
            # Per-rank out_proj check: use bf16 matmul (same as model does)
            hf_out_weight_bf16 = hf_deltanet.out_proj.weight  # [4096, 8192] bf16

            # All-reduce check: sum all ranks' bf16 out_proj and compare to HF's full out_proj
            all_out_sum = sum(p.float() for p in all_out_projs)  # float32 sum of 64 bf16 partials
            # HF's out_proj: full norm [1,8,8192] @ weight[4096,8192].T in bf16
            all_norms = []
            for r in range(world_size):
                norm_path = os.path.join(debug_dir, f"rank{r}_after_norm.pt")
                if os.path.exists(norm_path):
                    all_norms.append(torch.load(norm_path))  # bf16
            if len(all_norms) == world_size:
                full_norm = torch.cat(all_norms, dim=-1)  # [1, 8, 8192] bf16
                hf_full_out = torch.nn.functional.linear(full_norm, hf_out_weight_bf16)  # bf16 matmul
                torch.save(hf_full_out, os.path.join(debug_dir, "hf_full_out_bf16.pt"))
                allreduce_vs_hf = (all_out_sum - hf_full_out.float()).abs()
                print(f"\n  === All-reduce vs HF full out_proj (bf16) ===")
                print(f"    Sum of 64 partials vs HF single matmul: max={allreduce_vs_hf.max():.6f} mean={allreduce_vs_hf.mean():.6f}")

                # Test: is sharded bf16 matmul + float32 sum == single bf16 matmul?
                sharded_sum = torch.zeros_like(hf_full_out.float())
                for r in range(world_size):
                    partial = torch.nn.functional.linear(all_norms[r], hf_out_weight_bf16[:, r*128:(r+1)*128])
                    sharded_sum += partial.float()
                sharded_vs_full = (sharded_sum - hf_full_out.float()).abs()
                print(f"    Sharded bf16 matmul + f32 sum vs full bf16 matmul: max={sharded_vs_full.max():.6f} mean={sharded_vs_full.mean():.6f}")
                torch.save(sharded_sum.to(torch.bfloat16), os.path.join(debug_dir, "cpu_sharded_bf16_sum.pt"))

                # Also test: both in float32
                full_norm_f32 = full_norm.float()
                weight_f32 = hf_out_weight_bf16.float()
                full_out_f32 = torch.nn.functional.linear(full_norm_f32, weight_f32)
                sharded_sum_f32 = torch.zeros_like(full_out_f32)
                for r in range(world_size):
                    partial_f32 = torch.nn.functional.linear(all_norms[r].float(), weight_f32[:, r*128:(r+1)*128])
                    sharded_sum_f32 += partial_f32
                f32_sharded_vs_full = (sharded_sum_f32 - full_out_f32).abs()
                print(f"    Float32 sharded vs float32 full: max={f32_sharded_vs_full.max():.10f} mean={f32_sharded_vs_full.mean():.10f}")

                # Float32 sharded sum → bf16 vs bf16 full matmul → bf16
                f32_sharded_bf16 = sharded_sum_f32.to(torch.bfloat16)
                bf16_full = hf_full_out  # already bf16
                f32_sharded_vs_bf16_full = (f32_sharded_bf16.float() - bf16_full.float()).abs()
                print(f"    Float32 sharded→bf16 vs bf16 full: max={f32_sharded_vs_bf16_full.max():.6f} mean={f32_sharded_vs_bf16_full.mean():.6f}")

                # bf16 full matmul vs HF ref_out (should be same since HF does same bf16 matmul)
                bf16_full_vs_hf = (bf16_full.float() - ref_out.float()).abs()
                print(f"    bf16 full matmul vs HF ref_out: max={bf16_full_vs_hf.max():.6f} mean={bf16_full_vs_hf.mean():.6f}")

                # Float32 sharded→bf16 vs our actual output
                f32_sharded_vs_our = (f32_sharded_bf16.float() - sharded_out.float()).abs()
                print(f"    Float32 sharded→bf16 vs our output: max={f32_sharded_vs_our.max():.6f} mean={f32_sharded_vs_our.mean():.6f}")

        rtol, atol = compute_tolerances(ref_out, dt, tp=True)
        torch.testing.assert_close(
            sharded_out.float(), ref_out.float(), rtol=rtol, atol=atol,
            msg=f"DeltaNet CPU sharded TP={world_size} differs from HF reference",
        )
    finally:
        executor.shutdown()


@pytest.mark.parametrize("world_size", [2, 4, 8, 16, 32, 64])
@pytest.mark.usefixtures("dist_cleanup")
def test_deltanet_tp(world_size):
    """Compare TP-sharded DeltaNet on Neuron against HF CPU reference."""
    dt = torch.bfloat16
    cpu_mode = envs.VLLM_NEURON_CPU_MODE

    # HF reference on CPU
    hf_deltanet = _get_hf_deltanet(dt)

    torch.manual_seed(42)
    x = torch.randn(1, 8, 4096, dtype=dt)

    with torch.no_grad():
        ref_out = hf_deltanet(x)

    def model_load():
        rank = dist.get_rank()

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 1})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)

        nxdi = Qwen3_5MoeGatedDeltaNet(config, layer_idx=0).eval()

        # Load weights using our actual weight loaders with rank
        _load_deltanet_weights(nxdi, rank=rank)

        if cpu_mode:
            return nxdi
        return torch.compile(nxdi.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load)

    try:
        executor.dispatch(x.squeeze(0).to(dt))
        outputs = executor.collect()

        # All ranks should produce same result (after all_reduce)
        for i in range(1, len(outputs)):
            torch.testing.assert_close(
                outputs[i], outputs[0], rtol=1e-3, atol=1e-3,
                msg=f"Rank {i} differs from rank 0",
            )

        nxdi_out = outputs[0].unsqueeze(0)
        rtol, atol = compute_tolerances(ref_out, dt, tp=True)
        diff = (nxdi_out.float() - ref_out.float()).abs()
        print(f"\n  === TP test results ===")
        print(f"    Neuron out: shape={list(nxdi_out.shape)} mean={nxdi_out.float().mean():.6f} max={nxdi_out.float().abs().max():.6f}")
        print(f"    HF ref:     shape={list(ref_out.shape)} mean={ref_out.float().mean():.6f} max={ref_out.float().abs().max():.6f}")
        print(f"    Diff:       max={diff.max():.6f} mean={diff.mean():.6f}")

        # Compare with CPU sharded output
        cpu_sharded_path = "/home/hnchn/debug_tensors/cpu_sharded_out.pt"
        if os.path.exists(cpu_sharded_path):
            cpu_out = torch.load(cpu_sharded_path)
            neuron_vs_cpu = (nxdi_out.float() - cpu_out.float()).abs()
            print(f"    CPU sharded: shape={list(cpu_out.shape)} mean={cpu_out.float().mean():.6f} max={cpu_out.float().abs().max():.6f}")
            print(f"    Neuron vs CPU sharded: max={neuron_vs_cpu.max():.6f} mean={neuron_vs_cpu.mean():.6f}")

        # Compare Neuron vs CPU bf16 full matmul (HF-style single unsharded bf16 matmul)
        hf_full_bf16_path = "/home/hnchn/debug_tensors/hf_full_out_bf16.pt"
        if os.path.exists(hf_full_bf16_path):
            hf_full_bf16 = torch.load(hf_full_bf16_path)
            neuron_vs_bf16_full = (nxdi_out.float() - hf_full_bf16.float()).abs()
            print(f"    HF bf16 full matmul: shape={list(hf_full_bf16.shape)} mean={hf_full_bf16.float().mean():.6f} max={hf_full_bf16.float().abs().max():.6f}")
            print(f"    Neuron vs bf16 full matmul: max={neuron_vs_bf16_full.max():.6f} mean={neuron_vs_bf16_full.mean():.6f}")

        # Compare Neuron vs CPU sharded bf16 matmul + f32 sum (same sharding, CPU bf16 matmul)
        cpu_bf16_sum_path = "/home/hnchn/debug_tensors/cpu_sharded_bf16_sum.pt"
        if os.path.exists(cpu_bf16_sum_path):
            cpu_bf16_sum = torch.load(cpu_bf16_sum_path)
            neuron_vs_cpu_bf16 = (nxdi_out.float() - cpu_bf16_sum.float()).abs()
            print(f"    CPU bf16 sharded sum: mean={cpu_bf16_sum.float().mean():.6f} max={cpu_bf16_sum.float().abs().max():.6f}")
            print(f"    Neuron vs CPU bf16 sharded sum: max={neuron_vs_cpu_bf16.max():.6f} mean={neuron_vs_cpu_bf16.mean():.6f}")

        print(f"    Tolerance:  rtol={rtol} atol={atol}")
        torch.testing.assert_close(
            nxdi_out.float(), ref_out.float(), rtol=rtol, atol=atol,
            msg=f"DeltaNet TP={world_size} differs from HF CPU reference",
        )
    finally:
        executor.shutdown()


# --- Single-core Neuron compilation tests ---


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("layer_idx", [0, 1, 2])
@pytest.mark.usefixtures("dist_cleanup")
def test_deltanet_vs_gpu(world_size, layer_idx):
    """Compare DeltaNet on Neuron against GPU HF reference using real intermediate inputs."""
    dt = torch.bfloat16
    # Latest dumps: real-prompt 4-layer prefill (includes per-layer input_norm_output and
    # deltanet_output captured by the prefill hooks in gpu/run_4layer_decode.py).
    gpu_dumps = "/home/hnchn/debug_tensors/gpu_dumps_decode/gpu/prefill_states"

    # Load GPU input (input_layernorm output = deltanet input)
    input_path = os.path.join(gpu_dumps, f"layer{layer_idx}_input_norm_output.pt")
    ref_output_path = os.path.join(gpu_dumps, f"layer{layer_idx}_deltanet_output.pt")

    if not os.path.exists(input_path) or not os.path.exists(ref_output_path):
        pytest.skip(f"GPU dumps not found at {gpu_dumps}")

    gpu_input = torch.load(input_path)  # [1, 8, 4096] bf16
    gpu_output = torch.load(ref_output_path)  # [1, 8, 4096] bf16
    print(f"\n  === DeltaNet layer {layer_idx} vs GPU ===")
    print(f"  GPU input: shape={list(gpu_input.shape)} max={gpu_input.float().abs().max():.6f}")
    print(f"  GPU output: shape={list(gpu_output.shape)} max={gpu_output.float().abs().max():.6f}")

    # Run our DeltaNet on Neuron with GPU's input
    def model_load():
        rank = dist.get_rank()

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = layer_idx + 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 1})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)

        nxdi = Qwen3_5MoeGatedDeltaNet(config, layer_idx=layer_idx).eval()
        _load_deltanet_weights(nxdi, rank=rank, layer_idx=layer_idx)

        return torch.compile(nxdi.to("neuron:0"), fullgraph=True, backend="vllm_neuron")

    executor = MPExecutor(world_size=world_size, model_load=model_load)

    try:
        executor.dispatch(gpu_input.squeeze(0).to(dt))
        outputs = executor.collect()

        neuron_out = outputs[0].unsqueeze(0)
        diff = (neuron_out.float() - gpu_output.float()).abs()
        gmax = gpu_output.float().abs().max()
        rel = (diff.max() / gmax).item() if gmax > 0 else float("inf")
        print(f"  Neuron out: shape={list(neuron_out.shape)} max={neuron_out.float().abs().max():.6f}")
        print(f"  Diff (Neuron vs GPU): rel_max={rel:.4f} max={diff.max():.6f} mean={diff.mean():.6f} "
              f"median={diff.flatten().median():.6f}")
        assert diff.max() < 1.0, f"DeltaNet layer{layer_idx} Neuron vs GPU diff too large: {diff.max():.6f}"
    finally:
        executor.shutdown()


# --- Single-core Neuron compilation tests ---

class DeltaRuleModule(nn.Module):
    def forward(self, query, key, value, g, beta):
        out, _state = _torch_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64)
        return out


class PreDeltaFullModule(nn.Module):
    """Full pre-delta + delta rule, matching model_bf16.py _forward_prefill."""
    def __init__(self, hidden_size=4096, key_dim=128, value_dim=128, num_k_heads=1, num_v_heads=1, kernel_size=4):
        super().__init__()
        conv_dim = key_dim * 2 + value_dim
        self.in_proj_qkv = nn.Linear(hidden_size, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden_size, value_dim, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size, groups=conv_dim, bias=False)
        self.A_log = nn.Parameter(torch.zeros(num_v_heads))
        self.dt_bias = nn.Parameter(torch.ones(num_v_heads))
        self.norm = Qwen3_5MoeRMSNormGated(value_dim // num_v_heads, eps=1e-6, dtype=torch.bfloat16)
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = key_dim // num_k_heads
        self.head_v_dim = value_dim // num_v_heads
        self.kernel_size = kernel_size
        self.conv_state = None
        self.recurrent_state = None

    def _init_states(self, B, device, dtype):
        if self.conv_state is None:
            self.conv_state = torch.zeros(B, self.key_dim * 2 + self.value_dim, self.kernel_size - 1, device=device, dtype=dtype)
        if self.recurrent_state is None:
            self.recurrent_state = torch.zeros(B, self.num_v_heads, self.head_k_dim, self.head_v_dim, device=device, dtype=torch.float32)

    def forward(self, hidden_states):
        B, T, _ = hidden_states.shape

        # Project
        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(B, T, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        # Causal conv1d
        mixed_qkv_t = mixed_qkv.transpose(1, 2)
        state_len = self.kernel_size - 1
        self._init_states(B, hidden_states.device, hidden_states.dtype)
        mixed_qkv_t = torch.cat([self.conv_state, mixed_qkv_t], dim=-1)
        self.conv_state.copy_(
            torch.nn.functional.pad(mixed_qkv.transpose(1, 2), (state_len - T, 0))[:, :, -state_len:]
            if T < state_len else mixed_qkv.transpose(1, 2)[:, :, -state_len:]
        )
        mixed_qkv_t = _torch_causal_conv1d(mixed_qkv_t, self.conv1d.weight.squeeze(1), T + state_len)
        mixed_qkv_conv = mixed_qkv_t[:, :, -T:].transpose(1, 2)

        # Split Q, K, V
        query = mixed_qkv_conv[:, :, :self.key_dim]
        key = mixed_qkv_conv[:, :, self.key_dim:self.key_dim * 2]
        value = mixed_qkv_conv[:, :, self.key_dim * 2:]
        query = query.reshape(B, T, self.num_k_heads, self.head_k_dim)
        key = key.reshape(B, T, self.num_k_heads, self.head_k_dim)
        value = value.reshape(B, T, self.num_v_heads, self.head_v_dim)

        # Gate and beta
        A = -self.A_log.float().exp()
        g = (torch.nn.functional.softplus(a.float() + self.dt_bias) * A).to(hidden_states.dtype)
        beta = torch.sigmoid(b)

        # Expand K heads
        if self.num_v_heads > self.num_k_heads:
            rep = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)

        # L2 normalize
        query = _l2norm(query.float()).to(hidden_states.dtype)
        key = _l2norm(key.float()).to(hidden_states.dtype)

        # Delta rule
        query_h = query.transpose(1, 2).contiguous()
        key_h = key.transpose(1, 2).contiguous()
        value_h = value.transpose(1, 2).contiguous()
        g_h = g.transpose(1, 2).unsqueeze(-1).contiguous()
        beta_h = beta.transpose(1, 2).unsqueeze(-1).contiguous()

        out, final_state = _torch_chunk_gated_delta_rule(
            query_h, key_h, value_h, g_h, beta_h, chunk_size=64,
            initial_state=self.recurrent_state, output_final_state=True,
        )
        self.recurrent_state = final_state.detach()

        # Gated output norm
        out = out.reshape(B * T, self.num_v_heads, self.head_v_dim)
        z_flat = z.reshape(B * T, self.num_v_heads, self.head_v_dim)
        normed = []
        for h in range(self.num_v_heads):
            normed.append(self.norm(out[:, h], z_flat[:, h]))
        out = torch.stack(normed, dim=1).reshape(B, T, self.value_dim)

        return out


@pytest.mark.parametrize("T", [8])
def test_delta_rule_neuron_vs_cpu(T):
    """Compare delta rule alone on Neuron (compiled) vs CPU."""
    B, H, Dk, Dv = 1, 1, 128, 128
    torch.manual_seed(42)

    query = torch.nn.functional.normalize(torch.randn(B, H, T, Dk, dtype=torch.bfloat16), dim=-1)
    key = torch.nn.functional.normalize(torch.randn(B, H, T, Dk, dtype=torch.bfloat16), dim=-1)
    value = torch.randn(B, H, T, Dv, dtype=torch.bfloat16) * 0.1
    g = -torch.rand(B, H, T, 1, dtype=torch.bfloat16) * 0.5
    beta = torch.sigmoid(torch.randn(B, H, T, 1, dtype=torch.bfloat16))

    module = DeltaRuleModule().eval()
    with torch.no_grad():
        cpu_out = module(query, key, value, g, beta)

    neuron_module = torch.compile(DeltaRuleModule().eval().to("neuron:0"), fullgraph=True, backend="vllm_neuron")
    with torch.no_grad():
        neuron_out = neuron_module(
            query.to("neuron:0"), key.to("neuron:0"), value.to("neuron:0"),
            g.to("neuron:0"), beta.to("neuron:0"),
        ).cpu()

    diff = (neuron_out.float() - cpu_out.float()).abs()
    print(f"\n  delta_rule T={T}: diff max={diff.max():.6f} mean={diff.mean():.6f}", flush=True)
    assert diff.max() < 1.0, f"Delta rule diff too large: {diff.max():.6f}"


@pytest.mark.parametrize("T", [8])
def test_full_deltanet_neuron_vs_cpu(T):
    """Full pre-delta + delta rule + norm on single Neuron core vs CPU."""
    torch.manual_seed(42)
    module = PreDeltaFullModule().to(torch.bfloat16).eval()
    x = torch.randn(1, T, 4096, dtype=torch.bfloat16)

    with torch.no_grad():
        cpu_out = module(x)

    neuron_module = torch.compile(
        PreDeltaFullModule().to(torch.bfloat16).eval().to("neuron:0"),
        fullgraph=True, backend="vllm_neuron",
    )
    for (n1, p1), (n2, p2) in zip(module.named_parameters(), neuron_module._orig_mod.named_parameters()):
        p2.data.copy_(p1.data)

    with torch.no_grad():
        neuron_out = neuron_module(x.to("neuron:0")).cpu()

    diff = (neuron_out.float() - cpu_out.float()).abs()
    print(f"\n  full_deltanet T={T}: CPU max={cpu_out.float().abs().max():.6f} Neuron max={neuron_out.float().abs().max():.6f} diff max={diff.max():.6f}", flush=True)
    assert diff.max() < 0.5, f"Full DeltaNet Neuron vs CPU diff too large: {diff.max():.6f}"
