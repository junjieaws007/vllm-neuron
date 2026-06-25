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


def _load_deltanet_weights(deltanet: Qwen3_5MoeGatedDeltaNet, rank: int):
    """Load weights into our DeltaNet using the actual weight loaders from safetensors."""
    index_path = os.path.join(MODEL_PATH, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    prefix = "model.language_model.layers.0.linear_attn"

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
        shards.append(deltanet.in_proj_z.weight.data.clone())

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

    # Run our sharded version
    def model_load():
        rank = dist.get_rank()

        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 1})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)

        deltanet = Qwen3_5MoeGatedDeltaNet(config, layer_idx=0).to(dt).eval()
        _load_deltanet_weights(deltanet, rank=rank)
        return deltanet

    executor = MPExecutor(world_size=world_size, model_load=model_load, device="cpu")

    try:
        executor.dispatch(x.squeeze(0).to(dt))
        outputs = executor.collect()

        for i in range(1, len(outputs)):
            torch.testing.assert_close(
                outputs[i], outputs[0], rtol=1e-3, atol=1e-3,
                msg=f"CPU sharded: Rank {i} differs from rank 0",
            )

        sharded_out = outputs[0].unsqueeze(0)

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
            hf_q_expanded = hf_conv_q.repeat_interleave(4, dim=2)  # [1, 8, 64, 128]
            hf_k_expanded = hf_conv_k.repeat_interleave(4, dim=2)

            # L2 norm
            def l2norm(x, dim=-1, eps=1e-6):
                return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
            hf_q_norm = l2norm(hf_q_expanded.float())
            hf_k_norm = l2norm(hf_k_expanded.float())
            hf_v_float = hf_conv_v.float()

            # Gate and beta from HF hooks
            hf_a = hf_intermediates["in_proj_a"]  # [1, 8, 64]
            hf_b = hf_intermediates["in_proj_b"]  # [1, 8, 64]
            hf_A_log = hf_deltanet.A_log.float()
            hf_dt_bias = hf_deltanet.dt_bias.float()
            hf_A = -hf_A_log.exp()
            hf_g = (torch.nn.functional.softplus(hf_a.float() + hf_dt_bias) * hf_A)  # [1, 8, 64]
            hf_beta = torch.sigmoid(hf_b.float())

            # Run delta rule for head 0 only (matches rank 0's single V-head)
            # head 0: query[..., 0, :], key[..., 0, :], value[..., 0, :], g[..., 0], beta[..., 0]
            Dk = 128
            Dv = 128
            scale = Dk ** -0.5
            q_h0 = hf_q_norm[:, :, 0, :] * scale  # [1, 8, 128]
            k_h0 = hf_k_norm[:, :, 0, :]
            v_h0 = hf_v_float[:, :, 0, :]
            g_h0 = hf_g[:, :, 0]  # [1, 8]
            beta_h0 = hf_beta[:, :, 0].float()

            state = torch.zeros(1, Dk, Dv)
            hf_outs = []
            for t in range(8):
                g_t = g_h0[:, t].exp().unsqueeze(-1).unsqueeze(-1)  # [1, 1, 1]
                state = state * g_t
                k_t = k_h0[:, t, :]  # [1, 128]
                v_t = v_h0[:, t, :]  # [1, 128]
                b_t = beta_h0[:, t].unsqueeze(-1)  # [1, 1]
                kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)  # [1, 128]
                delta = (v_t - kv_mem) * b_t
                state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
                q_t = q_h0[:, t, :]
                out_t = (state * q_t.unsqueeze(-1)).sum(dim=-2)
                hf_outs.append(out_t)
            hf_delta_h0 = torch.stack(hf_outs, dim=1)  # [1, 8, 128]

            our_delta_flat = our_delta.reshape(1, 8, 128)  # [1, 8, 128]
            delta_diff = (hf_delta_h0.float() - our_delta_flat.float()).abs()
            print(f"\n    HF delta rule (head 0):  mean={hf_delta_h0.mean():.6f} max={hf_delta_h0.abs().max():.6f}")
            print(f"    Our delta rule (rank 0): mean={our_delta_flat.float().mean():.6f} max={our_delta_flat.float().abs().max():.6f}")
            print(f"    Delta rule diff:         max={delta_diff.max():.6f} mean={delta_diff.mean():.6f}")

        # Compare norm output
        rank0_norm_path = os.path.join(debug_dir, "rank0_after_norm.pt")
        if os.path.exists(rank0_norm_path):
            our_norm = torch.load(rank0_norm_path)  # [1, 8, 128]
            # Compute HF's gated norm for head 0
            # norm(delta_out) * silu(z)
            hf_norm_weight = hf_deltanet.norm.weight.float()  # [128]
            hf_z_full = hf_intermediates["in_proj_z"]  # [1, 8, 8192]
            hf_z_h0 = hf_z_full[:, :, :128].float()  # head 0's z
            x = hf_delta_h0.float()  # [1, 8, 128]
            var = x.pow(2).mean(-1, keepdim=True)
            x_normed = x * torch.rsqrt(var + 1e-6)
            x_normed = hf_norm_weight * x_normed
            hf_norm_out = x_normed * torch.nn.functional.silu(hf_z_h0)
            hf_norm_out = hf_norm_out.to(torch.bfloat16)

            norm_diff = (hf_norm_out.float() - our_norm.float()).abs()
            print(f"\n    HF norm (head 0):  mean={hf_norm_out.float().mean():.6f} max={hf_norm_out.float().abs().max():.6f}")
            print(f"    Our norm (rank 0): mean={our_norm.float().mean():.6f} max={our_norm.float().abs().max():.6f}")
            print(f"    Norm diff:         max={norm_diff.max():.6f} mean={norm_diff.mean():.6f}")

        # Compare out_proj
        rank0_outproj_path = os.path.join(debug_dir, "rank0_after_out_proj.pt")
        if os.path.exists(rank0_outproj_path):
            our_outproj = torch.load(rank0_outproj_path)  # [1, 8, 4096]
            # HF out_proj for head 0: out_proj maps [value_dim, hidden] → we need [128, 4096] slice
            hf_out_weight = hf_deltanet.out_proj.weight.float()  # [4096, 8192]
            hf_outproj_h0 = torch.nn.functional.linear(hf_norm_out.float(), hf_out_weight[:, :128])
            hf_outproj_h0 = hf_outproj_h0.to(torch.bfloat16)

            outproj_diff = (hf_outproj_h0.float() - our_outproj.float()).abs()
            print(f"\n    HF out_proj (head 0):  mean={hf_outproj_h0.float().mean():.6f} max={hf_outproj_h0.float().abs().max():.6f}")
            print(f"    Our out_proj (rank 0): mean={our_outproj.float().mean():.6f} max={our_outproj.float().abs().max():.6f}")
            print(f"    Out_proj diff:         max={outproj_diff.max():.6f} mean={outproj_diff.mean():.6f}")

        # Compare final output
        print(f"\n  HF output:  mean={ref_out.float().mean():.6f} max={ref_out.float().abs().max():.6f}")
        print(f"  Our output: mean={sharded_out.float().mean():.6f} max={sharded_out.float().abs().max():.6f}")
        diff = (sharded_out.float() - ref_out.float()).abs()
        print(f"  Diff:       max={diff.max():.6f} mean={diff.mean():.6f}")

        # Verify all_reduce: manually sum all ranks' out_proj
        all_out_projs = []
        for r in range(world_size):
            path = os.path.join(debug_dir, f"rank{r}_after_out_proj.pt")
            if os.path.exists(path):
                all_out_projs.append(torch.load(path))
        if len(all_out_projs) == world_size:
            manual_sum = sum(t.float() for t in all_out_projs)
            allreduce_diff = (manual_sum - sharded_out.float()).abs()
            hf_vs_sum = (manual_sum - ref_out.float()).abs()
            print(f"\n  === All-reduce verification ===")
            print(f"    Manual sum of 64 out_projs: mean={manual_sum.mean():.6f} max={manual_sum.abs().max():.6f}")
            print(f"    Sum vs all_reduce output:   max={allreduce_diff.max():.6f}")
            print(f"    Sum vs HF output:           max={hf_vs_sum.max():.6f} mean={hf_vs_sum.mean():.6f}")

            # Compare individual ranks against HF expected
            # HF out_proj: full_norm_out[B,T,8192] @ weight[4096,8192].T
            # Rank i should produce: norm_out_head_i[B,T,128] @ weight[4096, i*128:(i+1)*128].T
            # Recompute HF's per-head out_proj for a few ranks
            hf_out_weight = hf_deltanet.out_proj.weight.float()  # [4096, 8192]
            print(f"\n  === Per-rank out_proj check ===")
            for r in [0, 1, 15, 16, 32, 63]:
                rank_out = all_out_projs[r].float()
                # Load rank's norm output and compute expected out_proj
                norm_path = os.path.join(debug_dir, f"rank{r}_after_norm.pt")
                if os.path.exists(norm_path):
                    rank_norm = torch.load(norm_path).float()  # [1, 8, 128]
                    expected_slice = hf_out_weight[:, r*128:(r+1)*128]  # [4096, 128]
                    expected_out = torch.nn.functional.linear(rank_norm, expected_slice)  # [1, 8, 4096]
                    rank_diff = (expected_out - rank_out).abs()
                    print(f"    rank {r:2d}: out_proj_diff max={rank_diff.max():.6f} | out max={rank_out.abs().max():.6f} expected max={expected_out.abs().max():.6f}")
                else:
                    print(f"    rank {r:2d}: out mean={rank_out.mean():.6f} max={rank_out.abs().max():.6f} (no norm saved)")

            # Concat all ranks' norm outputs → apply full HF weight → compare to HF output
            all_norms = []
            for r in range(world_size):
                norm_path = os.path.join(debug_dir, f"rank{r}_after_norm.pt")
                if os.path.exists(norm_path):
                    all_norms.append(torch.load(norm_path).float())
            if len(all_norms) == world_size:
                full_norm = torch.cat(all_norms, dim=-1)  # [1, 8, 8192]
                full_out = torch.nn.functional.linear(full_norm, hf_out_weight)
                full_vs_hf = (full_out - ref_out.float()).abs()
                full_vs_sum = (full_out - manual_sum).abs()
                print(f"\n  === Full reconstruction check ===")
                print(f"    Concat norms → full out_proj: max={full_out.abs().max():.6f}")
                print(f"    Full out vs HF:               max={full_vs_hf.max():.6f} mean={full_vs_hf.mean():.6f}")
                print(f"    Full out vs rank sum:         max={full_vs_sum.max():.6f}")

                # Compare rank 16 norm vs HF head 16 norm
                print(f"\n  === Rank 16 vs HF head 16 ===")
                rank16_norm = all_norms[16]  # [1, 8, 128]
                # Compute HF head 16 delta rule + norm
                # Head 16 uses K-head 0 (16%16=0), V-head 16
                hf_conv_q16 = hf_conv_out[:, :, 0*128:(0+1)*128]  # K-head 0 Q (same as rank 0)
                hf_conv_k16 = hf_conv_out[:, :, 2048+0*128:2048+(0+1)*128]  # K-head 0 K
                hf_conv_v16 = hf_conv_out[:, :, 4096+16*128:4096+17*128]  # V-head 16

                def l2n(x, dim=-1, eps=1e-6):
                    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)

                q16 = l2n(hf_conv_q16.float()) * (128 ** -0.5)
                k16 = l2n(hf_conv_k16.float())
                v16 = hf_conv_v16.float()
                g16 = hf_g[:, :, 16].float()  # [1, 8]
                beta16 = hf_beta[:, :, 16].float()

                state16 = torch.zeros(1, 128, 128)
                outs16 = []
                for t in range(8):
                    g_t = g16[:, t].exp().unsqueeze(-1).unsqueeze(-1)
                    state16 = state16 * g_t
                    k_t = k16[:, t, :]
                    v_t = v16[:, t, :]
                    b_t = beta16[:, t].unsqueeze(-1)
                    kv_mem = (state16 * k_t.unsqueeze(-1)).sum(dim=-2)
                    delta = (v_t - kv_mem) * b_t
                    state16 = state16 + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
                    q_t = q16[:, t, :]
                    out_t = (state16 * q_t.unsqueeze(-1)).sum(dim=-2)
                    outs16.append(out_t)
                hf_delta_h16 = torch.stack(outs16, dim=1)  # [1, 8, 128]

                # Rank 16's delta output
                rank16_delta_path = os.path.join(debug_dir, "rank16_after_delta_rule.pt")
                if os.path.exists(rank16_delta_path):
                    our_delta16 = torch.load(rank16_delta_path).reshape(1, 8, 128).float()
                    delta16_diff = (hf_delta_h16 - our_delta16).abs()
                    print(f"    Delta rule: HF max={hf_delta_h16.abs().max():.6f} Ours max={our_delta16.abs().max():.6f} diff max={delta16_diff.max():.6f}")

                # HF norm for head 16
                hf_z16 = hf_intermediates["in_proj_z"][:, :, 16*128:17*128].float()
                x16 = hf_delta_h16
                var16 = x16.pow(2).mean(-1, keepdim=True)
                x16_normed = x16 * torch.rsqrt(var16 + 1e-6)
                hf_norm_weight_f = hf_deltanet.norm.weight.float()
                hf_norm16 = (hf_norm_weight_f * x16_normed) * torch.nn.functional.silu(hf_z16)
                hf_norm16 = hf_norm16.to(torch.bfloat16).float()

                norm16_diff = (hf_norm16 - rank16_norm).abs()
                print(f"    Norm:       HF max={hf_norm16.abs().max():.6f} Ours max={rank16_norm.abs().max():.6f} diff max={norm16_diff.max():.6f}")

                # Check rank 23 (worst head) — K-head 7, V-head 23
                print(f"\n  === Rank 23 vs HF head 23 (K-head 7) ===")
                rank23_delta_path = os.path.join(debug_dir, "rank23_after_delta_rule.pt")
                rank23_conv_path = os.path.join(debug_dir, "rank23_after_conv.pt")
                if os.path.exists(rank23_conv_path):
                    our_conv23 = torch.load(rank23_conv_path).float()  # [1, 8, 384]
                    # HF head 23: K-head 7 (23%16=7), V-head 23
                    hf_conv_q23 = hf_conv_out[:, :, 7*128:(7+1)*128]  # K-head 7 Q
                    hf_conv_k23 = hf_conv_out[:, :, 2048+7*128:2048+(7+1)*128]  # K-head 7 K
                    hf_conv_v23 = hf_conv_out[:, :, 4096+23*128:4096+24*128]  # V-head 23
                    hf_conv_rank23 = torch.cat([hf_conv_q23, hf_conv_k23, hf_conv_v23], dim=-1)
                    conv23_diff = (hf_conv_rank23.float() - our_conv23).abs()
                    print(f"    Conv diff: max={conv23_diff.max():.6f}")

                if os.path.exists(rank23_delta_path):
                    our_delta23 = torch.load(rank23_delta_path).reshape(1, 8, 128).float()
                    # Compute HF delta rule for head 23
                    q23 = l2n(hf_conv_out[:, :, 7*128:8*128].float()) * (128 ** -0.5)
                    k23 = l2n(hf_conv_out[:, :, 2048+7*128:2048+8*128].float())
                    v23 = hf_conv_out[:, :, 4096+23*128:4096+24*128].float()
                    g23 = hf_g[:, :, 23].float()
                    beta23 = hf_beta[:, :, 23].float()

                    state23 = torch.zeros(1, 128, 128)
                    outs23 = []
                    for t in range(8):
                        g_t = g23[:, t].exp().unsqueeze(-1).unsqueeze(-1)
                        state23 = state23 * g_t
                        k_t = k23[:, t, :]
                        v_t = v23[:, t, :]
                        b_t = beta23[:, t].unsqueeze(-1)
                        kv_mem = (state23 * k_t.unsqueeze(-1)).sum(dim=-2)
                        delta = (v_t - kv_mem) * b_t
                        state23 = state23 + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
                        q_t = q23[:, t, :]
                        out_t = (state23 * q_t.unsqueeze(-1)).sum(dim=-2)
                        outs23.append(out_t)
                    hf_delta_h23 = torch.stack(outs23, dim=1)

                    delta23_diff = (hf_delta_h23 - our_delta23).abs()
                    print(f"    Delta rule: HF max={hf_delta_h23.abs().max():.6f} Ours max={our_delta23.abs().max():.6f} diff max={delta23_diff.max():.6f}")

                    # Norm
                    rank23_norm = all_norms[23] if len(all_norms) > 23 else None
                    if rank23_norm is not None:
                        hf_z23 = hf_intermediates["in_proj_z"][:, :, 23*128:24*128].float()
                        x23 = hf_delta_h23
                        var23 = x23.pow(2).mean(-1, keepdim=True)
                        x23_normed = x23 * torch.rsqrt(var23 + 1e-6)
                        hf_norm_weight_f = hf_deltanet.norm.weight.float()
                        hf_norm23 = (hf_norm_weight_f * x23_normed) * torch.nn.functional.silu(hf_z23)
                        hf_norm23_bf16 = hf_norm23.to(torch.bfloat16).float()
                        norm23_diff = (hf_norm23_bf16 - rank23_norm.float()).abs()
                        print(f"    Norm:       HF max={hf_norm23_bf16.abs().max():.6f} Ours max={rank23_norm.float().abs().max():.6f} diff max={norm23_diff.max():.6f}")

            # Direct comparison: our concat norms vs HF's actual input to out_proj
            hf_out_proj_input = hf_intermediates.get("out_proj_input")
            if hf_out_proj_input is not None and len(all_norms) == world_size:
                hf_full_norm = hf_out_proj_input.float().reshape(1, 8, -1)  # [1, 8, 8192]
                our_full_norm = torch.cat(all_norms, dim=-1).float()  # [1, 8, 8192]
                norm_total_diff = (hf_full_norm - our_full_norm).abs()
                print(f"\n  === Full norm vector comparison (before out_proj) ===")
                print(f"    HF:   shape={list(hf_full_norm.shape)} max={hf_full_norm.abs().max():.6f} mean={hf_full_norm.mean():.6f}")
                print(f"    Ours: shape={list(our_full_norm.shape)} max={our_full_norm.abs().max():.6f} mean={our_full_norm.mean():.6f}")
                print(f"    Diff: max={norm_total_diff.max():.6f} mean={norm_total_diff.mean():.6f}")
                # Per-head max diff
                per_head_max = norm_total_diff.reshape(1, 8, 64, 128).max(dim=-1).values.max(dim=1).values[0]  # [64]
                worst_idx = per_head_max.topk(5)
                print(f"    Worst heads: ", end="")
                for val, idx in zip(worst_idx.values, worst_idx.indices):
                    print(f"head{idx.item()}={val.item():.4f} ", end="")
                print()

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

        nxdi = Qwen3_5MoeGatedDeltaNet(config, layer_idx=0).to(dt).eval()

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
        print(f"    Tolerance:  rtol={rtol} atol={atol}")
        torch.testing.assert_close(
            nxdi_out.float(), ref_out.float(), rtol=rtol, atol=atol,
            msg=f"DeltaNet TP={world_size} differs from HF CPU reference",
        )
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
