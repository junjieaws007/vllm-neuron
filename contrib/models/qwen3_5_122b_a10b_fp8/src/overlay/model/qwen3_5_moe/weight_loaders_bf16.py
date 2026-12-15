# SPDX-License-Identifier: Apache-2.0
"""Weight loaders for Qwen3.5 MoE BF16 checkpoint format.

Qwen3.5 MoE checkpoints store:
  Routed experts:
  - model.layers.{L}.mlp.experts.{E}.gate_proj.weight: [I, H]
  - model.layers.{L}.mlp.experts.{E}.up_proj.weight: [I, H]
  - model.layers.{L}.mlp.experts.{E}.down_proj.weight: [H, I]

  Shared expert:
  - model.layers.{L}.mlp.shared_expert.gate_proj.weight: [I_shared, H]
  - model.layers.{L}.mlp.shared_expert.up_proj.weight: [I_shared, H]
  - model.layers.{L}.mlp.shared_expert.down_proj.weight: [H, I_shared]

These loaders handle fusing gate+up, TP sharding on intermediate dim,
and EP filtering of routed experts.
"""

import torch

from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader


def expert_gate_up_weight_loader(
    num_experts: int,
    shard_size: int,
    num_shards: int,
    fused: bool = False,
    ep_start: int | None = None,
    ep_end: int | None = None,
) -> SafetensorsWeightLoader:
    """Load and fuse gate_proj + up_proj for all routed experts with TP sharding.

    If fused=False: expects slices = [gate_0, ..., gate_{E-1}, up_0, ..., up_{E-1}].
    If fused=True: expects slices = [single tensor of shape [E, 2*I, H]].
    Returns [E, H, I*2/TP] (transposed for parameter layout).

    If ep_start/ep_end are set, slices directly from safetensor (avoids reading all experts).
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        tp_rank = rank % num_shards
        half = shard_size // 2
        start = tp_rank * half
        end = start + half

        if fused:
            # Single fused tensor: [E, 2*I, H]
            assert len(slices) == 1
            if ep_start is not None:
                # Direct slice: only read our experts from safetensor
                full = slices[0][ep_start:ep_end]  # [num_local, 2*I, H]
            else:
                full = slices[0][:]  # load full tensor
            # full shape: [num_local, 2*I, H] — split into gate and up
            I_full = full.shape[1] // 2
            gate_all = full[:, :I_full, :]   # [E, I, H]
            up_all = full[:, I_full:, :]     # [E, I, H]
            gate_shard = gate_all[:, start:end, :]  # [E, I/TP, H]
            up_shard = up_all[:, start:end, :]      # [E, I/TP, H]
            # Fuse: [E, I*2/TP, H] then transpose to [E, H, I*2/TP]
            fused_shard = torch.cat([gate_shard, up_shard], dim=1)  # [E, I*2/TP, H]
            return fused_shard.transpose(1, 2).contiguous()  # [E, H, I*2/TP]
        else:
            assert len(slices) == 2 * num_experts
            gate_slices = slices[:num_experts]
            up_slices = slices[num_experts:]

            result = []
            for i in range(num_experts):
                gate = gate_slices[i][start:end, :]
                up = up_slices[i][start:end, :]
                result.append(torch.cat([gate, up], dim=0).T.contiguous())

            return torch.stack(result, dim=0)  # [E, H, I*2/TP]

    return SafetensorsWeightLoader(transform=transform)


def expert_down_weight_loader(
    num_experts: int,
    shard_size: int,
    num_shards: int,
    fused: bool = False,
    ep_start: int | None = None,
    ep_end: int | None = None,
) -> SafetensorsWeightLoader:
    """Load down_proj for all routed experts with TP sharding.

    If fused=False: expects slices = [down_0, ..., down_{E-1}].
    If fused=True: expects slices = [single tensor of shape [E, H, I]].
    Returns [E, I/TP, H] (transposed for parameter layout).

    If ep_start/ep_end are set, slices directly from safetensor (avoids reading all experts).
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        tp_rank = rank % num_shards
        start = tp_rank * shard_size
        end = start + shard_size

        if fused:
            assert len(slices) == 1
            if ep_start is not None:
                # Direct slice: only read our experts from safetensor
                shard = slices[0][ep_start:ep_end, :, start:end]  # [num_local, H, I/TP]
            else:
                full = slices[0][:]  # [E, H, I]
                shard = full[:, :, start:end]  # [E, H, I/TP]
            return shard.transpose(1, 2).contiguous()  # [E, I/TP, H]
        else:
            assert len(slices) == num_experts
            result = []
            for i in range(num_experts):
                down = slices[i][:, start:end]
                result.append(down.T.contiguous())
            return torch.stack(result, dim=0)  # [E, I/TP, H]

    return SafetensorsWeightLoader(transform=transform)


def shared_expert_gate_up_weight_loader(
    shard_size: int,
    num_shards: int,
) -> SafetensorsWeightLoader:
    """Load and fuse gate_proj + up_proj for the shared expert with TP sharding.

    Expects slices = [gate, up].
    Returns [H, I_shared*2/TP] (transposed for parameter layout).
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 2
        gate = slices[0]  # [I_shared, H]
        up = slices[1]  # [I_shared, H]

        tp_rank = rank % num_shards
        half = shard_size // 2
        start = tp_rank * half
        end = start + half

        gate = gate[start:end, :]
        up = up[start:end, :]
        # [I_shared*2/TP, H] -> transpose to [H, I_shared*2/TP]
        return torch.cat([gate, up], dim=0).T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def shared_expert_down_weight_loader(
    shard_size: int,
    num_shards: int,
) -> SafetensorsWeightLoader:
    """Load down_proj for the shared expert with TP sharding.

    Expects slices = [down].
    Returns [I_shared/TP, H] (transposed for parameter layout).
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1
        down = slices[0]  # [H, I_shared]

        tp_rank = rank % num_shards
        start = tp_rank * shard_size
        end = start + shard_size

        # [H, I_shared/TP] -> transpose to [I_shared/TP, H]
        return down[:, start:end].T.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def _k_head_rows(rank: int, num_shards: int, num_k_heads: int, head_k_dim: int) -> tuple[int, int]:
    """The Q / K checkpoint rows [k0, k1) of a rank's K heads. num_shards: the number of V shards (the TP world).
    num_shards <= num_k_heads: each rank holds num_k_heads / num_shards K heads. Else each rank holds one K head, and
    num_shards / num_k_heads consecutive ranks share it."""
    if num_shards <= num_k_heads:
        assert num_k_heads % num_shards == 0, (num_k_heads, num_shards)
        per = num_k_heads // num_shards
        return rank * per * head_k_dim, (rank + 1) * per * head_k_dim
    k = rank * num_k_heads // num_shards
    return k * head_k_dim, (k + 1) * head_k_dim


def deltanet_qkv_weight_loader(
    key_dim: int,
    num_k_heads: int,
    head_k_dim: int,
    value_dim_per_rank: int,
) -> SafetensorsWeightLoader:
    """Load DeltaNet fused QKV projection with K-head replication.

    Checkpoint layout: [Q(key_dim) | K(key_dim) | V(value_dim), hidden]
    Q and K are replicated across ranks sharing the same K head.
    V is evenly sharded across all ranks.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        full = slices[0][:]  # [conv_dim, hidden]
        q_full = full[:key_dim, :]
        k_full = full[key_dim:key_dim * 2, :]
        v_full = full[key_dim * 2:, :]

        k0, k1 = _k_head_rows(rank, len(v_full) // value_dim_per_rank, num_k_heads, head_k_dim)
        q_shard = q_full[k0:k1, :]
        k_shard = k_full[k0:k1, :]

        v_start = rank * value_dim_per_rank
        v_shard = v_full[v_start:v_start + value_dim_per_rank, :]

        return torch.cat([q_shard, k_shard, v_shard], dim=0)

    return SafetensorsWeightLoader(transform=transform)


def deltanet_conv_weight_loader(
    key_dim: int,
    num_k_heads: int,
    head_k_dim: int,
    value_dim_per_rank: int,
) -> SafetensorsWeightLoader:
    """Load DeltaNet conv1d weight with K-head replication.

    Checkpoint layout: [conv_dim, 1, kernel_size]
    Same replication logic as deltanet_qkv_weight_loader.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        full = slices[0][:]  # [conv_dim, 1, kernel_size]
        q_full = full[:key_dim, :, :]
        k_full = full[key_dim:key_dim * 2, :, :]
        v_full = full[key_dim * 2:, :, :]

        k0, k1 = _k_head_rows(rank, len(v_full) // value_dim_per_rank, num_k_heads, head_k_dim)
        q_shard = q_full[k0:k1, :, :]
        k_shard = k_full[k0:k1, :, :]

        v_start = rank * value_dim_per_rank
        v_shard = v_full[v_start:v_start + value_dim_per_rank, :, :]

        return torch.cat([q_shard, k_shard, v_shard], dim=0)

    return SafetensorsWeightLoader(transform=transform)
