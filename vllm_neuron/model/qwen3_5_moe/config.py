# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 MoE Configuration."""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class Qwen3_5MoeConfig:
    """Configuration for Qwen3.5 MoE model.

    Key differences from Qwen3 MoE:
    - 512 routed experts (10 active) + 1 shared expert per layer
    - Hybrid attention: 3:1 linear_attention (Gated DeltaNet) / full_attention
    - Larger vocab (248320 vs 151936)
    - shared_expert_intermediate_size field
    - layer_types list for hybrid attention
    """

    vocab_size: int = 248320
    hidden_size: int = 4096
    num_hidden_layers: int = 60
    num_attention_heads: int = 32
    num_key_value_heads: int | None = 2
    head_dim: int | None = None
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 1024
    shared_expert_intermediate_size: int = 1024
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    rope_scaling: dict | None = None
    partial_rotary_factor: float = 0.25
    mrope_section: list = None
    max_position_embeddings: int = 32768
    norm_topk_prob: bool = True
    torch_dtype: torch.dtype = torch.bfloat16

    # Hybrid attention config
    layer_types: list[str] | None = None
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 64

    # "float8_e4m3fn": routed expert weights are block-wise FP8 in HBM (a checkpoint from convert_fp8.py --mode neuron:
    # fused experts halved into the e4m3 range plus [E, rows/128, cols/128] fp32 block scales). None: bf16 experts.
    expert_weight_dtype: str | None = None

    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None

    # Vision/multimodal token IDs (from top-level HF config)
    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    spatial_merge_size: int = 2

    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.layer_types is None:
            # Default 3:1 pattern: 3 linear_attention + 1 full_attention
            self.layer_types = []
            for i in range(self.num_hidden_layers):
                if (i + 1) % 4 == 0:
                    self.layer_types.append("full_attention")
                else:
                    self.layer_types.append("linear_attention")
        elif len(self.layer_types) > self.num_hidden_layers:
            self.layer_types = self.layer_types[: self.num_hidden_layers]

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        # Capture top-level multimodal fields before switching to text_config
        top_level_fields = {}
        if isinstance(hf_config, PretrainedConfig):
            for key in ("image_token_id", "video_token_id", "vision_start_token_id",
                        "vision_end_token_id"):
                if hasattr(hf_config, key):
                    top_level_fields[key] = getattr(hf_config, key)
            if hasattr(hf_config, "vision_config") and hf_config.vision_config is not None:
                vc = hf_config.vision_config
                if hasattr(vc, "spatial_merge_size"):
                    top_level_fields["spatial_merge_size"] = vc.spatial_merge_size

        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            # Handle nested text_config for multimodal configs
            if hasattr(hf_config, "text_config") and hf_config.text_config is not None:
                hf_config = hf_config.text_config
            if (
                hasattr(hf_config, "quantization_config")
                and hf_config.quantization_config is None
            ):
                delattr(hf_config, "quantization_config")
                config_dict = hf_config.to_dict()
                hf_config.quantization_config = None
            else:
                config_dict = hf_config.to_dict()
        else:
            config_dict = hf_config

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}
        # Extract partial_rotary_factor from rope_parameters if present
        rope_params = config_dict.get("rope_parameters", {})
        if rope_params and "partial_rotary_factor" in rope_params:
            filtered_dict.setdefault("partial_rotary_factor", rope_params["partial_rotary_factor"])
        if rope_params and "rope_theta" in rope_params:
            filtered_dict.setdefault("rope_theta", rope_params["rope_theta"])
        if rope_params and "mrope_section" in rope_params:
            filtered_dict.setdefault("mrope_section", rope_params["mrope_section"])
        # Merge top-level multimodal fields (not in text_config)
        for k, v in top_level_fields.items():
            if k in field_names:
                filtered_dict.setdefault(k, v)

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)
