# SPDX-License-Identifier: Apache-2.0
"""Factory for Qwen3.5 MoE model selection based on platform and configuration."""

import torch.nn as nn
from transformers import PretrainedConfig
from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeProcessingInfo
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder, Qwen3VLMultiModalProcessor
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.interfaces import (
    SupportsDisaggEncoder,
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
    SupportsMaxPixels,
    SupportsSpatialMerge,
)
from vllm_neuron.model.neuron_config import NeuronConfig, EncoderNeuronConfig
from vllm_neuron.model.qwen3_vl.factory import Qwen3VLForConditionalGeneration as _Qwen3VLFactory


class Qwen3_5MoeForCausalLM(nn.Module):
    """Factory for text-only Qwen3.5 MoE."""

    def __init__(self, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None) -> None:
        super().__init__()
        self._model = self._select_implementation(hf_config, neuron_config)

    def forward(self, *args, **kwargs):
        return self._model(*args, **kwargs)

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None) -> nn.Module:
        return cls._select_implementation(hf_config, neuron_config)

    @classmethod
    def _select_implementation(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None) -> nn.Module:
        cls._validate_config(neuron_config)
        from . import deltanet_mh_dispatch  # noqa: F401  (the multi-value-head DeltaNet decode kernel)
        from . import moe_stream_dispatch  # noqa: F401  (the streaming FP8 MoE decode kernel)
        from . import attn_rows_dispatch  # noqa: F401  (decode attention in chunks of 128 rows at head_dim > 128)
        from . import attn_q35_dispatch  # noqa: F401  (paged FP8 decode attention with K transposed, opt-in)
        from . import dn_state_write  # noqa: F401  (the prefill DeltaNet state write kernel)
        from . import fp8_gk_dispatch  # noqa: F401  (W8A16 experts in the decode giga kernel, opt-in)
        from .model_bf16 import Qwen3_5MoeForCausalLM as Model
        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(cls, neuron_config: NeuronConfig | None) -> None:
        quantization = neuron_config.quantization if neuron_config else None
        if quantization == "mxfp4":
            raise ValueError(
                "quantization='mxfp4' is not yet supported for Qwen3.5 MoE. "
                "Please use quantization='bf16' or leave unset."
            )


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5MoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5MoeForConditionalGeneration(
    nn.Module, SupportsSpatialMerge, SupportsMaxPixels, SupportsDisaggEncoder, SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
):
    """Factory for multimodal Qwen3.5 MoE (vision + text).

    The vision tower is the Qwen3-VL tower, so the vision token math (spatial merge, encoder budget, max_pixels) is
    the Qwen3-VL math. The runner reads it from these classmethods to size the encoder cache. The video placeholder
    is also the Qwen3-VL placeholder: timestamp text tokens and video_pad tokens alternate per frame pair, and only
    the video_pad positions get an embedding row."""

    get_vision_token_merge_factor = classmethod(_Qwen3VLFactory.get_vision_token_merge_factor.__func__)
    get_max_encoder_embed_budget = classmethod(_Qwen3VLFactory.get_max_encoder_embed_budget.__func__)
    get_encoder_cache_block_size = classmethod(_Qwen3VLFactory.get_encoder_cache_block_size.__func__)
    get_encoder_cache_blocks_needed = classmethod(_Qwen3VLFactory.get_encoder_cache_blocks_needed.__func__)
    get_max_pixels_token_count = classmethod(_Qwen3VLFactory.get_max_pixels_token_count.__func__)
    get_epd_kwargs = classmethod(_Qwen3VLFactory.get_epd_kwargs.__func__)
    get_placeholder_is_embed = classmethod(_Qwen3VLFactory.get_placeholder_is_embed.__func__)

    def __init__(
        self,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> None:
        super().__init__()
        self._model = self._select_implementation(hf_config, text_neuron_config, encoder_neuron_config)

    def forward(self, *args, **kwargs):
        return self._model(*args, **kwargs)

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        return cls._select_implementation(hf_config, text_neuron_config, encoder_neuron_config)

    @classmethod
    def _select_implementation(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> nn.Module:
        from . import deltanet_mh_dispatch  # noqa: F401  (the multi-value-head DeltaNet decode kernel)
        from . import moe_stream_dispatch  # noqa: F401  (the streaming FP8 MoE decode kernel)
        from . import attn_rows_dispatch  # noqa: F401  (decode attention in chunks of 128 rows at head_dim > 128)
        from . import attn_q35_dispatch  # noqa: F401  (paged FP8 decode attention with K transposed, opt-in)
        from . import dn_state_write  # noqa: F401  (the prefill DeltaNet state write kernel)
        from . import fp8_gk_dispatch  # noqa: F401  (W8A16 experts in the decode giga kernel, opt-in)

        if encoder_neuron_config is None:
            # No vision config → fall back to text-only CausalLM
            from .model_bf16 import Qwen3_5MoeForCausalLM as TextModel
            return TextModel.from_configs(hf_config, text_neuron_config)
        from .model_bf16 import Qwen3_5MoeForConditionalGeneration as Model
        return Model.from_configs(hf_config, text_neuron_config, encoder_neuron_config)
