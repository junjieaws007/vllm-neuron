# SPDX-License-Identifier: Apache-2.0
"""Factory for Qwen3.5 MoE model selection based on platform and configuration."""

import torch.nn as nn
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig, EncoderNeuronConfig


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


class Qwen3_5MoeForConditionalGeneration(nn.Module):
    """Factory for multimodal Qwen3.5 MoE (vision + text)."""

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
        if encoder_neuron_config is None:
            # No vision config → fall back to text-only CausalLM
            from .model_bf16 import Qwen3_5MoeForCausalLM as TextModel
            return TextModel.from_configs(hf_config, text_neuron_config)
        from .model_bf16 import Qwen3_5MoeForConditionalGeneration as Model
        return Model.from_configs(hf_config, text_neuron_config, encoder_neuron_config)
