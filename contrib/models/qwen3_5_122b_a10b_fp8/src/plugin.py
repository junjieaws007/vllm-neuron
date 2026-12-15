# SPDX-License-Identifier: Apache-2.0
"""``vllm.general_plugins`` entry point of the Qwen3.5 MoE contrib model.

vLLM runs ``register()`` in every process it starts (front end, engine core, each Neuron worker). It applies the plugin
changes of this folder (``core_patch.install``). One of them adds ``Qwen3_5MoeForConditionalGeneration`` and
``Qwen3_5MoeForCausalLM`` to the vllm-neuron model list (``vllm_neuron.model.registry.get_models``), as for the models
that ship in the plugin: vLLM validates the config with its own class for the architecture, and vllm-neuron builds the
Neuron model from the list.
"""


def register() -> None:
    """Apply the plugin changes. Safe to call more than once."""
    from . import core_patch

    core_patch.install()
