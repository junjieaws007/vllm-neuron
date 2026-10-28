# SPDX-License-Identifier: Apache-2.0
"""model_bf16.unloaded_parameters (CPU): load_weights loads with strict=False and then raises if any parameter is still on the
meta device. The helper lists exactly those parameters, nested ones included, and nothing once they are assigned.

Run:
    pytest test/models/qwen3_5_moe/test_unloaded_parameters.py -v
"""
import torch
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import unloaded_parameters


def _model():
    with torch.device("meta"):
        m = nn.Sequential(nn.Linear(4, 4), nn.Sequential(nn.Linear(4, 2, bias=False)))
    return m


def test_lists_the_parameters_left_on_meta():
    m = _model()
    assert unloaded_parameters(m) == ["0.weight", "0.bias", "1.0.weight"]
    m.load_state_dict({"0.weight": torch.zeros(4, 4), "0.bias": torch.zeros(4)}, strict=False, assign=True)
    assert unloaded_parameters(m) == ["1.0.weight"]
    m.load_state_dict({"1.0.weight": torch.zeros(2, 4)}, strict=False, assign=True)
    assert unloaded_parameters(m) == []
