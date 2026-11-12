# SPDX-License-Identifier: Apache-2.0
"""param_bytes_report (VLLM_NEURON_BACKEND_QWEN35_LOG_PARAM_BYTES): bytes by name group with the layer index folded, a
storage shared by a parameter and a view (bind_eplb_views, GK stack views) counted once.

Run:
    pytest test/models/qwen3_5_moe/test_param_bytes_report.py -v
"""
import torch
from torch import nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import param_bytes_report


def test_groups_layers_and_counts_shared_storage_once():
    m = nn.Module()
    m.layers = nn.ModuleList()
    for _ in range(3):
        layer = nn.Module()
        layer.w = nn.Parameter(torch.zeros(4, 8))  # 128 B
        m.layers.append(layer)
    stack = torch.zeros(5, 16, dtype=torch.bfloat16)  # 160 B
    m.register_buffer("gk_stack", stack, persistent=False)
    m.view = nn.Parameter(stack[1:3], requires_grad=False)  # same storage as gk_stack
    m.meta = nn.Parameter(torch.empty(1000, device="meta"))  # not on a device: skipped
    out = param_bytes_report(m)
    assert out[0] == f"total {(3 * 128 + 160) / 2**30:.3f} GiB in 4 storages"
    rows = {line.split("MiB")[1].strip(): float(line.split("MiB")[0]) for line in out[1:]}
    assert set(rows) == {"layers.*.w", "gk_stack"} or set(rows) == {"layers.*.w", "view"}
    assert abs(rows["layers.*.w"] - 3 * 128 / 2**20) < 0.05
