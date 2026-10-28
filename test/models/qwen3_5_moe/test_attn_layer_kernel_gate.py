# SPDX-License-Identifier: Apache-2.0
"""Qwen3_5MoeDecoderLayer._use_attn_layer_kernel (CPU): the LNC-1 attention decode layer kernel (and so the decode giga
kernel) needs at least 2 rows per attention row group. At one row per group (decode bucket 4 at G = 4) the kernel's
row-group transpose fails neuronx-cc ISA validation (is_valid_s3d3_mm in attn_layer_kernel._rows_transposed, on trn2 and
trn3), so that bucket takes the per-op path; buckets 8..128 keep the kernel.

Run:
    pytest test/models/qwen3_5_moe/test_attn_layer_kernel_gate.py -v
"""
import types

import pytest
import torch
import torch.nn as nn

import vllm_neuron.model.qwen3_5_moe.model_bf16 as mb

H, G, LAYER = 64, 4, 3


def _layer():
    group = object()
    layer = mb.Qwen3_5MoeDecoderLayer.__new__(mb.Qwen3_5MoeDecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_idx = LAYER
    layer.self_attn = types.SimpleNamespace(num_attn_row_groups=G, num_attention_heads_per_rank=1,
                                            num_key_value_heads_per_rank=1, attn_group=group, tp_group=group)
    layer.mlp = types.SimpleNamespace(experts=types.SimpleNamespace(quantization="bf16", moe_group=group,
                                                                    _use_bf16_moe_block=lambda x: True))
    return layer


def _meta(n, max_query_len=1):
    return {f"layers.{LAYER}.self_attn": {"max_query_len": max_query_len, "decode_token_threshold": 1,
                                          "block_table_tensor": torch.zeros(n, 4, dtype=torch.int32)}}


@pytest.mark.parametrize("n,expected", [(4, False), (8, True), (16, True), (64, True), (128, True), (6, False)])
def test_the_attention_layer_kernel_needs_two_rows_per_row_group(monkeypatch, n, expected):
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_ATTN_LAYER_KERNEL", raising=False)  # unset: on for bf16
    monkeypatch.setattr(mb, "get_logical_nc_config", lambda: 1)
    monkeypatch.setattr(mb, "can_run_kernel", lambda x: True)
    x = torch.zeros(n, H, dtype=torch.bfloat16)
    assert _layer()._use_attn_layer_kernel(x, _meta(n)) is expected


def test_prefill_steps_never_take_the_decode_kernel(monkeypatch):
    monkeypatch.setattr(mb, "get_logical_nc_config", lambda: 1)
    monkeypatch.setattr(mb, "can_run_kernel", lambda x: True)
    x = torch.zeros(128, H, dtype=torch.bfloat16)
    assert _layer()._use_attn_layer_kernel(x, _meta(128, max_query_len=64)) is False
