# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK's default (model_bf16.dn_state_vk_switch, CPU): unset, the S^T recurrent-state
cache is on for the bf16 checkpoint only where decode reads S^T natively (the DeltaNet decode layer kernel: LNC 1, its
switch on, one key and one value head per rank); at LNC 2 (Qwen3.6-35B TP32: +16 ms per decode step with it on), with the
layer kernel off, with more heads per rank and for MXFP4 W4A4 it is off. An explicit 0 / 1 wins everywhere. Through the real
Qwen3_5MoeGatedDeltaNet.__init__ on a fake TP group too (layer.state_vk).

Run:
    pytest test/models/qwen3_5_moe/test_dn_state_vk_default.py -v
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_dn_prior_state import _ckpt, _config, _module  # noqa: E402

from vllm_neuron.model.qwen3_5_moe import model_bf16  # noqa: E402

VK = "VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK"
LK = "VLLM_NEURON_BACKEND_QWEN35_DN_LAYER_KERNEL"


@pytest.fixture
def bf16(monkeypatch):
    monkeypatch.setattr(model_bf16, "_BF16_CHECKPOINT", True)
    for f in (VK, LK):
        monkeypatch.delenv(f, raising=False)
    return monkeypatch


@pytest.mark.parametrize("lnc, want", [("1", True), ("2", False)])
def test_default_follows_lnc(bf16, lnc, want):
    bf16.setenv("NEURON_LOGICAL_NC_CONFIG", lnc)
    assert model_bf16.dn_state_vk_switch(1, 1) is want


def test_default_off_without_the_layer_kernel_or_with_more_heads(bf16):
    bf16.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    assert model_bf16.dn_state_vk_switch(1, 1)
    assert not model_bf16.dn_state_vk_switch(1, 2) and not model_bf16.dn_state_vk_switch(2, 1)
    bf16.setenv(LK, "0")
    assert not model_bf16.dn_state_vk_switch(1, 1)


def test_default_off_for_mxfp4(monkeypatch):
    monkeypatch.setattr(model_bf16, "_BF16_CHECKPOINT", False)
    for f in (VK, LK):
        monkeypatch.delenv(f, raising=False)
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    assert not model_bf16.dn_state_vk_switch(1, 1)


@pytest.mark.parametrize("lnc", ["1", "2"])
def test_explicit_value_wins(bf16, lnc):
    bf16.setenv("NEURON_LOGICAL_NC_CONFIG", lnc)
    bf16.setenv(VK, "1")
    assert model_bf16.dn_state_vk_switch(1, 1) and model_bf16.dn_state_vk_switch(2, 2)
    bf16.setenv(VK, "0")
    assert not model_bf16.dn_state_vk_switch(1, 1)


@pytest.mark.parametrize("lnc, want", [("1", True), ("2", False)])
def test_layer_init_uses_the_switch(bf16, lnc, want):
    """The real __init__ (1 key / 1 value head per rank on the fake TP group) sets state_vk from the switch."""
    bf16.setenv("NEURON_LOGICAL_NC_CONFIG", lnc)
    la = _module(bf16, _config(64, 16, 16, torch.float32), _ckpt(64, 16, 16), torch.float32)
    assert la.num_k_heads_per_rank == 1 and la.num_v_heads_per_rank == 1
    assert la.state_vk is want
