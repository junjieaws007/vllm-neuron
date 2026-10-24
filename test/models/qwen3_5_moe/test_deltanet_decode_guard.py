# SPDX-License-Identifier: Apache-2.0
"""Eligibility check of the fused GatedDeltaNet decode kernel (CPU).

Qwen3_5MoeGatedDeltaNet._can_use_nki_deltanet_decode must select the kernel only when NKI
kernels can run and the shape is one that the kernel supports: one key head and one value head
per rank, head dims <= 128, and <= 128 rows. In all other cases _forward_decode uses the XLA path.

Run:
    VLLM_NEURON_CPU_MODE=1 pytest test/models/qwen3_5_moe/test_deltanet_decode_guard.py -v
"""
import pytest
import torch
import torch.nn as nn

import vllm_neuron.model.qwen3_5_moe.model_bf16 as model_bf16
from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet

FLAG = "VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_KERNEL"


def _deltanet(k_heads=1, v_heads=1, head_k_dim=128, head_v_dim=128):
    """Make a GatedDeltaNet with only the state that the eligibility check reads."""
    la = Qwen3_5MoeGatedDeltaNet.__new__(Qwen3_5MoeGatedDeltaNet)
    nn.Module.__init__(la)
    la.num_k_heads_per_rank = k_heads
    la.num_v_heads_per_rank = v_heads
    la.head_k_dim = head_k_dim
    la.head_v_dim = head_v_dim
    return la


@pytest.fixture
def kernels_can_run(monkeypatch):
    monkeypatch.setattr(model_bf16, "can_run_kernel", lambda x: True)


def test_cpu_mode_uses_the_xla_path(monkeypatch):
    """With the flag on, a CPU-mode run (no NKI simulator) must not select the kernel."""
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    monkeypatch.delenv("NKI_SIMULATOR", raising=False)
    assert not _deltanet()._can_use_nki_deltanet_decode(torch.zeros(128, 1, 8), 128)


def test_disabled_nki_kernels_use_the_xla_path(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv("VLLM_NEURON_DISABLE_NKI_KERNELS", "1")
    assert not _deltanet()._can_use_nki_deltanet_decode(torch.zeros(128, 1, 8), 128)


@pytest.mark.usefixtures("kernels_can_run")
@pytest.mark.parametrize("rows", [1, 64, 128])
def test_supported_shape_selects_the_kernel(monkeypatch, rows):
    monkeypatch.setenv(FLAG, "1")
    assert _deltanet()._can_use_nki_deltanet_decode(torch.zeros(rows, 1, 8), rows)


@pytest.mark.usefixtures("kernels_can_run")
def test_flag_off_uses_the_xla_path(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    assert not _deltanet()._can_use_nki_deltanet_decode(torch.zeros(128, 1, 8), 128)


@pytest.mark.usefixtures("kernels_can_run")
@pytest.mark.parametrize(
    "kwargs,rows",
    [
        (dict(k_heads=2, v_heads=2), 128),  # TP < 16: more than one head per rank
        (dict(v_heads=2), 128),
        (dict(head_k_dim=256), 128),
        (dict(), 256),  # more rows than partitions
    ],
    ids=["heads2", "v_heads2", "head_k_dim256", "rows256"],
)
def test_unsupported_shape_uses_the_xla_path(monkeypatch, kwargs, rows):
    monkeypatch.setenv(FLAG, "1")
    assert not _deltanet(**kwargs)._can_use_nki_deltanet_decode(torch.zeros(rows, 1, 8), rows)
