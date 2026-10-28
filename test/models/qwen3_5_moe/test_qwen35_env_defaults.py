# SPDX-License-Identifier: Apache-2.0
"""Defaults of the Qwen3.5 decode switches in envs.py (CPU).

The fused DeltaNet decode kernel, the decode-only fused fp32 MoE all-reduce, the LNC-1
decode attention row groups and the LNC-1 bf16 MoE block kernel are on by default. "0" turns
each one off. The giga kernel's sequence-parallel residual is opt-in. The prefill switches (GDN kernel, bf16
all-reduces, NKI norm, bf16 matmuls, router sharding, fused MoE all-reduce, sequence-parallel prefill) are off unless
set to 1.

Run:
    pytest test/models/qwen3_5_moe/test_qwen35_env_defaults.py -v
"""
import pytest

from vllm_neuron import envs

DEFAULT_ON = [
    "VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_KERNEL",
    "VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR",
    "VLLM_NEURON_BACKEND_QWEN35_ATTN_ROW_GROUPS",
    "VLLM_NEURON_BACKEND_QWEN35_BF16_MOE_BLOCK",
]


@pytest.mark.parametrize("name", DEFAULT_ON)
def test_switch_is_on_when_unset(monkeypatch, name):
    monkeypatch.delenv(name, raising=False)
    assert getattr(envs, name) is True


@pytest.mark.parametrize("name", DEFAULT_ON)
@pytest.mark.parametrize("value,expected", [("0", False), ("1", True)])
def test_switch_follows_the_environment(monkeypatch, name, value, expected):
    monkeypatch.setenv(name, value)
    assert getattr(envs, name) is expected


@pytest.mark.parametrize("name", ["VLLM_NEURON_BACKEND_QWEN35_DN_LAYER_KERNEL",
                                  "VLLM_NEURON_BACKEND_QWEN35_ATTN_LAYER_KERNEL",
                                  "VLLM_NEURON_BACKEND_QWEN35_GK_STACKS"])
def test_layer_kernel_switch_follows_the_checkpoint(monkeypatch, name):
    """A decode layer kernel switch unset: on for bf16, off for MXFP4 W4A4. "0" / "1" force it for both."""
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import layer_kernel_switch

    monkeypatch.delenv(name, raising=False)
    assert getattr(envs, name) is None
    assert layer_kernel_switch(getattr(envs, name), mxfp4=False) is True
    assert layer_kernel_switch(getattr(envs, name), mxfp4=True) is False
    for value, expected in (("0", False), ("1", True)):
        monkeypatch.setenv(name, value)
        assert layer_kernel_switch(getattr(envs, name), mxfp4=False) is expected
        assert layer_kernel_switch(getattr(envs, name), mxfp4=True) is expected


@pytest.mark.parametrize("value,expected", [(None, False), ("0", False), ("1", True)])
def test_gk_sp_is_opt_in(monkeypatch, value, expected):
    """VLLM_NEURON_BACKEND_QWEN35_GK_SP (the giga kernel's sequence-parallel residual) is off unless set."""
    name = "VLLM_NEURON_BACKEND_QWEN35_GK_SP"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert getattr(envs, name) is expected


@pytest.mark.parametrize("value,expected", [(None, False), ("0", False), ("1", True)])
@pytest.mark.parametrize("name", ["VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL",
                                  "VLLM_NEURON_BACKEND_QWEN35_PREFILL_AR_BF16",
                                  "VLLM_NEURON_BACKEND_QWEN35_PREFILL_NORM_KERNEL",
                                  "VLLM_NEURON_BACKEND_QWEN35_PREFILL_BF16_MM",
                                  "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_SP",
                                  "VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL",
                                  "VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP"])
def test_prefill_switches_are_opt_in(monkeypatch, name, value, expected):
    """The prefill switches (GDN kernel, bf16 all-reduces, NKI norm, bf16 matmuls, router sharding, fused MoE
    all-reduce, sequence-parallel prefill) are off unless set."""
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert getattr(envs, name) is expected
