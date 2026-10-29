# SPDX-License-Identifier: Apache-2.0
"""Defaults of the Qwen3.5 decode switches in envs.py (CPU).

The fused DeltaNet decode kernel, the decode-only fused fp32 MoE all-reduce, the LNC-1
decode attention row groups and the LNC-1 bf16 MoE block kernel are on by default. "0" turns
each one off. The trn2 bf16 stack's switches (decode: the giga kernel, its sequence-parallel residual, bf16 layer
all-reduces; prefill: GDN kernel, bf16 all-reduces, NKI norm, bf16 matmuls, router sharding, fused MoE all-reduce,
sequence-parallel prefill) are tristate: unset is on for the bf16 checkpoint and off for MXFP4 W4A4 (bf16_switch).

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


BF16_STACK = ["VLLM_NEURON_BACKEND_QWEN35_GK", "VLLM_NEURON_BACKEND_QWEN35_GK_SP",
              "VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16", "VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL",
              "VLLM_NEURON_BACKEND_QWEN35_PREFILL_AR_BF16", "VLLM_NEURON_BACKEND_QWEN35_PREFILL_NORM_KERNEL",
              "VLLM_NEURON_BACKEND_QWEN35_PREFILL_BF16_MM", "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_SP",
              "VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL", "VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP",
              "VLLM_NEURON_BACKEND_QWEN35_PREFILL_SHARED_DP"]


@pytest.mark.parametrize("value,bf16,mxfp4", [(None, True, False), ("0", False, False), ("1", True, True)])
@pytest.mark.parametrize("name", BF16_STACK)
def test_bf16_stack_switch_follows_the_checkpoint(monkeypatch, name, value, bf16, mxfp4):
    """Unset: on for the bf16 checkpoint, off for MXFP4 W4A4; 0 / 1 force the switch off / on for both."""
    import vllm_neuron.model.qwen3_5_moe.model_bf16 as mb

    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert getattr(envs, name) is (None if value is None else value == "1")
    monkeypatch.setattr(mb, "_BF16_CHECKPOINT", True)
    assert mb.bf16_switch(getattr(envs, name)) is bf16
    monkeypatch.setattr(mb, "_BF16_CHECKPOINT", False)
    assert mb.bf16_switch(getattr(envs, name)) is mxfp4


@pytest.mark.parametrize("value,bf16,mxfp4", [(None, 64, 129), ("128", 128, 128), ("200", 200, 200)])
def test_gdn_prefill_min_t_follows_the_checkpoint(monkeypatch, value, bf16, mxfp4):
    """VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_MIN_T: unset is 64 for the bf16 checkpoint and 129 for MXFP4 W4A4; a value
    wins for both."""
    import vllm_neuron.model.qwen3_5_moe.model_bf16 as mb

    name = "VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_MIN_T"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(mb, "_BF16_CHECKPOINT", True)
    assert mb.gdn_prefill_min_t() == bf16
    monkeypatch.setattr(mb, "_BF16_CHECKPOINT", False)
    assert mb.gdn_prefill_min_t() == mxfp4


@pytest.mark.parametrize("value,expected", [(None, False), ("0", False), ("1", True)])
def test_attn_kvdp_is_off_unless_set(monkeypatch, value, expected):
    """VLLM_NEURON_BACKEND_QWEN35_ATTN_KVDP (the giga kernel's KV data parallel decode attention) is opt-in."""
    name = "VLLM_NEURON_BACKEND_QWEN35_ATTN_KVDP"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert getattr(envs, name) is expected


@pytest.mark.parametrize("value,expected", [(None, False), ("0", False), ("1", True)])
def test_dn_state_vk_is_off_unless_set(monkeypatch, value, expected):
    """VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK (the transposed DeltaNet recurrent-state cache) is opt-in."""
    name = "VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert getattr(envs, name) is expected
