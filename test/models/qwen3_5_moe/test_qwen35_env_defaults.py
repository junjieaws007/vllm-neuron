# SPDX-License-Identifier: Apache-2.0
"""Defaults of the Qwen3.5 decode switches in envs.py (CPU).

The fused DeltaNet decode kernel, the decode-only fused fp32 MoE all-reduce, the LNC-1
decode attention row groups and the LNC-1 bf16 MoE block kernel are on by default. "0" turns
each one off. The trn2 bf16 stack's switches (decode: the giga kernel, its sequence-parallel residual, bf16 layer
all-reduces; prefill: GDN kernel, bf16 all-reduces, NKI norm, bf16 matmuls, router sharding, fused MoE all-reduce,
sequence-parallel prefill) are tristate: unset is on for the bf16 checkpoint and off for MXFP4 W4A4 (bf16_switch). The
DeltaNet prefill prologue kernel's default is on for the bf16 checkpoint of Qwen3.5-397B-A17B's shape only.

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
              "VLLM_NEURON_BACKEND_QWEN35_PREFILL_SHARED_DP", "VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK",
              "VLLM_NEURON_BACKEND_QWEN35_ATTN_KVDP", "VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_STATE_LOCALS",
              "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_KERNEL"]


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


# (hidden size, DeltaNet key heads, value heads) of the two bf16 models this model file serves, and their key / value
# heads per rank (Qwen3_5MoeGatedDeltaNet.__init__: one of each at these TP worlds)
QWEN35_397B_DN = (4096, 16, 64)  # Qwen3.5-397B-A17B on trn2 at TP128 (config.json text_config)
QWEN36_35B_DN = (2048, 16, 32)  # Qwen3.6-35B-A3B at TP32 (514 in_proj columns per rank: 1-column b and a)


def _deltanet(hidden, nk, nv):
    """A Qwen3_5MoeGatedDeltaNet with the attributes its prefill prologue gate reads (no process group needed)."""
    import torch.nn as nn
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet

    dn = Qwen3_5MoeGatedDeltaNet.__new__(Qwen3_5MoeGatedDeltaNet)
    nn.Module.__init__(dn)
    dn.hidden_size, dn.num_k_heads, dn.num_v_heads = hidden, nk, nv
    dn.num_k_heads_per_rank, dn.num_v_heads_per_rank = 1, 1
    return dn


@pytest.mark.parametrize("value,on_397b,on_35b", [(None, True, False), ("0", False, False), ("1", True, True)])
def test_dn_prologue_default_is_scoped_to_the_397b_shape(monkeypatch, value, on_397b, on_35b):
    """VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE unset: on for the bf16 checkpoint of Qwen3.5-397B-A17B's DeltaNet
    shape only. Qwen3.6-35B-A3B (same model file; its accuracy gate has not run with the prologue) and MXFP4 W4A4
    resolve off. "0" / "1" force it for all. Checked on the layers' own gate (_prefill_dn_prologue) at a 2048-token
    prefill row, where every other condition of the gate holds for both models."""
    import vllm_neuron.model.qwen3_5_moe.model_bf16 as mb

    name = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE"
    for flag in ("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL", name):
        monkeypatch.delenv(flag, raising=False)
    if value is not None:
        monkeypatch.setenv(name, value)
    assert envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE is (None if value is None else value == "1")
    big, small = _deltanet(*QWEN35_397B_DN), _deltanet(*QWEN36_35B_DN)
    monkeypatch.setattr(mb, "_BF16_CHECKPOINT", True)
    assert big._prefill_dn_prologue(2048, None) is on_397b
    assert small._prefill_dn_prologue(2048, None) is on_35b
    monkeypatch.setattr(mb, "_BF16_CHECKPOINT", False)  # MXFP4 W4A4: the GDN prefill kernel's own default is off
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL", "1")
    assert big._prefill_dn_prologue(2048, None) is (value == "1")


@pytest.mark.parametrize("sbuf_w", [True, False])
@pytest.mark.parametrize("bf16", [True, False])
@pytest.mark.parametrize("value", [None, "0", "1"])
def test_gk_router_after_mix_follows_the_checkpoint_and_nkilib(monkeypatch, caplog, value, bf16, sbuf_w):
    """VLLM_NEURON_BACKEND_QWEN35_GK_ROUTER_AFTER_MIX (the giga kernel loads the router weight after the mixer partial):
    unset, on for the bf16 checkpoint only when the installed nkilib router_topk takes the weight in SBUF; 0 / 1 force
    it. The decision and its reason are logged."""
    import logging

    import vllm_neuron.model.qwen3_5_moe.model_bf16 as mb
    import vllm_neuron.model.qwen3_5_moe.moe_block_common as mbc

    name = "VLLM_NEURON_BACKEND_QWEN35_GK_ROUTER_AFTER_MIX"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert getattr(envs, name) is (None if value is None else value == "1")
    monkeypatch.setattr(mb, "_BF16_CHECKPOINT", bf16)
    monkeypatch.setattr(mbc, "router_topk_takes_sbuf_w", lambda: sbuf_w)
    monkeypatch.setattr(mb, "_ROUTER_AFTER_MIX_LOGGED", set())
    with caplog.at_level(logging.INFO, logger=mb.logger.name):
        on = mb.gk_router_after_mix()
    assert on is ((value == "1") if value is not None else (bf16 and sbuf_w))
    assert f"router-after-mix {'on' if on else 'off'}" in caplog.text
    if value is None and bf16 and not sbuf_w:
        assert "nkilib router_topk lacks SBUF weight" in caplog.text


def test_router_topk_sbuf_w_probe_reads_the_installed_kernel():
    """The probe looks for router_topk's SBUF-weight branch in the installed kernel's source, not a version string."""
    import inspect

    import vllm_neuron.model.qwen3_5_moe.moe_block_common as mbc

    src = inspect.getsource(mbc._router_topk_module)
    assert mbc.router_topk_takes_sbuf_w() is mbc.router_topk_source_takes_sbuf_w(src)
    without = src.replace(mbc._ROUTER_SBUF_W_CHECK, "w_input_in_sbuf_unsupported")
    assert not mbc.router_topk_source_takes_sbuf_w(without)
    assert mbc.router_topk_source_takes_sbuf_w(without + "\n    w_input_in_sbuf = " + mbc._ROUTER_SBUF_W_CHECK + "\n")


def test_router_after_mix_is_resolved_at_model_init_not_in_the_decode_graph():
    """The giga kernel's decode step (_gk_decode, traced by Dynamo) reads Qwen3_5MoeModel.router_after_mix, set in
    __init__: calling gk_router_after_mix in the graph made Dynamo trace the nkilib source probe and failed the trace
    (trn2 60L b128 short: "Parallel trace fork failed")."""
    import inspect

    import vllm_neuron.model.qwen3_5_moe.model_bf16 as mb

    assert "gk_router_after_mix(" not in inspect.getsource(mb.Qwen3_5MoeModel._gk_decode)
    assert "self.router_after_mix" in inspect.getsource(mb.Qwen3_5MoeModel._gk_decode)
    assert "self.router_after_mix = gk_router_after_mix()" in inspect.getsource(mb.Qwen3_5MoeModel.__init__)
