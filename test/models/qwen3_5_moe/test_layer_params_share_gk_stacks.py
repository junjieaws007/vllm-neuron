# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_LAYER_PARAMS_SHARE_GK_STACKS (CPU; unset: on for bf16):
Qwen3_5MoeForCausalLM.share_layer_params_with_gk_stacks makes each layer's parameters views of the decode GK stacks
(bf16: the non-expert stacks), using the model's GK_STACKS paths.

- every matching layer parameter shares storage with stack[i], keeps its values, the call returns the bytes freed, and a
  second call frees nothing;
- a stack held in another dtype than its parameter (dn_w_out: bf16 stack, fp32 parameter) stays a copy;
- stacks over one layer type (DeltaNet, attention) map stack row j to the j-th layer of that type.

Run:
    pytest test/models/qwen3_5_moe/test_layer_params_share_gk_stacks.py -v
"""
import types

import torch
from torch import nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeForCausalLM

KEYS = ["in_norm", "moe_router", "moe_sh_gu", "dn_w_in", "dn_w_out", "at_qkv"]
SHAPES = {"in_norm": (8,), "moe_router": (8, 6), "moe_sh_gu": (8, 4), "dn_w_in": (8, 5), "dn_w_out": (3, 8),
          "at_qkv": (8, 7)}


def _model(n_layers=4):
    torch.manual_seed(0)
    gk = Qwen3_5MoeForCausalLM.GK_STACKS
    inner = nn.Module()
    inner.layers = nn.ModuleList()
    for i in range(n_layers):
        layer = nn.Module()
        layer.layer_type = "full_attention" if i % 4 == 3 else "linear_attention"
        inner.layers.append(layer)
    per_layer = {}
    for key in KEYS:
        ltype, path, *stack_dtype = gk[key]
        mod_path, name = path.rsplit(".", 1)
        idx = [i for i, layer in enumerate(inner.layers) if ltype is None or layer.layer_type == ltype]
        dtype = torch.float32 if key == "dn_w_out" else torch.bfloat16
        ts = []
        for i in idx:
            mod = inner.layers[i]
            for part in mod_path.split("."):
                if not hasattr(mod, part):
                    mod.add_module(part, nn.Module())
                mod = getattr(mod, part)
            t = torch.randn(SHAPES[key]).to(dtype)
            setattr(mod, name, nn.Parameter(t, requires_grad=False))
            ts.append(t.clone())
        per_layer[key] = (idx, path, ts)
        stack = torch.stack(ts).to(stack_dtype[0] if stack_dtype else dtype)
        inner.register_buffer(f"gk_{key}", stack, persistent=False)
    model = types.SimpleNamespace(model=inner, GK_STACKS=gk, gk_stack_keys=lambda: KEYS)
    return model, per_layer


def test_layer_params_become_views_of_the_stacks():
    model, per_layer = _model()
    shared = [k for k in KEYS if k != "dn_w_out"]
    want = sum(t.numel() * t.element_size() for k in shared for t in per_layer[k][2])
    assert Qwen3_5MoeForCausalLM.share_layer_params_with_gk_stacks(model) == want
    for key in KEYS:
        idx, path, ts = per_layer[key]
        stack = getattr(model.model, f"gk_{key}")
        for j, i in enumerate(idx):
            p = model.model.layers[i].get_parameter(path)
            assert torch.equal(p, ts[j]), (key, i)
            same = p.data_ptr() == stack[j].data_ptr()
            assert same == (key != "dn_w_out"), (key, i)  # dn_w_out: fp32 parameter, bf16 stack -> stays a copy
            assert isinstance(p, nn.Parameter) and not p.requires_grad
    assert Qwen3_5MoeForCausalLM.share_layer_params_with_gk_stacks(model) == 0
