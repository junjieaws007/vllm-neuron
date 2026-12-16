# SPDX-License-Identifier: Apache-2.0
"""W8A16 routed experts in the Qwen3.5 decode giga kernel at LNC-1 (scene 1): FP8 experts with per-output-channel
scales (expert_weight_dtype float8_e4m3fn_channel) run fp8_moe_block.fp8_moe_fn instead of the bf16 MoE block.

VLLM_NEURON_BACKEND_QWEN35_FP8_GK=1 (off by default) patches, from outside model_bf16.py / qwen35_gk.py (their traced
lines do not move, so the bf16 compile caches stay valid):
  - qwen35_gk.make_qwen35_decode_gk: the bf16-checkpoint kernel takes four expert slots per layer (wgu_<l>, sgu_<l>,
    wd_<l>, sd_<l>);
  - qwen35_gk._layer_moe_fn: a layer with four expert tensors runs fp8_moe_fn;
  - Qwen3_5MoeModel._gk_decode: the same source with the scale slots added to the experts (one line, rebuilt with
    exec from inspect.getsource, so it follows the original).
"""

import inspect
import linecache
import os
import textwrap

import nki

from . import model_bf16, qwen35_gk
from .fp8_moe_block import fp8_moe_fn

_ON = os.environ.get("VLLM_NEURON_BACKEND_QWEN35_FP8_GK", "0") == "1"
_KERNELS = {}
_ORIG_MAKE = qwen35_gk.make_qwen35_decode_gk
_ORIG_MOE_FN = qwen35_gk._layer_moe_fn


def make_qwen35_decode_gk_fp8(layer_types, bf16=False):
    """qwen35_gk.make_qwen35_decode_gk with the FP8 expert slots (bf16=True: the non-MXFP4 checkpoint)."""
    if not bf16:
        return _ORIG_MAKE(layer_types, bf16)
    layer_types = tuple(layer_types)
    if layer_types in _KERNELS:
        return _KERNELS[layer_types]
    g = qwen35_gk
    n_dn, n_at = layer_types.count("dn"), layer_types.count("attn")
    conv = [f"conv_{i}" for i in range(n_dn)]
    rec = [f"rec_{i}" for i in range(n_dn)]
    kk = [f"k_{j}" for j in range(n_at)]
    vv = [f"v_{j}" for j in range(n_at)]
    ek = [f"{k}_{li}" for li in range(len(layer_types)) for k in ("wgu", "sgu", "wd", "sd")]
    wkeys = g.gk_all_keys(True) + (g.DN_KEYS if n_dn else ()) + (g.AT_KEYS if n_at else ())
    params = ["x", *wkeys, *g.STEP_KEYS, *conv, *rec, *kk, *vv, *ek]
    step_keys = g.STEP_KEYS + g.KVDP_KEYS
    experts = "[" + ", ".join(f"({', '.join(ek[4 * li:4 * li + 4])})" for li in range(len(layer_types))) + "]"
    src = (
        f"def qwen35_decode_gk({', '.join(params)}, sp_row=None, dv_full=None, tp_mesh=None, v_mesh=None, "
        f"softmax_scale=1.0, top_k=10, ar_bf16=False, sp=False, kv_mesh=None, kv_a2a=True, state_vk=False, "
        f"router_after_mix=False, "
        f"{', '.join(f'{k}=None' for k in g.KVDP_KEYS)}):\n"
        f"    return _gk_body(LAYER_TYPES, x, dict({', '.join(f'{k}={k}' for k in wkeys)}), "
        f"dict({', '.join(f'{k}={k}' for k in step_keys)}), [{', '.join(conv)}], [{', '.join(rec)}], "
        f"[{', '.join(kk)}], [{', '.join(vv)}], {experts}, dv_full, tp_mesh, v_mesh, softmax_scale, top_k, ar_bf16, "
        f"sp, sp_row, kv_mesh, kv_a2a, state_vk, router_after_mix)\n"
    )
    fname = f"<qwen35_decode_gk {len(layer_types)}L fp8 {abs(hash(layer_types)):x}>"
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns = {"_gk_body": g._gk_body, "LAYER_TYPES": layer_types}
    exec(compile(src, fname, "exec"), ns)
    kernel = nki.jit(ns["qwen35_decode_gk"])
    _KERNELS[layer_types] = kernel
    return kernel


def _layer_moe_fn_fp8(w, step, experts, li, top_k):
    if experts is not None and len(experts[li]) == 4:
        lids = step["local_ids"]
        E_L = experts[li][0].shape[0]
        return fp8_moe_fn(w["post_g3"][li], w["router_w"][li], lids, *experts[li],
                          *(w[k][li] for k in ("sh_gu", "sh_d", "sh_g")), top_k,
                          lid_offset=li * E_L if lids.shape[1] > E_L else 0)
    return _ORIG_MOE_FN(w, step, experts, li, top_k)


def _patched_gk_decode():
    src = textwrap.dedent(inspect.getsource(model_bf16.Qwen3_5MoeModel._gk_decode))
    old = 'experts[f"wd_{li}"] = layer.mlp.experts.down_proj_weight\n'
    assert src.count(old) == 1, "Qwen3_5MoeModel._gk_decode changed: update fp8_gk_dispatch"
    new = ('experts[f"wd_{li}"] = layer.mlp.experts.down_proj_weight; '
           'assert layer.mlp.experts.fp8_channel, "VLLM_NEURON_BACKEND_QWEN35_FP8_GK needs per-channel FP8 experts"; '
           'experts[f"sgu_{li}"] = layer.mlp.experts.gate_up_proj_scale; '
           'experts[f"sd_{li}"] = layer.mlp.experts.down_proj_scale\n')
    src = src.replace(old, new)
    fname = "<fp8_gk_dispatch _gk_decode>"
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns = {}
    exec(compile(src, fname, "exec"), model_bf16.__dict__, ns)
    return ns["_gk_decode"]


if _ON:
    qwen35_gk.make_qwen35_decode_gk = make_qwen35_decode_gk_fp8
    qwen35_gk._layer_moe_fn = _layer_moe_fn_fp8
    model_bf16.Qwen3_5MoeModel._gk_decode = _patched_gk_decode()


# VLLM_NEURON_BACKEND_QWEN35_FP8_GK_A8=1 (with FP8_GK=1): W8A8 routed experts (per-token FP8 activations, double-row
# FP8 matmuls, fp8a_moe_block). Appended below the W8A16 code so its traced lines do not move.
_A8 = _ON and os.environ.get("VLLM_NEURON_BACKEND_QWEN35_FP8_GK_A8", "0") == "1"


def _layer_moe_fn_fp8a(w, step, experts, li, top_k):
    from .fp8a_moe_block import fp8a_moe_fn
    if experts is not None and len(experts[li]) == 4:
        lids = step["local_ids"]
        E_L = experts[li][0].shape[0]
        return fp8a_moe_fn(w["post_g3"][li], w["router_w"][li], lids, *experts[li],
                           *(w[k][li] for k in ("sh_gu", "sh_d", "sh_g")), top_k,
                           lid_offset=li * E_L if lids.shape[1] > E_L else 0)
    return _ORIG_MOE_FN(w, step, experts, li, top_k)


if _A8:
    qwen35_gk._layer_moe_fn = _layer_moe_fn_fp8a


# VLLM_NEURON_BACKEND_QWEN35_FP8A_V2=1 (with FP8_GK_A8=1): fp8a_moe_block2 (bf16 scale-row broadcast, issued after the
# gate/up matmuls; QWEN35_FP8A_BF16_SCALE=1 enables it inside the kernel). Appended so the lines above do not move.
_A8V2 = _A8 and os.environ.get("VLLM_NEURON_BACKEND_QWEN35_FP8A_V2", "0") == "1"


def _layer_moe_fn_fp8a_v2(w, step, experts, li, top_k):
    from .fp8a_moe_block2 import fp8a_moe_fn
    if experts is not None and len(experts[li]) == 4:
        lids = step["local_ids"]
        E_L = experts[li][0].shape[0]
        return fp8a_moe_fn(w["post_g3"][li], w["router_w"][li], lids, *experts[li],
                           *(w[k][li] for k in ("sh_gu", "sh_d", "sh_g")), top_k,
                           lid_offset=li * E_L if lids.shape[1] > E_L else 0)
    return _ORIG_MOE_FN(w, step, experts, li, top_k)


if _A8V2:
    qwen35_gk._layer_moe_fn = _layer_moe_fn_fp8a_v2


# VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_AG_FP8=1 (FP8 per-channel experts, sequence-parallel prefill, with
# VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_PRE_AG=1 and the nkilib patch tools/patch_preq.py): the MoE all-gather moves
# per-token FP8 rows + fp32 scales (moe_preq.py) and the routed-expert kernel takes them pre-quantized.
# Qwen3_5MoeExperts.forward_prefill is rebuilt from its source with the replacements below. Appended so the lines
# above do not move.
_AGF8 = os.environ.get("VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_AG_FP8", "0") == "1"


def _patched_experts_prefill():
    import functools

    from . import moe_preq
    src = textwrap.dedent(inspect.getsource(model_bf16.Qwen3_5MoeExperts.forward_prefill))
    reps = [
        ("    shared_dp = None\n", "    shared_dp = None\n    _preq_s = None\n"),
        ("        hidden_states = self.tp_group.all_gather(ag_in, dim=0)\n",
         "        assert pre_ag_affinities is not None and self.fp8_channel, "
         "'PREFILL_MOE_AG_FP8 needs PREFILL_ROUTER_PRE_AG and per-channel FP8 experts'\n"
         "        hidden_states, _preq_s = _q35_moe_ag_fp8(self.tp_group, ag_in)\n"),
        ("    fp8_kernel = self.fp8_channel and not use_eplb and can_run_kernel(moe_hidden)\n",
         "    fp8_kernel = self.fp8_channel and not use_eplb and can_run_kernel(moe_hidden)\n"
         "    if _preq_s is not None and num_tokens < moe_padded_tokens:\n"
         "        _preq_s = torch.cat([_preq_s, torch.ones(moe_padded_tokens - num_tokens, 1, dtype=_preq_s.dtype, "
         "device=_preq_s.device)], dim=0)\n"),
        ("    routed_output = NF.moe_cte(\n",
         "    routed_output = (NF.moe_cte if _preq_s is None else _q35_preq_bind(_preq_s))(\n"),
        ("        return summed.to(hidden_states.dtype) + shared_dp\n", "        return summed.to(shared_dp.dtype) + shared_dp\n"),
    ]
    for old, new in reps:
        assert src.count(old) == 1, f"Qwen3_5MoeExperts.forward_prefill changed: update fp8_gk_dispatch ({old.strip()[:60]})"
        src = src.replace(old, new)
    model_bf16.__dict__["_q35_moe_ag_fp8"] = moe_preq.moe_ag_fp8
    model_bf16.__dict__["_q35_preq_bind"] = lambda s: functools.partial(moe_preq.moe_cte_preq, s)
    fname = "<fp8_gk_dispatch forward_prefill>"
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns = {}
    exec(compile(src, fname, "exec"), model_bf16.__dict__, ns)
    return ns["forward_prefill"]


if _AGF8:
    model_bf16.Qwen3_5MoeExperts.forward_prefill = _patched_experts_prefill()


# QWEN3VL_FRAME_TABLES=1: per-frame host tables for the vision encoder inputs (vit_prep_cache.py; host only, no graph
# change). Appended so the lines above do not move.
if os.environ.get("QWEN3VL_FRAME_TABLES", "0") == "1":
    from . import vit_prep_cache  # noqa: F401

# QWEN35_EARLY_ENCODER=1: run the vision encoder before the wait for the previous step (early_encoder.py; host only).
if os.environ.get("QWEN35_EARLY_ENCODER", "0") == "1":
    from . import early_encoder  # noqa: F401
