# SPDX-License-Identifier: Apache-2.0
"""Tripwire for VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK (CPU, source scan).

With the flag on, each DeltaNet recurrent-state cache slot holds the bytes of S^T [head_v_dim, head_k_dim] in the
declared HF shape [.., head_k_dim, head_v_dim] ("S^T LAYOUT" comments mark the readers and writers). Code that touches
the cache must either be layout-agnostic (whole-slot copies, zero fills, compares) or reinterpret through
Qwen3_5MoeGatedDeltaNet._rec_from_cache / _rec_to_cache, or pass state_vk to a kernel. This test lists every
non-comment source line that names the cache; a new or changed line fails it until it has been reviewed for the S^T
layout and added to REVIEWED with how it handles the layout.

Run:
    pytest test/models/qwen3_5_moe/test_dn_state_vk_cache_access.py -v
"""
import os

import vllm_neuron

ROOT = os.path.dirname(vllm_neuron.__file__)
DSC = "model/qwen3_5_moe/deltanet_state_cache.py"
MB = "model/qwen3_5_moe/model_bf16.py"
RUNNER = "vllm/worker/neuron_model_runner.py"
HANDOFF = "model/qwen3_5_moe/dn_state_handoff.py"

# file -> {stripped source line: how it handles the S^T layout}
REVIEWED = {
    HANDOFF: {
        "recurrent_state_cache [slots, 1, Dk, Dv / 2]  fp32 (with DN_STATE_VK the bytes of S^T in that declared shape)":
            "module docstring: the decode cache layout",
        "unpack_dn_state_handoff(recv, state_slots, [t.recurrent_state_cache for t in targets],":
            "writes the packed chunks: pack_dn_state_handoff builds S^T bytes when the targets' state_vk (consumer layout) "
            "is set, from final_states_vk (producer layout)",
    },
    DSC: {
        "self.recurrent_states[layer.name] = torch.zeros(": "allocation, declared HF shape (S^T LAYOUT comment)",
        "la.recurrent_state_cache = self.recurrent_states[name]": "binds the whole tensor",
        "self.recurrent_states[name].index_fill_(0, slots, 0.0)": "zero fill: layout-agnostic",
    },
    MB: {
        '"""A state read from recurrent_state_cache back in the HF layout [.., head_k_dim, head_v_dim]."""':
            "docstring of _rec_from_cache",
        'if state_slots is not None and getattr(self, "recurrent_state_cache", None) is not None:':
            "guard (prefill prologue and chunk prefill writes)",
        'and getattr(self, "recurrent_state_cache", None) is not None)':
            "guard of the seeded (continued-chunk) prefill, VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE",
        "rec_c = self.recurrent_state_cache.index_select(0, sl).to(torch.float32)":
            "continued chunk: read in the cache layout; _rec_from_cache for the torch path, the S^T view "
            "[B, H, Dv, Dk] for the GDN kernel (state_vk)",
        "self.recurrent_state_cache.index_copy_(0, state_slots[:B].to(torch.long), "
        "final_state.detach().to(self.recurrent_state_cache.dtype))":
            "prologue kernel path: the kernel stores S^T when state_vk (passed state_vk=self.state_vk)",
        "self.recurrent_state_cache.index_copy_(0, state_slots[:B].to(torch.long), "
        "st.to(self.recurrent_state_cache.dtype))":
            "chunk prefill: st is the kernel's S^T or _rec_to_cache of the torch path's HF state",
        "rec_state = self._rec_from_cache(self.recurrent_state_cache.index_select(0, slots))": "_rec_from_cache",
        'or getattr(self, "recurrent_state_cache", None) is None': "guard of VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_STATE_LOCALS "
            "(locals only with bound caches): layout-agnostic",
        "self.recurrent_state_cache.index_copy_(0, self._decode_slots, "
        "self._rec_to_cache(self.recurrent_state).to(self.recurrent_state_cache.dtype))": "_rec_to_cache",
        "scatter inside the kernel (deltanet_decode_kernel_v3 updates conv_state_cache / recurrent_state_cache in":
            "docstring of the v3 kernel path, which is off when state_vk (_use_deltanet_decode_v3)",
        "assert self.conv_state_cache.dtype == torch.bfloat16 and self.recurrent_state_cache.dtype == torch.float32, \\":
            "dtype check",
        "self.recurrent_state_cache, slots_k, self.conv1d.weight.squeeze(1), gate_params,":
            "v3 kernel argument; v3 is off when state_vk",
        "self.recurrent_state_cache.index_copy_(  # S^T LAYOUT: rec_new is HF [N, Dk, Dv]": "per-op kernel write",
        "0, slots, self._rec_to_cache(rec_new.reshape(N, 1, Dk, Dv)).to(self.recurrent_state_cache.dtype))":
            "_rec_to_cache",
        "assert la.conv_state_cache.dtype == torch.bfloat16 and la.recurrent_state_cache.dtype == torch.float32":
            "dtype check",
        'x, gk["in_g3"], gk["dn_w_in"], la.conv_state_cache, la.recurrent_state_cache, slots_k,':
            "DN layer kernel (GK stacks), state_vk=la.state_vk",
        "dn_args = (x, in_g3, la.w_in, la.conv_state_cache, la.recurrent_state_cache, slots_k, la.conv1d.weight.squeeze(1),":
            "DN layer kernel arguments (MXFP4 and bf16 calls), both with state_vk=la.state_vk",
        'caches[f"rec_{i}"] = layer.linear_attn.recurrent_state_cache': "giga kernel caches, kw state_vk=True",
    },
    RUNNER: {
        '_rc = mgr.recurrent_states[_nm].to("cpu").float()[_slots]': "DEBUG_PREFILL_STATE whole-slot compares",
    },
}


def _access_lines():
    out = {}
    for dp, _, fs in os.walk(ROOT):
        for f in fs:
            if f.endswith(".py"):
                p = os.path.join(dp, f)
                for line in open(p):
                    s = line.strip()
                    if not s.startswith("#") and ("recurrent_state_cache" in s or "recurrent_states[" in s):
                        out.setdefault(os.path.relpath(p, ROOT), set()).add(s)
    return out


def test_every_recurrent_state_cache_access_is_reviewed_for_dn_state_vk():
    unknown = [(f, s) for f, ls in sorted(_access_lines().items()) for s in sorted(ls) if s not in REVIEWED.get(f, {})]
    assert not unknown, ("lines that touch the DeltaNet recurrent-state cache but are not reviewed for "
                         "VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK (S^T bytes in the declared HF shape): " + repr(unknown))


def test_the_reviewed_list_has_no_stale_lines():
    found = _access_lines()
    stale = [(f, s) for f, ls in REVIEWED.items() for s in ls if s not in found.get(f, set())]
    assert not stale, "REVIEWED lines no longer in the source (update the list): " + repr(stale)
