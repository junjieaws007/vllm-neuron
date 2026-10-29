# SPDX-License-Identifier: Apache-2.0
"""State-cache specifications for linear-attention (Gated DeltaNet) layers.

Unlike softmax attention (which caches K/V blocks — see ``kv_cache.py``), DeltaNet
layers carry a fixed-size *recurrent* state plus a small causal-conv1d window state.
These states must persist across the separately-compiled prefill and decode graphs.

vLLM manages this kind of state via ``MambaSpec`` (conv + ssm state with per-sequence
slots). These specs describe, per DeltaNet layer, the two state tensors the runner must
allocate and bind so the state survives prefill -> decode without recompilation.
"""
from dataclasses import dataclass

import bisect

import torch


@dataclass
class DeltaNetStateLayerSpec:
    """State-cache spec for a single Gated DeltaNet (linear-attention) layer.

    Attributes:
        name: Layer identifier (e.g. ``"layers.0.linear_attn"``).
        conv_dim: Per-rank convolution channel dim (Q+K+V), i.e. ``conv_dim_per_rank``.
        conv_state_len: Causal-conv1d window length kept as state (``kernel_size - 1``).
        num_v_heads: Per-rank number of value heads (recurrent-state batch of heads).
        head_k_dim: Key head dimension (recurrent-state rows).
        head_v_dim: Value head dimension (recurrent-state cols).
        dtype: State tensor dtype (matches the model compute dtype).
        state_vk: each slot's bytes hold the transposed state S^T [head_v_dim, head_k_dim] (k innermost;
            VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK). The declared shape stays [.., head_k_dim, head_v_dim], so the
            allocation and the prefill graph's cache scatter are those of the default layout.
    """

    name: str
    conv_dim: int
    conv_state_len: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    dtype: torch.dtype
    recurrent_dtype: torch.dtype = torch.float32
    state_vk: bool = False

    def conv_state_shape(self, num_slots: int) -> tuple[int, int, int]:
        """conv_state cache shape: [num_slots, conv_dim, conv_state_len]."""
        return (num_slots, self.conv_dim, self.conv_state_len)

    def recurrent_state_shape(self, num_slots: int) -> tuple[int, int, int, int]:
        """recurrent_state cache shape: [num_slots, num_v_heads, head_k_dim, head_v_dim] (also with state_vk, whose
        bytes per slot are S^T)."""
        return (num_slots, self.num_v_heads, self.head_k_dim, self.head_v_dim)


@dataclass
class DeltaNetStateSpec:
    """Collection of DeltaNet state-layer specs for an entire model."""

    layers: list[DeltaNetStateLayerSpec]


class DeltaNetStateCacheManager:
    """Owns and binds the recurrent + conv state cache for all DeltaNet layers.

    DeltaNet state is NOT block-paged like attention K/V — each request needs one fixed
    slot holding its recurrent state ``[num_v_heads, head_k_dim, head_v_dim]`` and conv
    window ``[conv_dim, conv_state_len]``. This manager allocates one ``[num_slots, ...]``
    tensor pair per layer and binds them to the layers.

    Slot assignment is NOT done here. Mirroring how vLLM keys per-request persistent state,
    the slot for a request is its **persistent batch index** (``input_batch.req_id_to_index``,
    range ``[0, max_num_reqs)``). The runner builds a ``state_slots`` tensor from that index
    each forward and passes it via ``attn_metadata``; the DeltaNet layer gathers/scatters the
    cache at those slots. ``num_slots`` therefore equals ``max_num_reqs``.

    Because the state tensors are externally owned and written in-place (``index_copy_`` at a
    slot), they persist across the separately-compiled prefill and decode graphs without
    triggering torch.compile recompilation (the graph sees the same bound buffers every call —
    analogous to how the attention K/V cache is bound).
    """

    def __init__(self, spec: DeltaNetStateSpec, num_slots: int, device: torch.device):
        self.spec = spec
        self.num_slots = num_slots
        self.device = device
        # Per-layer state tensors: name -> tensor
        self.conv_states: dict[str, torch.Tensor] = {}
        self.recurrent_states: dict[str, torch.Tensor] = {}
        for layer in spec.layers:
            self.conv_states[layer.name] = torch.zeros(
                layer.conv_state_shape(num_slots), dtype=layer.dtype, device=device
            )
            # S^T LAYOUT (VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK): with the flag on, each slot's bytes are S^T
            # [head_v_dim, head_k_dim] in this declared [head_k_dim, head_v_dim] shape. Read and write it only through
            # Qwen3_5MoeGatedDeltaNet._rec_from_cache / _rec_to_cache or a kernel that takes state_vk;
            # test_dn_state_vk_cache_access.py lists every access.
            self.recurrent_states[layer.name] = torch.zeros(
                layer.recurrent_state_shape(num_slots), dtype=layer.recurrent_dtype, device=device
            )
        # Stable per-request slot allocation. The request's slot must be identical from its
        # (single-request) prefill through the full decode batch. The transient
        # input_batch.req_id_to_index is NOT stable across that transition under
        # prefill-priority scheduling (a request prefills at batch index 0 but decodes at
        # index i), which would scatter every prefill's state to slot 0. So assign each
        # request a stable slot on first use and hold it until it finishes.
        # Real slots are [0, num_slots-1); the last slot (num_slots-1 == max_num_reqs) is the
        # reserved padding scratch used by the runner for decode-padding rows.
        self._req_slot: dict[str, int] = {}
        self._free_slots: list[int] = list(range(num_slots - 1))

    def bind(self, model) -> None:
        """Attach each layer's (conv_state, recurrent_state) cache to the linear_attn module."""
        for i, layer in enumerate(model.model.layers):
            la = getattr(layer, "linear_attn", None)
            if la is None:
                continue
            name = f"layers.{i}.linear_attn"
            la.conv_state_cache = self.conv_states[name]
            la.recurrent_state_cache = self.recurrent_states[name]

    def reset_slots(self, slots: torch.Tensor) -> None:
        """Zero the state at the given slot indices (called for fresh sequences at prefill)."""
        for name in self.conv_states:
            self.conv_states[name].index_fill_(0, slots, 0.0)
            self.recurrent_states[name].index_fill_(0, slots, 0.0)

    def slot_for(self, req_id: str) -> int:
        """Return this request's stable slot, allocating the lowest free slot on first use.

        The same slot is returned for every forward (prefill and decode) until ``release``,
        so a request's prefill state and decode gathers target the SAME cache slot.
        """
        s = self._req_slot.get(req_id)
        if s is None:
            if not self._free_slots:
                raise RuntimeError(
                    f"DeltaNet state cache exhausted: no free slot for req {req_id} "
                    f"(num_slots={self.num_slots})"
                )
            s = self._free_slots.pop(0)
            self._req_slot[req_id] = s
        return s

    def release(self, req_id: str) -> None:
        """Return a finished request's slot to the free pool (kept sorted for lowest-first reuse)."""
        s = self._req_slot.pop(req_id, None)
        if s is not None:
            bisect.insort(self._free_slots, s)


