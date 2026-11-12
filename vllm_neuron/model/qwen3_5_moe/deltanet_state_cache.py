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
        """Attach each layer's (conv_state, recurrent_state) cache to the linear_attn module. With
        VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF also allocate the row-group stage buffers
        (alloc_dn_stage) and the host bookkeeping (self.dn_stage)."""
        for i, layer in enumerate(model.model.layers):
            la = getattr(layer, "linear_attn", None)
            if la is None:
                continue
            name = f"layers.{i}.linear_attn"
            la.conv_state_cache = self.conv_states[name]
            la.recurrent_state_cache = self.recurrent_states[name]
        self.dn_stage = None
        if dn_defer_handoff_on():
            G, S = alloc_dn_stage(model, self.num_slots, self.device)
            if G:
                self.dn_stage = DeferredDNHandoffStage(G, S, pad_slot=self.num_slots - 1)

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


def dn_defer_handoff_on() -> bool:
    """VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF, which is off under DN_PRIOR_STATE (the per-group
    chunked fill: a sequence's row-group state carries across its chunks, so each chunk keeps today's per-layer handoff)."""
    from vllm_neuron import envs

    return bool(envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF
                and envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN
                and not envs.VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE)


def alloc_dn_stage(model, num_slots: int, device) -> tuple[int, int]:
    """VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF: per DeltaNet layer with a row-group mixer, the stage
    buffers its prefill writes (Qwen3_5MoeDecoderLayer._dn_row_group_stage) and the handoff graph reads
    (Qwen3_5MoeModel.deferred_dn_handoff): dn_stage_rec [S + 1, v heads per rank, Dk, Dv] fp32 (HF layout) and dn_stage_conv
    [S + 1, conv channels per rank, K - 1] (the conv cache dtype), S = the real slots per row group (or
    PREFILL_ROW_GROUPS_DN_DEFER_ROWS if smaller), the last row scratch. ~4.3 MB per layer per rank at S = 32
    (Qwen3.5-397B, TP32 row groups). Returns (row groups G, S), or (0, 0) when the model has no row-group mixer."""
    from vllm_neuron import envs

    G = S = 0
    rows = envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_ROWS
    for layer in model.model.layers:
        rg = getattr(layer, "linear_attn_rg", None)
        if rg is None:
            continue
        G = layer.tp_group.world_size // rg.world_size
        S = -(-(num_slots - 1) // G)
        if rows > 0:
            S = min(S, rows)
        conv_dtype = layer.linear_attn.conv_state_cache.dtype
        rg.dn_stage_rec = torch.zeros(S + 1, rg.num_v_heads_per_rank, rg.head_k_dim, rg.head_v_dim, dtype=torch.float32,
                                      device=device)
        rg.dn_stage_conv = torch.zeros(S + 1, rg.conv_dim_per_rank, rg.conv_kernel_size - 1, dtype=conv_dtype, device=device)
    return G, S


class DeferredDNHandoffStage:
    """Host bookkeeping of VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF. A row-group prefill step's n
    sequences (step order; row group g's are [g n / G, (g + 1) n / G)) take the next free stage rows of their group
    (assign: the dn_stage_idx the step passes to the model); before the first step that reads the caches (a decode step, or
    any step that is not a row-group prefill), or when a group's S rows would overflow, the runner runs the handoff graph
    with flush_slots(). A staged request that no longer holds its slot when the flush runs (finished after its first
    token, its slot released and maybe reused) goes to the scratch slot, so its stale state can't land on a reused slot.
    assign is idempotent for a step whose requests are all staged already (async scheduling can prepare one step twice:
    PerfPrime vllm-neuron-async-reprep-runs-prepare-twice)."""

    def __init__(self, groups: int, per_group: int, pad_slot: int):
        self.G, self.S, self.pad = groups, per_group, pad_slot
        self.pending: list[list[tuple[str, int]]] = [[] for _ in range(groups)]

    def has_pending(self) -> bool:
        return any(self.pending)

    def fits(self, num_seqs: int) -> bool:
        """Whether a row-group step of num_seqs sequences can be staged (else it keeps the in-prefill handoff)."""
        return num_seqs > 0 and num_seqs % self.G == 0 and num_seqs // self.G <= self.S

    def _rows_of(self, req_ids) -> list[int] | None:
        """The stage rows of a step already staged with exactly these requests in step order (a re-prep), else None."""
        n = len(req_ids)
        if n == 0 or n % self.G:
            return None
        bg = n // self.G
        out = []
        for g in range(self.G):
            rows = {r: i for i, (r, _) in enumerate(self.pending[g])}
            for i in range(g * bg, (g + 1) * bg):
                if req_ids[i] not in rows:
                    return None
                out.append(rows[req_ids[i]])
        return out

    def needs_flush_for(self, num_seqs: int, req_ids=None) -> bool:
        """True if a row-group step of num_seqs sequences would overflow a group's stage rows (False for a re-prep of a
        step whose requests are staged already)."""
        if req_ids is not None and self._rows_of(req_ids) is not None:
            return False
        bg = num_seqs // self.G
        return any(len(p) + bg > self.S for p in self.pending)

    def assign(self, req_ids, slots) -> list[int]:
        """The stage row of each of the step's n sequences, step order (the caller flushes first if needs_flush_for)."""
        n = len(req_ids)
        again = self._rows_of(req_ids)
        if again is not None:
            for g in range(self.G):
                bg = n // self.G
                for i, r in zip(range(g * bg, (g + 1) * bg), again[g * bg:(g + 1) * bg]):
                    assert self.pending[g][r] == (req_ids[i], int(slots[i])), "re-prep with different slots"
            return again
        assert n % self.G == 0 and len(slots) >= n and not self.needs_flush_for(n)
        staged = {r for p in self.pending for r, _ in p}
        assert not staged.intersection(req_ids[:n]), "a request staged twice"
        bg = n // self.G
        out = []
        for g in range(self.G):
            p = self.pending[g]
            for i in range(g * bg, (g + 1) * bg):
                out.append(len(p))
                p.append((req_ids[i], int(slots[i])))
        return out

    def flush_slots(self, live_slot) -> list[int]:
        """[G * S] state slots for the handoff graph (group g's at [g S, (g + 1) S), stage order); a staged request whose
        live_slot(req_id) is no longer its staged slot, and every unused row, get the scratch slot. Clears the stage."""
        out = []
        for p in self.pending:
            row = [s if live_slot(r) == s else self.pad for r, s in p]
            out += row + [self.pad] * (self.S - len(row))
        self.pending = [[] for _ in range(self.G)]
        return out
