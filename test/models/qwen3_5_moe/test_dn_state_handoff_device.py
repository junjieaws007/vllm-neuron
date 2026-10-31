# SPDX-License-Identifier: Apache-2.0
"""dn_state_handoff on the 128 LNC1 ranks: pack, the exchange's all_to_alls, unpack into the TP128 decode caches.

Every rank runs the entry point (torch.compile, vLLM-Neuron backend, MPExecutor: one process per rank) with its TP32
prefill inputs at the real head dims (Dk = Dv = 128, K - 1 = 3), 45 layers and B_g = HANDOFF_BG sequences per row group,
and returns its caches. Check: bit-exact against the CPU reference of the decode layout (the exchange only moves bytes),
both cache layouts (state_vk), slots outside the step untouched.
Needs trn3: NEURON_PLATFORM_TARGET_OVERRIDE=trn3 NEURON_LOGICAL_NC_CONFIG=1 NEURON_RT_VIRTUAL_CORE_SIZE=1.
HANDOFF_L / HANDOFF_BG set the layer count (default 45) and sequences per group (default 2, the pb8 step).
test_dn_state_handoff_device_repeated_steps runs HANDOFF_REPEAT prefill steps (default 3) in one process, each with new
states at new slots drawn from HANDOFF_SLOTS cache slots, as consecutive generate calls do (b128S: HANDOFF_BG=32).
"""
import os
import types
from functools import partial

import pytest
import torch

WORLD, GS, NKH, NVH = 128, 32, 16, 64
DK = DV = 128
KC = 3
L = int(os.environ.get("HANDOFF_L", "45"))
BG = int(os.environ.get("HANDOFF_BG", "2"))
B = 4 * BG
N_SLOTS = B + 5
REPEAT = int(os.environ.get("HANDOFF_REPEAT", "3"))
PIECE_MB = os.environ.get("HANDOFF_PIECE_MB")  # override dn_state_handoff.MAX_A2A_BYTES (MiB per rank and all_to_all)
WIDE_SLOTS = int(os.environ.get("HANDOFF_SLOTS", str(4 * B + 7)))


class _Handoff(torch.nn.Module):
    def __init__(self, state_vk, n_slots=N_SLOTS):
        super().__init__()
        self.targets = torch.nn.ModuleList()
        for _ in range(L):
            t = torch.nn.Module()
            t.state_vk = state_vk
            t.register_buffer("recurrent_state_cache", torch.zeros(n_slots, 1, DK, DV // 2), persistent=False)
            t.register_buffer("conv_state_cache", torch.zeros(n_slots, 2 * DK + DV // 2, KC, dtype=torch.bfloat16),
                              persistent=False)
            self.targets.append(t)

    def forward(self, final_states, conv_states, state_slots):
        from vllm_neuron.model.qwen3_5_moe.dn_state_handoff import dn_state_handoff

        dn_state_handoff(final_states, conv_states, state_slots, list(self.targets), group_size=GS)
        return (torch.stack([t.recurrent_state_cache for t in self.targets]),
                torch.stack([t.conv_state_cache for t in self.targets]))


def _model_load(state_vk):
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(_Handoff(state_vk).to("neuron:0"), fullgraph=True, backend=get_compile_backend_name())


def _inputs(seed=5, n_slots=N_SLOTS):
    g_ = torch.Generator().manual_seed(seed)
    S = torch.randn(L, B, NVH, DK, DV, generator=g_)
    conv_full = torch.randn(L, B, 2 * NKH * DK + NVH * DV, KC, generator=g_).to(torch.bfloat16)
    slots = torch.randperm(n_slots, generator=g_)[:B].to(torch.int32)
    per_rank = []
    for r in range(WORLD):
        g, j = r // GS, r % GS
        seq = slice(g * BG, (g + 1) * BG)
        kh = j // 2
        q = conv_full[:, seq, kh * DK:(kh + 1) * DK]
        k = conv_full[:, seq, NKH * DK + kh * DK:NKH * DK + (kh + 1) * DK]
        v = conv_full[:, seq, 2 * NKH * DK + 2 * j * DV:2 * NKH * DK + (2 * j + 2) * DV]
        per_rank.append((S[:, seq, 2 * j:2 * j + 2].contiguous(), torch.cat([q, k, v], dim=2), slots))
    return S, conv_full, slots, per_rank


@pytest.mark.parametrize("state_vk", [True, False])
def test_dn_state_handoff_device(state_vk):
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet
    from vllm_neuron.utils.executor import MPExecutor

    S, conv_full, slots, per_rank = _inputs()
    ex = MPExecutor(world_size=WORLD, model_load=partial(_model_load, state_vk), device="neuron:0")
    try:
        ex.dispatch_per_rank(per_rank)
        outs = ex.collect(timeout=3600)
    finally:
        ex.shutdown()
    dvh = DV // 2
    sl = slots.long()
    others = torch.ones(N_SLOTS, dtype=torch.bool)
    others[sl] = False
    view = types.SimpleNamespace(state_vk=state_vk)
    bad = []
    for r, (rec, conv) in enumerate(outs):
        h, d, kh = r // 2, r % 2, r // 8
        rec, conv = rec.cpu(), conv.cpu()
        got = Qwen3_5MoeGatedDeltaNet._rec_from_cache(view, rec.reshape(L * N_SLOTS, 1, DK, dvh))
        got = got.reshape(L, N_SLOTS, DK, dvh)
        want_conv = torch.cat([conv_full[:, :, kh * DK:(kh + 1) * DK],
                               conv_full[:, :, NKH * DK + kh * DK:NKH * DK + (kh + 1) * DK],
                               conv_full[:, :, 2 * NKH * DK + r * dvh:2 * NKH * DK + (r + 1) * dvh]], dim=2)
        ok = (torch.equal(got[:, sl], S[:, :, h, :, d * dvh:(d + 1) * dvh]) and torch.equal(conv[:, sl], want_conv)
              and not rec[:, others].any() and not conv[:, others].any())
        if not ok:
            bad.append(r)
    print(f"WORLD={WORLD} L={L} B_g={BG} state_vk={state_vk}: {WORLD - len(bad)} of {WORLD} ranks bit-exact; "
          f"bad {bad[:16]}")
    assert not bad


class _HandoffRows(_Handoff):
    """The handoff, then this step's slots read back (index_select, as decode reads them): [L, B, ...] per cache."""

    def forward(self, final_states, conv_states, state_slots):
        from vllm_neuron.model.qwen3_5_moe.dn_state_handoff import dn_state_handoff

        dn_state_handoff(final_states, conv_states, state_slots, list(self.targets), group_size=GS)
        sl = state_slots.to(torch.long)
        return (torch.stack([t.recurrent_state_cache.index_select(0, sl) for t in self.targets]),
                torch.stack([t.conv_state_cache.index_select(0, sl) for t in self.targets]))


def _rows_load():
    from vllm_neuron.envs import get_compile_backend_name
    from vllm_neuron.model.qwen3_5_moe import dn_state_handoff as hd

    if PIECE_MB:
        hd.MAX_A2A_BYTES = int(float(PIECE_MB) * (1 << 20))

    return torch.compile(_HandoffRows(True, WIDE_SLOTS).to("neuron:0"), fullgraph=True,
                         backend=get_compile_backend_name())


def test_dn_state_handoff_device_repeated_steps():
    """REPEAT prefill steps in one process (state_vk), each with new states at new slots of a WIDE_SLOTS cache: every
    step's slots hold that step's states (no stale or NaN rows from an earlier step's buffers)."""
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet
    from vllm_neuron.utils.executor import MPExecutor

    dvh = DV // 2
    view = types.SimpleNamespace(state_vk=True)
    ex = MPExecutor(world_size=WORLD, model_load=_rows_load, device="neuron:0")
    try:
        for step in range(REPEAT):
            S, conv_full, slots, per_rank = _inputs(seed=11 + step, n_slots=WIDE_SLOTS)
            ex.dispatch_per_rank(per_rank)
            outs = ex.collect(timeout=3600)
            bad, nan = [], 0
            for r, (rec, conv) in enumerate(outs):
                h, d, kh = r // 2, r % 2, r // 8
                rec, conv = rec.cpu(), conv.cpu()
                nan += int(torch.isnan(rec).sum())
                got = Qwen3_5MoeGatedDeltaNet._rec_from_cache(view, rec.reshape(L * B, 1, DK, dvh))
                got = got.reshape(L, B, DK, dvh)
                want_conv = torch.cat([conv_full[:, :, kh * DK:(kh + 1) * DK],
                                       conv_full[:, :, NKH * DK + kh * DK:NKH * DK + (kh + 1) * DK],
                                       conv_full[:, :, 2 * NKH * DK + r * dvh:2 * NKH * DK + (r + 1) * dvh]], dim=2)
                if not (torch.equal(got, S[:, :, h, :, d * dvh:(d + 1) * dvh]) and torch.equal(conv, want_conv)):
                    bad.append(r)
            print(f"step {step}: piece {PIECE_MB or 'default'} MiB, WORLD={WORLD} L={L} B_g={BG} "
                  f"slots {int(slots.min())}..{int(slots.max())} of "
                  f"{WIDE_SLOTS}: {WORLD - len(bad)} of {WORLD} ranks bit-exact, NaN {nan}; bad {bad[:16]}", flush=True)
            assert not bad
    finally:
        ex.shutdown()


class _HandoffPerLayer(_HandoffRows):
    """The model's form: one dn_state_handoff per layer (L calls in one graph, each [1, B_g, ...] into its own layer's
    caches, as Qwen3_5MoeDecoderLayer._dn_row_group_handoff), then this step's slots read back."""

    def forward(self, final_states, conv_states, state_slots):
        from vllm_neuron.model.qwen3_5_moe.dn_state_handoff import dn_state_handoff

        for layer, t in enumerate(self.targets):
            dn_state_handoff(final_states[layer:layer + 1], conv_states[layer:layer + 1], state_slots, [t], group_size=GS)
        sl = state_slots.to(torch.long)
        return (torch.stack([t.recurrent_state_cache.index_select(0, sl) for t in self.targets]),
                torch.stack([t.conv_state_cache.index_select(0, sl) for t in self.targets]))


def _per_layer_load():
    from vllm_neuron.envs import get_compile_backend_name

    return torch.compile(_HandoffPerLayer(True, WIDE_SLOTS).to("neuron:0"), fullgraph=True,
                         backend=get_compile_backend_name())


def test_dn_state_handoff_device_per_layer():
    """As test_dn_state_handoff_device_repeated_steps, with the model's L per-layer handoff calls in one graph."""
    from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeGatedDeltaNet
    from vllm_neuron.utils.executor import MPExecutor

    dvh = DV // 2
    view = types.SimpleNamespace(state_vk=True)
    ex = MPExecutor(world_size=WORLD, model_load=_per_layer_load, device="neuron:0")
    try:
        for step in range(REPEAT):
            S, conv_full, slots, per_rank = _inputs(seed=21 + step, n_slots=WIDE_SLOTS)
            ex.dispatch_per_rank(per_rank)
            outs = ex.collect(timeout=3600)
            bad, nan = [], 0
            for r, (rec, conv) in enumerate(outs):
                h, d, kh = r // 2, r % 2, r // 8
                rec, conv = rec.cpu(), conv.cpu()
                nan += int(torch.isnan(rec).sum())
                got = Qwen3_5MoeGatedDeltaNet._rec_from_cache(view, rec.reshape(L * B, 1, DK, dvh)).reshape(L, B, DK, dvh)
                want_conv = torch.cat([conv_full[:, :, kh * DK:(kh + 1) * DK],
                                       conv_full[:, :, NKH * DK + kh * DK:NKH * DK + (kh + 1) * DK],
                                       conv_full[:, :, 2 * NKH * DK + r * dvh:2 * NKH * DK + (r + 1) * dvh]], dim=2)
                if not (torch.equal(got, S[:, :, h, :, d * dvh:(d + 1) * dvh]) and torch.equal(conv, want_conv)):
                    bad.append(r)
            print(f"per-layer step {step}: WORLD={WORLD} L={L} B_g={BG}: {WORLD - len(bad)} of {WORLD} ranks bit-exact, "
                  f"NaN {nan}; bad {bad[:16]}", flush=True)
            assert not bad
    finally:
        ex.shutdown()
