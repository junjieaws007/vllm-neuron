# SPDX-License-Identifier: Apache-2.0
"""Prefill write of the Gated DeltaNet recurrent state into its slot cache with one NKI kernel.

The prefill path wrote the final state with ``recurrent_state_cache.index_copy_(0, slots, state)``. The graph lowers
that to a scatter: on trn2 LNC2 about 230 GpSimd indirect-DMA instructions a layer for one sequence (256 KiB of fp32
state), 30.8 ms in a 3072-token prefill, about half of it with an idle PE. This module adds
``Qwen3_5MoeGatedDeltaNet._write_recurrent_state``. When the kernel applies, the state goes from HBM through SBUF to
cache[slot] in row chunks of 16 KiB, one indirect DMA a chunk (the slot is the DMA vector offset). Otherwise the method
runs the original ``index_copy_``. The kernel writes the cache in place (the cache input is the kernel output).

The method lives outside model_bf16.py: model_bf16.py calls it on the line of the old ``index_copy_``, so the line count
of model_bf16.py does not change (decode NEFF keys). VLLM_NEURON_BACKEND_QWEN35_DN_STATE_WRITE_KERNEL (default on)
selects the kernel; it is read here and not in envs.py, because an envs.py edit moves traced lines.
"""

import os

import nki.isa as nisa
import nki.language as nl
import torch

from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .model_bf16 import Qwen3_5MoeGatedDeltaNet

_CHUNK = 4096  # fp32 elements of one row chunk (16 KiB a partition)
_MAX_ROWS = 128  # the sequences go on the partitions


def dn_state_write_kernel(rec_cache, state, slots):
    """rec_cache[slots[b]] = state[b] for each row b (a slot out of range is skipped).

    Args:
        rec_cache: [S, HV, Dk, Dv] fp32 slot cache (written in place, returned).
        state: [B, HV, Dk, Dv] fp32 final states, B <= 128.
        slots: [B, 1] int32 slot of each row.
    """
    S_n = rec_cache.shape[0]
    B = state.shape[0]
    W = state.shape[1] * state.shape[2] * state.shape[3]
    assert B <= _MAX_ROWS and W % _CHUNK == 0, (B, W)
    n_prog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    NCH = W // _CHUNK
    assert NCH % n_prog == 0, (NCH, n_prog)
    per = NCH // n_prog
    rs_flat = rec_cache.reshape((S_n, W))
    st_flat = state.reshape((B, W))
    slot_sb = nl.ndarray((B, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slot_sb, src=slots, dge_mode=nisa.dge_mode.none)
    for j in range(per):
        c = pid * per + j
        buf = nl.ndarray((B, _CHUNK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=buf, src=st_flat[:, c * _CHUNK:(c + 1) * _CHUNK], dge_mode=nisa.dge_mode.none)
        nisa.dma_copy(dst=rs_flat.ap(pattern=[[W, B], [1, _CHUNK]], offset=c * _CHUNK, vector_offset=slot_sb,
                                     indirect_dim=0),
                      src=buf, oob_mode=nisa.oob_mode.skip)
    return rec_cache


def use_dn_state_write_kernel(cache: torch.Tensor, state: torch.Tensor) -> bool:
    """Return True if dn_state_write_kernel applies to this state write."""
    if os.environ.get("VLLM_NEURON_BACKEND_QWEN35_DN_STATE_WRITE_KERNEL", "1") == "0" or not can_run_kernel(state):
        return False
    B = state.shape[0]
    W = state[0].numel()
    return (cache.dtype == torch.float32 and state.dtype == torch.float32 and 0 < B <= _MAX_ROWS
            and W % (_CHUNK * get_logical_nc_config()) == 0 and tuple(cache.shape[1:]) == tuple(state.shape[1:]))


def _write_recurrent_state(self, state_slots: torch.Tensor, state: torch.Tensor) -> None:
    """Write state[b] into recurrent_state_cache[state_slots[b]] (the prefill final states)."""
    cache = self.recurrent_state_cache
    state = state.to(cache.dtype)
    if not use_dn_state_write_kernel(cache, state):
        cache.index_copy_(0, state_slots.to(torch.long), state)
        return
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    n_slots = cache.shape[0]
    slots = state_slots.to(torch.long)
    slots_k = torch.where((slots >= 0) & (slots < n_slots), slots, torch.full_like(slots, n_slots))
    wrap_nki(dn_state_write_kernel)[get_logical_nc_config()](
        cache, state.contiguous(), slots_k.to(torch.int32).reshape(-1, 1))


Qwen3_5MoeGatedDeltaNet._write_recurrent_state = _write_recurrent_state
