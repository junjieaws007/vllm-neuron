# SPDX-License-Identifier: Apache-2.0
"""Parity of the vectorized NeuronModelRunner._create_padded_inputs with the
per-request loop it replaced (kept below as the reference, logging removed).

The loop cost ~10 ms per batched prefill at 128 requests (about 15 small torch
ops per request); the vectorized version builds one gather. Outputs, dtypes and
padding_map must match the loop on every edge case: zero, positive and negative
padding, requests missing from self.requests (their slice may run past the end
of the input), rows with no real tokens, int32/int64 inputs and M-RoPE
positions.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner


def _reference_create_padded_inputs(
    requests,
    input_ids,
    positions,
    scheduler_output,
    req_ids,
    num_scheduled_tokens_padded,
    rotary_position_ids=None,
):
    """The per-request loop of _create_padded_inputs before vectorization."""
    padding_map = {}
    if not requests:
        return input_ids, positions, rotary_position_ids, padding_map
    has_prefill = any(
        req_id in requests
        and requests[req_id].num_computed_tokens < requests[req_id].num_prompt_tokens
        for req_id in req_ids
    )
    if not has_prefill:
        return input_ids, positions, rotary_position_ids, padding_map

    padded_segments = []
    position_segments = []
    rotary_segments = [] if rotary_position_ids is not None else None
    current_pos = 0
    for i, req_id in enumerate(req_ids):
        if req_id not in requests:
            actual_tokens = num_scheduled_tokens_padded[i]
            actual_input_ids = input_ids[current_pos : current_pos + actual_tokens]
            actual_positions = positions[current_pos : current_pos + actual_tokens]
            padded_segments.append(actual_input_ids)
            position_segments.append(actual_positions)
            if rotary_segments is not None:
                rotary_segments.append(
                    rotary_position_ids[:, current_pos : current_pos + actual_tokens]
                )
            current_pos += actual_tokens
            continue

        scheduled_tokens_padded = scheduler_output.num_scheduled_tokens_padded[req_id]
        actual_tokens = scheduler_output.num_scheduled_tokens[req_id]
        padding_needed = scheduled_tokens_padded - actual_tokens
        padding_map[req_id] = padding_needed

        actual_input_ids = input_ids[current_pos : current_pos + actual_tokens]
        actual_positions = positions[current_pos : current_pos + actual_tokens]
        actual_rotary = (
            rotary_position_ids[:, current_pos : current_pos + actual_tokens]
            if rotary_position_ids is not None
            else None
        )

        if padding_needed > 0:
            pad_ids = torch.zeros(padding_needed, dtype=torch.int32)
            last_pos = actual_positions[-1].item() if len(actual_positions) > 0 else 0
            pad_positions = torch.full((padding_needed,), last_pos, dtype=torch.long)
            padded_input_ids = torch.cat([actual_input_ids, pad_ids])
            padded_positions = torch.cat([actual_positions, pad_positions])
            if actual_rotary is not None:
                pad_rotary = torch.zeros(3, padding_needed, dtype=torch.long)
                padded_rotary = torch.cat([actual_rotary, pad_rotary], dim=1)
            else:
                padded_rotary = None
        else:
            padded_input_ids = actual_input_ids
            padded_positions = actual_positions
            padded_rotary = actual_rotary

        padded_segments.append(padded_input_ids)
        position_segments.append(padded_positions)
        if rotary_segments is not None:
            rotary_segments.append(padded_rotary)
        current_pos += actual_tokens

    final_input_ids = torch.cat(padded_segments)
    final_positions = torch.cat(position_segments)
    final_rotary = (
        torch.cat(rotary_segments, dim=1) if rotary_segments is not None else None
    )
    return final_input_ids, final_positions, final_rotary, padding_map


def _case(rows, ids_dtype=torch.int64, pos_dtype=torch.int64, rotary=False, seed=0):
    """Build one call's arguments.

    rows: list of (actual, padded, kind), kind in {"prefill", "decode", "missing"}.
    A "missing" row is absent from requests and takes `padded` tokens from the
    flat input (the loop's fallback), so its slice may run past the end.
    """
    gen = torch.Generator().manual_seed(seed)
    requests, num_sched, num_sched_padded, req_ids = {}, {}, {}, []
    total = 0
    for i, (actual, padded, kind) in enumerate(rows):
        req_id = f"r{i}"
        req_ids.append(req_id)
        num_sched[req_id] = actual
        num_sched_padded[req_id] = padded
        if kind != "missing":
            computed = 0 if kind == "prefill" else 100
            requests[req_id] = SimpleNamespace(
                num_computed_tokens=computed, num_prompt_tokens=50
            )
            total += actual
        else:
            total += min(actual, padded)
    input_ids = torch.randint(1, 1000, (total,), generator=gen).to(ids_dtype)
    positions = torch.randint(0, 4096, (total,), generator=gen).to(pos_dtype)
    rotary_ids = (
        torch.randint(0, 4096, (3, total), generator=gen).to(torch.long)
        if rotary
        else None
    )
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens=num_sched, num_scheduled_tokens_padded=num_sched_padded
    )
    padded_arr = np.array([num_sched_padded[r] for r in req_ids], dtype=np.int64)
    return requests, input_ids, positions, scheduler_output, req_ids, padded_arr, rotary_ids


CASES = {
    "b128_short_t64": [(n, 64, "prefill") for n in [7, 64, 1, 33] * 32],
    "single_row": [(7, 128, "prefill")],
    "no_padding": [(16, 16, "prefill"), (32, 32, "prefill")],
    "negative_padding": [(40, 32, "prefill"), (5, 16, "prefill"), (3, 3, "decode")],
    "zero_actual_row": [(0, 16, "prefill"), (5, 8, "prefill"), (0, 4, "prefill")],
    "mixed_decode_rows": [(1, 1, "decode"), (9, 64, "prefill"), (1, 4, "decode")],
    "missing_middle": [(5, 8, "prefill"), (3, 6, "missing"), (4, 8, "prefill")],
    "missing_runs_past_end": [(5, 8, "prefill"), (2, 64, "missing")],
    "long_4x2048": [(n, 2048, "prefill") for n in [1787, 2048, 1500, 3]],
}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("rotary", [False, True])
@pytest.mark.parametrize(
    "ids_dtype,pos_dtype",
    [(torch.int64, torch.int64), (torch.int32, torch.int64), (torch.int32, torch.int32)],
)
def test_vectorized_padding_matches_loop(name, rotary, ids_dtype, pos_dtype):
    requests, input_ids, positions, sched, req_ids, padded_arr, rotary_ids = _case(
        CASES[name], ids_dtype, pos_dtype, rotary, seed=len(name)
    )
    want = _reference_create_padded_inputs(
        requests, input_ids, positions, sched, req_ids, padded_arr, rotary_ids
    )
    runner = SimpleNamespace(requests=requests)
    got = NeuronModelRunner._create_padded_inputs(
        runner, input_ids, positions, sched, req_ids, padded_arr, rotary_ids
    )
    for w, g, what in zip(want[:3], got[:3], ("input_ids", "positions", "rotary")):
        if w is None:
            assert g is None, what
            continue
        assert g.dtype == w.dtype, (what, g.dtype, w.dtype)
        assert g.shape == w.shape, (what, g.shape, w.shape)
        assert torch.equal(g, w), what
    assert got[3] == want[3]


def test_no_prefill_returns_inputs_unchanged():
    requests, input_ids, positions, sched, req_ids, padded_arr, _ = _case(
        [(1, 1, "decode"), (1, 4, "decode")]
    )
    runner = SimpleNamespace(requests=requests)
    got = NeuronModelRunner._create_padded_inputs(
        runner, input_ids, positions, sched, req_ids, padded_arr
    )
    assert got[0] is input_ids and got[1] is positions and got[3] == {}
