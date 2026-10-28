# SPDX-License-Identifier: Apache-2.0
"""gdn_prefill_kernel's chunk-body interleave (_interleave): the scan of every head stays in chunk order, every body runs
once and to its end, at most `width` bodies are in flight; and in the NKI simulator the kernel at interleave 4 is
bit-identical to interleave 1 (one body after another) on padded rows, two sequences and an identical-key run.
CPU only (the simulator needs nki, no device)."""
import numpy as np
import pytest
import torch

from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import _interleave


@pytest.mark.parametrize("width", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("H,N", [(1, 17), (4, 16), (3, 1)])
def test_interleave_keeps_each_heads_scan_in_chunk_order(width, H, N):
    log, active, peak = [], set(), [0]

    def body(h, i, steps=6):
        active.add((h, i))
        peak[0] = max(peak[0], len(active))
        for s in range(steps):
            log.append((h, i, s))
            yield
        log.append((h, i, "scan"))
        active.discard((h, i))

    _interleave((body(h, i) for h in range(H) for i in range(N)), width)
    scans = [(h, i) for h, i, s in log if s == "scan"]
    assert scans == [(h, i) for h in range(H) for i in range(N)]
    assert len(log) == H * N * 7
    assert peak[0] <= width


def _inputs(B, T, seed, run=0):
    g = torch.Generator().manual_seed(seed)
    q, k = (torch.randn(B, T, 1, 128, generator=g) for _ in range(2))
    if run:
        k = k[:, ::run].repeat_interleave(run, dim=1)[:, :T]
    v = torch.randn(B, T, 1, 64, generator=g)
    gl = -torch.nn.functional.softplus(torch.randn(B, T, 1, generator=g) - 2.0) * (0.01 if run else 1.0)
    beta = torch.sigmoid(torch.randn(B, T, 1, generator=g) + (4.0 if run else 0.0))
    return [x.to(torch.bfloat16).float() for x in (q, k, v)] + [gl, beta.to(torch.bfloat16).float()]


@pytest.mark.parametrize("B,T,run", [(1, 200, 0), (2, 256, 0), (1, 512, 64)])
def test_interleaved_kernel_is_bit_identical_in_the_simulator(B, T, run):
    nki = pytest.importorskip("nki")
    from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import gdn_prefill_inputs, gdn_prefill_kernel

    tensors, c = gdn_prefill_inputs(*_inputs(B, T, seed=B * T + run, run=run), chunk_size=128)
    outs = []
    for width in (1, 4):
        out, state = nki.simulate(gdn_prefill_kernel)(*(t.numpy() for t in tensors), **{**c, "interleave": width})
        outs.append((np.asarray(out, dtype=np.float32), np.asarray(state, dtype=np.float32)))
    assert np.array_equal(outs[0][0], outs[1][0])
    assert np.array_equal(outs[0][1], outs[1][1])
