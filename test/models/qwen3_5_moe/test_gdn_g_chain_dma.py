# SPDX-License-Identifier: Apache-2.0
"""gdn_prefill_kernel with the g chain loaded by one DMA per head ([N, C], chunk per partition, then a PE transpose to
[C, N]) instead of N single-column [C, 1] DMAs is bit-identical to the former kernel in the NKI simulator: random inputs, two
sequences, and runs of 8 / 64 / 128 identical keys (near-singular chunks), at the production interleave (8) and one body at
a time (1). The former kernel is loaded from OLD_KERNEL (git show 179aa47174:vllm_neuron/model/qwen3_5_moe/
gdn_prefill_kernel.py); skips without it.

Run:
    OLD_KERNEL=/path/to/gdn_prefill_kernel_old.py pytest test/models/qwen3_5_moe/test_gdn_g_chain_dma.py -v
"""
import importlib.util
import os

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import gdn_prefill_inputs, gdn_prefill_kernel  # noqa: E402

OLD = os.environ.get("OLD_KERNEL", "")
D, DV = 128, 128


def _inputs(B, T, seed, run=0):  # as test_gdn_prefill_kernel._inputs
    g = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    q = torch.randn(B, T, 1, D, generator=g).to(bf)
    k = torch.randn(B, T, 1, D, generator=g).to(bf)
    if run:
        k = k[:, ::run].repeat_interleave(run, dim=1)[:, :T]
    v = torch.randn(B, T, 1, DV, generator=g).to(bf)
    a = torch.randn(B, T, 1, generator=g)
    gl = -torch.exp(torch.tensor(-4.0 if run else 0.0)) * torch.nn.functional.softplus(a - 2.0)
    beta = torch.sigmoid(torch.randn(B, T, 1, generator=g) + (4.0 if run else 0.0)).to(bf)
    return [x.float() for x in (q, k, v)] + [gl.float(), beta.float()]


@pytest.mark.skipif(not os.path.isfile(OLD), reason="OLD_KERNEL not set")
@pytest.mark.parametrize("B, T, run", [(2, 512, 0), (1, 512, 64), (2, 384, 128), (1, 256, 8), (1, 2048, 0)])
@pytest.mark.parametrize("interleave", [8, 1])
def test_g_chain_one_dma_kernel_is_bit_identical(B, T, run, interleave):
    spec = importlib.util.spec_from_file_location("gdn_prefill_kernel_old", OLD)
    old_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_mod)
    q, k, v, gl, beta = _inputs(B, T, seed=T + B + run, run=run)
    tensors, c = gdn_prefill_inputs(q, k, v, gl, beta, chunk_size=128)
    c = dict(c, interleave=interleave)
    args = [t.numpy() for t in tensors]
    new_out, new_state = nki.simulate(gdn_prefill_kernel)(*args, **c)
    old_out, old_state = nki.simulate(old_mod.gdn_prefill_kernel)(*args, **c)
    for a, b, name in ((new_out, old_out, "out"), (new_state, old_state, "state")):
        a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
        assert a.shape == b.shape, name
        assert np.isfinite(a).all(), name
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), f"{name}: max |diff| {np.abs(a - b).max()}"
