# SPDX-License-Identifier: Apache-2.0
"""gdn_prefill_kernel with the PSUM -> SBUF copies of its matmuls and PE transposes on the Scalar engine (instead of the Vector engine, which
binds the kernel on trn2) is bit-identical to the former kernel in the NKI simulator (an fp32 -> fp32 copy is exact on either
engine): random inputs, two sequences, runs of 8 / 64 / 128 identical keys, at interleave 8 and 1. The former kernel is loaded
from OLD_KERNEL (git show 42e9f76ec7:vllm_neuron/model/qwen3_5_moe/gdn_prefill_kernel.py); skips without it.

copy_engine: the kernel argument (Scalar on trn2 via gdn_copy_engine(), Vector elsewhere); both must match OLD bitwise.
Run:
    OLD_KERNEL=/path/to/gdn_prefill_kernel_old.py pytest test/models/qwen3_5_moe/test_gdn_copy_engine.py -v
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
@pytest.mark.parametrize("copy_engine", ["scalar", "vector"])
def test_transpose_copies_on_scalar_kernel_is_bit_identical(B, T, run, interleave, copy_engine):
    spec = importlib.util.spec_from_file_location("gdn_prefill_kernel_old", OLD)
    old_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_mod)
    q, k, v, gl, beta = _inputs(B, T, seed=T + B + run, run=run)
    tensors, c = gdn_prefill_inputs(q, k, v, gl, beta, chunk_size=128)
    c = dict(c, interleave=interleave)
    args = [t.numpy() for t in tensors]
    new_out, new_state = nki.simulate(gdn_prefill_kernel)(*args, **c, copy_engine=copy_engine)  # either engine: exact copies
    old_out, old_state = nki.simulate(old_mod.gdn_prefill_kernel)(*args, **c)
    for a, b, name in ((new_out, old_out, "out"), (new_state, old_state, "state")):
        a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
        assert a.shape == b.shape, name
        assert np.isfinite(a).all(), name
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), f"{name}: max |diff| {np.abs(a - b).max()}"


def test_gdn_copy_engine_choice(monkeypatch):
    from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import gdn_copy_engine

    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_GDN_COPY_ENGINE", "scalar")
    assert gdn_copy_engine() == "scalar"
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_GDN_COPY_ENGINE")
    assert gdn_copy_engine() in ("scalar", "vector")  # by platform (no Neuron runtime here: the kernel default)
