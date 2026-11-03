# SPDX-License-Identifier: Apache-2.0
"""gdn_prefill_kernel(psum_direct=, copy_engine=) (CPU, NKI simulator): psum_direct (the Vector / Scalar consumers after 9 of the
matmuls read PSUM instead of a PSUM -> SBUF copy) and the copy engine leave out / state bit-identical to the default kernel
(Vector copies, no psum_direct), at chunk 128 and 64, incl. a repeated-key run; and the host selectors' defaults / overrides.

Run:
    pytest test/models/qwen3_5_moe/test_gdn_psum_direct_arg.py -v
"""
import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
from vllm_neuron.model.qwen3_5_moe import gdn_prefill_kernel as gk  # noqa: E402


def _inputs(B, T, H, seed, repeat=0):
    g = torch.Generator().manual_seed(seed)
    q, k = (torch.randn(B, T, H, 128, generator=g).to(torch.bfloat16).float() for _ in range(2))
    v = torch.randn(B, T, H, 128, generator=g).to(torch.bfloat16).float()
    gl = -torch.nn.functional.softplus(torch.randn(B, T, H, generator=g) - 2.0)
    beta = torch.sigmoid(torch.randn(B, T, H, generator=g)).to(torch.bfloat16).float()
    if repeat:
        k[:, 8:8 + repeat] = k[:, 8:9]; beta[:, 8:8 + repeat] = 0.999; gl[:, 8:8 + repeat] = -1e-4
    return q, k, v, gl, beta


@pytest.mark.parametrize("B,T,H,C,repeat", [(2, 256, 1, 128, 0), (1, 128, 2, 128, 40), (4, 64, 2, 64, 0), (1, 200, 1, 64, 0)])
def test_variants_bit_identical(B, T, H, C, repeat):
    tensors, c = gk.gdn_prefill_inputs(*_inputs(B, T, H, seed=B + T + C, repeat=repeat), chunk_size=C)
    args = [t.numpy() for t in tensors]
    ref = [np.asarray(x, np.float32) for x in nki.simulate(gk.gdn_prefill_kernel)(*args, **c)]
    for ce in ("vector", "scalar"):
        for pd in (False, True):
            got = [np.asarray(x, np.float32) for x in nki.simulate(gk.gdn_prefill_kernel)(*args, **c, copy_engine=ce, psum_direct=pd)]
            assert all(np.array_equal(a.view(np.uint32), b.view(np.uint32)) for a, b in zip(got, ref)), (ce, pd)


def test_selectors(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_GDN_COPY_ENGINE", raising=False)
    assert gk.gdn_copy_engine() == "scalar"
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_GDN_COPY_ENGINE", "vector")
    assert gk.gdn_copy_engine() == "vector"
    monkeypatch.delenv("VLLM_NEURON_BACKEND_QWEN35_GDN_PSUM_DIRECT", raising=False)
    for target, want in (("trn3", True), ("trn2", False)):
        monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", target)
        assert gk.gdn_psum_direct() is want, target
    for val, want in (("1", True), ("0", False)):
        monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_GDN_PSUM_DIRECT", val)
        assert gk.gdn_psum_direct() is want
