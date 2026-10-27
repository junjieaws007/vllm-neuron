# SPDX-License-Identifier: Apache-2.0
"""The row-shard ops of the giga kernel's sequence-parallel path on one NeuronCore: rms_norm_shard (one token row held
as [128, H/128] across the partitions) and the MXFP4 QDQ of that layout (_qdq_rows_inplace with one 32-group per
partition) vs rms_norm_rows / _qdq_rows_inplace on the same rows held one per partition.

rms_norm_shard sums the squares across the partitions, so its fp32 sum may round differently from the one-partition
sum: the normed rows may differ by one bf16 ulp in a few elements, and the QDQ must be identical wherever its 32-group
of normed values is. rms_norm_shard(exact=True) must equal rms_norm_rows. Needs trn3: NEURON_PLATFORM_TARGET_OVERRIDE=trn3 NEURON_LOGICAL_NC_CONFIG=1, runtime 2.35.
"""
import numpy as np
import pytest
import torch

T, H = 8, 4096
P, C = 128, H // 128


def _kernel():
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from vllm_neuron.model.qwen3_5_moe.moe_block_common import DGE, rms_norm_rows, rms_norm_shard
    from vllm_neuron.model.qwen3_5_moe.mxfp4_moe_tkg import _qdq_rows_inplace

    @nki.jit
    def sp_row_ops(x, gamma3):
        bf16 = nl.bfloat16
        outs = [nl.ndarray((T, H), dtype=bf16, buffer=nl.shared_hbm) for _ in range(5)]
        o_nr, o_qr, o_ns, o_qs, o_ne = outs
        xb = nl.ndarray((T, H), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xb, src=x, dge_mode=DGE)
        nr = nl.ndarray((T, H), dtype=bf16, buffer=nl.sbuf)
        rms_norm_rows(xb, gamma3, nr)
        nisa.dma_copy(dst=o_nr, src=nr, dge_mode=DGE)
        qr = nl.ndarray((T, H), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qr, src=nr)
        _qdq_rows_inplace(qr, T, H)
        nisa.dma_copy(dst=o_qr, src=qr, dge_mode=DGE)
        for t in range(T):
            xs = nl.ndarray((P, C), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xs, src=x[t:t + 1, :].reshape((P, C)), dge_mode=DGE)
            ns = nl.ndarray((P, C), dtype=bf16, buffer=nl.sbuf)
            rms_norm_shard(xs, gamma3, ns)
            nisa.dma_copy(dst=o_ns[t:t + 1, :].reshape((P, C)), src=ns, dge_mode=DGE)
            qs = nl.ndarray((P, C), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=qs, src=ns)
            _qdq_rows_inplace(qs, P, C)
            nisa.dma_copy(dst=o_qs[t:t + 1, :].reshape((P, C)), src=qs, dge_mode=DGE)
            ne = nl.ndarray((P, C), dtype=bf16, buffer=nl.sbuf)
            rms_norm_shard(xs, gamma3, ne, exact=True)
            nisa.dma_copy(dst=o_ne[t:t + 1, :].reshape((P, C)), src=ne, dge_mode=DGE)
        return o_nr, o_qr, o_ns, o_qs, o_ne

    return sp_row_ops


def _bf16(a):
    import neuron_dtypes as dt

    return torch.from_numpy(dt.static_cast(np.asarray(a), np.float32)).to(torch.bfloat16)


@pytest.mark.parametrize("scale", [1.0, 30.0])
def test_row_shard_norm_and_qdq_match_the_row_ops(scale):
    import neuron_dtypes as dt
    import nki.language as nl

    from vllm_neuron.model.qwen3_5_moe.moe_block_common import split_gamma_bf16x3

    g = torch.Generator().manual_seed(3)
    x = (torch.randn(T, H, generator=g) * scale).to(torch.bfloat16)
    x[0, :64] = 0.0  # zero groups
    x[1, 5] = 400.0 * scale  # an outlier
    gamma3 = split_gamma_bf16x3(1.0 + 0.1 * torch.randn(H, generator=g))
    nr, qr, ns, qs, ne = (_bf16(o) for o in _kernel()(dt.static_cast(x.float().numpy(), nl.bfloat16),
                                                   dt.static_cast(gamma3.float().numpy(), nl.bfloat16)))
    # normed: the host fp64 norm, and the row op; at most one bf16 ulp apart
    xf = x.double()
    ref = (gamma3.double().sum(0) * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6))
    ulp = lambda a: (a.double().abs() * 2.0 ** -7).clamp(min=2.0 ** -126)  # noqa: E731  (bf16: 8 significant bits)
    for name, o in (("rows", nr), ("shard", ns)):
        assert ((o.double() - ref).abs() <= ulp(ref)).all(), f"{name}: normed more than one ulp from fp64"
    assert torch.equal(ne.view(torch.int16), nr.view(torch.int16)), "exact=True differs from rms_norm_rows"
    diff = (nr.view(torch.int16) != ns.view(torch.int16))
    print(f"normed: {int(diff.sum())} of {diff.numel()} elements differ (rows vs shard)")
    assert diff.float().mean() < 0.01
    # QDQ: identical in every 32-group whose normed values are identical
    same_g = ~diff.reshape(T, H // 32, 32).any(-1)
    qeq = (qr.view(torch.int16) == qs.view(torch.int16)).reshape(T, H // 32, 32).all(-1)
    assert bool(qeq[same_g].all()), "QDQ differs in a group with identical inputs"
    assert int(same_g.sum()) > 0.9 * same_g.numel()
