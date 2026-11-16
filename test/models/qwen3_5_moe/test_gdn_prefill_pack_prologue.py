# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK on the DN prologue kernel path (CPU, NKI simulator):
chunk_gated_delta_rule_nki_from_proj(pack=True) cuts the prologue kernel's [B HV, Tp, .] outputs to gdn_pack_seg(T) rows and
packs C / seg (batch, value head) chains per chunk. Its output and final state equal the unpacked call's bit for bit (one
value head, TP128's split head; two value heads, a prefill row group; padding inside the sequences; a chain count that is
not a multiple of the pack, padded with zero chains; both state layouts), and it falls back to the unpacked call where no
segment fits (T at least half a chunk) or the call continues a sequence (prior states).

Run:
    pytest test/models/qwen3_5_moe/test_gdn_prefill_pack_prologue.py -v
"""
import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
pytest.importorskip("libtorch_neuronx_lite")

from vllm_neuron.model.qwen3_5_moe import gdn_prefill_kernel as gk  # noqa: E402

Dk, K = 128, 4
bf = torch.bfloat16


def _np(x):
    import ml_dtypes
    return x.float().numpy().astype(ml_dtypes.bfloat16) if x.dtype == bf else x.numpy()


@pytest.fixture
def sim(monkeypatch):
    import libtorch_neuronx_lite.nki.nki_hop as hop
    calls = []

    def fake_wrap(kernel):
        def run(*args, **kw):
            calls.append((kernel.__name__ if hasattr(kernel, "__name__") else str(kernel), kw.get("pack", 1), kw.get("H")))
            kw = {k: (_np(v) if isinstance(v, torch.Tensor) else v) for k, v in kw.items()}
            outs = nki.simulate(kernel)(*(_np(a) if isinstance(a, torch.Tensor) else a for a in args), **kw)
            return [torch.from_numpy(np.asarray(o, dtype=np.float32)) for o in outs]
        return None, run

    monkeypatch.setattr(hop, "wrap_nki", fake_wrap)
    return calls


def _inputs(B, T, HV, Dvh, seed, pad=True):
    g = torch.Generator().manual_seed(seed)
    cd = 2 * Dk + HV * Dvh
    p = torch.randn(B, T, cd + HV * Dvh + 2 * HV, generator=g).to(bf)
    conv_w = (torch.randn(cd, K, generator=g) * 0.5).to(bf)
    mask = torch.ones(B, T)
    if pad:  # right padding of different lengths, as b128S's 15-20-token prompts in the 32 bucket
        for b in range(B):
            mask[b, T - (b * 3) % (T // 2):] = 0
    A_log = torch.log(torch.rand(HV, generator=g) * 15 + 1).to(bf)
    dt_bias = torch.randn(HV, generator=g).to(bf)
    gp = torch.stack([-A_log.float().exp(), dt_bias.float()], dim=-1)
    return p, conv_w, mask, gp


@pytest.mark.parametrize("B, T, HV, Dvh, state_vk", [
    (8, 32, 2, 128, False),   # a b128S row group: 16 chains, pack 4
    (8, 32, 2, 128, True),
    (6, 20, 1, 64, False),    # TP128's split head, 6 chains: padded to 8 (pack 4)
    (3, 64, 2, 128, True),    # seg 64, pack 2, 6 chains
    (5, 16, 1, 64, True),     # seg 16, pack 8, 5 chains padded to 8
])
def test_packed_from_proj_equals_unpacked(sim, B, T, HV, Dvh, state_vk):
    p, conv_w, mask, gp = _inputs(B, T, HV, Dvh, seed=B * 100 + T)
    ref_out, ref_state = gk.chunk_gated_delta_rule_nki_from_proj(p, conv_w, mask, gp, Dk, Dvh, state_vk=state_vk, HV=HV)
    n_ref = len(sim)
    out, state = gk.chunk_gated_delta_rule_nki_from_proj(p, conv_w, mask, gp, Dk, Dvh, state_vk=state_vk, HV=HV, pack=True)
    seg = gk.gdn_pack_seg(T, 128)
    assert sim[n_ref:][-1][1] == 128 // seg  # the GDN call ran packed
    assert out.shape == ref_out.shape and out.dtype == ref_out.dtype and state.shape == ref_state.shape
    assert torch.equal(out, ref_out)
    assert torch.equal(state, ref_state)


def test_no_pack_where_no_segment_fits_or_states_continue(sim):
    p, conv_w, mask, gp = _inputs(2, 96, 2, 128, seed=3)  # 96 > 64: no segment
    gk.chunk_gated_delta_rule_nki_from_proj(p, conv_w, mask, gp, Dk, 128, HV=2, pack=True)
    assert sim[-1][1] == 1
    B, T, HV, Dvh = 4, 32, 2, 128
    p, conv_w, mask, gp = _inputs(B, T, HV, Dvh, seed=4)
    conv0 = torch.zeros(B, 2 * Dk + HV * Dvh, K - 1, dtype=bf)
    s0 = torch.zeros(B, HV, Dk, Dvh)
    gk.chunk_gated_delta_rule_nki_from_proj(p, conv_w, mask, gp, Dk, Dvh, HV=HV, conv_state=conv0, initial_state=s0,
                                            pack=True)
    assert sim[-1][1] == 1  # a continued chunk keeps the unpacked kernel (packing needs zero initial states)
