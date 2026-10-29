# SPDX-License-Identifier: Apache-2.0
"""gdn_prefill_kernel (the Gated DeltaNet chunked prefill as one NKI kernel) vs the model's torch path
torch_chunk_gated_delta_rule_masked (chunk 64, HF's row-by-row solve), both from the same fp32 inputs (bf16 values,
as the model's conv output), on the TP128 per-rank shapes: 1 V head (Dv 64 of a split head), its K head (D 128).
The kernel's (I - M)^-1 is a blocked inverse, so outputs and final states match up to fp32 association.
Cases: b1 2176 tokens (17 chunks of 128), 2 sequences x 256, 200 tokens (padded to 256), 4 x 2048 (a b128 step), short
rows padded to one chunk (8 x 64 as the b128 short-prompt step's rows under VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_MIN_T,
4 x 64 with identical-key runs, 2 x 40), and runs of 8 / 64 / 128 identical keys with beta near 1 and weak decay (the near-singular solve that repeated tokens give:
a 32 x 32 doubling inverse is 20x off at a 32-token run). Needs a Neuron device: NEURON_PLATFORM_TARGET_OVERRIDE=trn3 (or trn2)
NEURON_LOGICAL_NC_CONFIG=1, runtime 2.35.
"""
import numpy as np
import pytest
import torch

D, DV = 128, 64


def _inputs(B, T, seed, run=0):
    g = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    q = torch.randn(B, T, 1, D, generator=g).to(bf)
    k = torch.randn(B, T, 1, D, generator=g).to(bf)
    if run:  # runs of identical keys (repeated tokens), beta near 1, decay near 0: (I - M) is near singular
        k = k[:, ::run].repeat_interleave(run, dim=1)[:, :T]
    v = torch.randn(B, T, 1, DV, generator=g).to(bf)
    a = torch.randn(B, T, 1, generator=g)
    gl = -torch.exp(torch.tensor(-4.0 if run else 0.0)) * torch.nn.functional.softplus(a - 2.0)  # A * softplus(a + dt)
    beta = torch.sigmoid(torch.randn(B, T, 1, generator=g) + (4.0 if run else 0.0)).to(bf)
    return [x.float() for x in (q, k, v)] + [gl.float(), beta.float()]


@pytest.mark.parametrize("B,T,C,run", [(1, 2176, 128, 0), (2, 256, 128, 0), (1, 200, 128, 0), (4, 2048, 128, 0),
                                       (8, 64, 128, 0), (4, 64, 128, 16), (2, 40, 128, 0),
                                       (1, 512, 128, 8), (1, 512, 128, 64), (2, 512, 128, 128)])
def test_gdn_prefill_kernel_matches_the_torch_path(B, T, C, run):
    from vllm_neuron.model.qwen3_5_moe.delta_rule_chunked import torch_chunk_gated_delta_rule_masked
    from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import gdn_prefill_inputs, gdn_prefill_kernel

    q, k, v, gl, beta = _inputs(B, T, seed=T + B, run=run)
    ref_out, ref_state = torch_chunk_gated_delta_rule_masked(
        q, k, v, gl, beta, chunk_size=64, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    tensors, c = gdn_prefill_inputs(q, k, v, gl, beta, chunk_size=C)
    out, state = gdn_prefill_kernel[1](*(t.numpy() for t in tensors), **c)
    Tp = c["N"] * C
    out = torch.from_numpy(np.asarray(out, dtype=np.float32)).reshape(B, 1, Tp, DV)[:, :, :T].transpose(1, 2)
    state = torch.from_numpy(np.asarray(state, dtype=np.float32)).reshape(B, 1, D, DV)
    eo = ((out - ref_out).abs().max() / ref_out.abs().max()).item()
    es = ((state - ref_state).abs().max() / ref_state.abs().max()).item()
    ro = ((out - ref_out).pow(2).mean().sqrt() / ref_out.pow(2).mean().sqrt()).item()
    print(f"B={B} T={T} C={C} run={run}: out max rel {eo:.2e} (rms rel {ro:.2e}, |ref| {ref_out.abs().max():.3e}); "
          f"state max rel {es:.2e}")
    tol = 1e-4
    assert torch.isfinite(out).all() and torch.isfinite(state).all()
    assert eo < tol and es < tol


@pytest.mark.parametrize("B,T", [(1, 2176), (4, 2048)])
def test_gdn_prefill_kernel_state_vk_is_the_transposed_state(B, T):
    """state_vk (VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK: the final state stored as S^T [Dv, D] per head, the decode
    cache layout) vs the default store: the same output and the transposed state, bit for bit (a PE transpose)."""
    from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import gdn_prefill_inputs, gdn_prefill_kernel

    q, k, v, gl, beta = _inputs(B, T, seed=T + B + 1)
    tensors, c = gdn_prefill_inputs(q, k, v, gl, beta, chunk_size=128)
    args = [t.numpy() for t in tensors]
    out, state = (np.asarray(x, dtype=np.float32) for x in gdn_prefill_kernel[1](*args, **c))
    out_vk, state_vk = (np.asarray(x, dtype=np.float32) for x in gdn_prefill_kernel[1](*args, **c, state_vk=True))
    state_vk = state_vk.reshape(-1, DV, D).transpose(0, 2, 1)
    print(f"B={B} T={T}: out equal {np.array_equal(out_vk, out)}, state^T equal "
          f"{np.array_equal(state_vk, state.reshape(-1, D, DV))}")
    assert np.array_equal(out_vk, out) and np.array_equal(state_vk, state.reshape(-1, D, DV))
