# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT_Q (CPU): with the split attention prefill (PREFILL_ATTN_SPLIT), q's
RMSNorm and rope run on the row group's rows only. Both are per-row ops (the norm over head_dim, the rope with each
token's cos / sin), so q of group g's rows normed and roped there equals group g's block of q normed and roped over all
rows, bit for bit; K keeps all rows. Uses the model's Qwen3_5MoeRMSNorm, apply_rotary_pos_emb and _row_group_rows, and
the q layout of Qwen3_5MoeAttention.forward_prefill ([T, H * D] -> [H, T, D]).

Run:
    pytest test/models/qwen3_5_moe/test_prefill_attn_split_q.py -v
"""
import pytest
import torch

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeRMSNorm, _row_group_rows, apply_rotary_pos_emb

FLAG = "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT_Q"


@pytest.mark.parametrize("G,S,T_pad,H,D,rot", [(4, 2, 16, 1, 256, 64), (4, 1, 32, 2, 64, 16), (2, 3, 8, 1, 32, 8)])
def test_q_on_group_rows_is_the_group_block_of_q_on_all_rows(G, S, T_pad, H, D, rot):
    gen = torch.Generator().manual_seed(G * 100 + S)
    T = G * S * T_pad
    bf = torch.bfloat16
    norm = Qwen3_5MoeRMSNorm(D, 1e-6, bf)
    with torch.no_grad():
        norm.weight.copy_((torch.randn(D, generator=gen) * 0.1).to(bf))
    q = torch.randn(T, H * D, generator=gen).to(bf)
    k = torch.randn(T, D, generator=gen).to(bf)
    cos = torch.randn(T, rot, generator=gen).to(bf)
    sin = torch.randn(T, rot, generator=gen).to(bf)

    def qk(qx, kx, c, s):
        qh = norm(qx.view(qx.shape[0], H, D).transpose(0, 1))
        kh = norm(kx.view(kx.shape[0], 1, D).transpose(0, 1))
        return qh, kh, c, s

    qa, ka, _, _ = qk(q, k, cos, sin)
    q_all, k_all = apply_rotary_pos_emb(qa, ka, cos, sin)  # today's path
    for g in range(G):
        gt = torch.tensor([g])
        qg, cg, sg = (_row_group_rows(x, gt, G) for x in (q, cos, sin))
        qh, kh, _, _ = qk(qg, k, cos, sin)
        q_g, _ = apply_rotary_pos_emb(qh, qh, cg, sg)  # the flag's path
        _, k_full = apply_rotary_pos_emb(kh, kh, cos, sin)
        want = _row_group_rows(q_all.reshape(H, G * S, T_pad, D), gt, G, dim=1).reshape(H, S * T_pad, D)
        assert torch.equal(q_g, want)
        assert torch.equal(k_full, k_all)


def test_flag_off_by_default(monkeypatch):
    import vllm_neuron.envs as envs

    monkeypatch.delenv(FLAG, raising=False)
    assert envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT_Q is False
    monkeypatch.setenv(FLAG, "1")
    assert envs.VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT_Q is True
