# SPDX-License-Identifier: Apache-2.0
"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_TPAD / ..._PREFILL_MOE_BLOCK_MIN_TPAD (CPU): static EPLB and the
PREFILL_MOE_BLOCK block size apply to long-prompt prefill steps only (sequences padded to >= 1024 tokens by default);
b128S's 128 x 64-row step takes no EPLB and 256-row blocks (d2-321 on trn2: EPLB +27 ms, block 512 +8 ms there).

Run:
    pytest test/models/qwen3_5_moe/test_prefill_tpad_gates.py -v
"""
import pytest
import torch.nn as nn

from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeExperts


def _ex(eplb_slots, block):
    ex = Qwen3_5MoeExperts.__new__(Qwen3_5MoeExperts)
    nn.Module.__init__(ex)
    ex.eplb_slots, ex.block_size = eplb_slots, block
    return ex


@pytest.mark.parametrize("rows,seqs,eplb,block", [
    (16384, 8, True, 512),     # b128 x ~1.5k: 8 x 2048
    (8192, 128, False, 256),   # b128S: 128 x 64
    (4096, 128, False, 256),   # b128S at the 32-token bucket
    (2176, 1, False, 512),     # b1: under EPLB_MIN_ROWS; long sequence keeps the block flag
    (8192, 4, True, 512),      # 4 x 2048
])
def test_tpad_gates(monkeypatch, rows, seqs, eplb, block):
    for v in ("EPLB_MIN_TPAD", "MOE_BLOCK_MIN_TPAD", "EPLB_MIN_ROWS"):
        monkeypatch.delenv(f"VLLM_NEURON_BACKEND_QWEN35_PREFILL_{v}", raising=False)
    ex = _ex(5, 512)
    assert ex._prefill_use_eplb(rows, seqs) is eplb
    assert ex._prefill_block_size(rows, seqs) == block
    assert _ex(0, 512)._prefill_use_eplb(rows, seqs) is False  # a layer the map leaves out


def test_gates_off_by_env(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_TPAD", "1")
    monkeypatch.setenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK_MIN_TPAD", "1")
    ex = _ex(5, 512)
    assert ex._prefill_use_eplb(8192, 128) is True and ex._prefill_block_size(8192, 128) == 512  # the old behavior
