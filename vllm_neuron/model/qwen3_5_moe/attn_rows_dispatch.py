# SPDX-License-Identifier: Apache-2.0
"""Decode attention of Qwen3_5MoeAttention in chunks of at most 128 rows when head_dim > 128.

nkilib attention_block_tkg takes the tiled Q/K path for d_head > 128, and that path needs B * S_tkg <= 128 (one partition
tile). Qwen3.5-122B-A10B has head_dim 256, so a decode batch of 256 rows fails at trace time ("d_head>128 tiled Q/K path
requires B*S_tkg <= pmax"). This module wraps Qwen3_5MoeAttention._decode_attention_rows: for more than 128 rows it calls
the original method on each chunk of 128 rows and concatenates the results. Each row reads only the K/V of its own
sequence, so the chunks read the same K/V bytes as one call. The QKV weights are read once for each chunk.

Each call takes the KV data parallel path of attn_kvdp.py when VLLM_NEURON_BACKEND_QWEN35_DECODE_KVDP is set.

The wrapper lives outside model_bf16.py, so the lines of the traced prefill code do not move and the prefill NEFFs in the
compile cache stay valid.
"""

import torch

from .model_bf16 import Qwen3_5MoeAttention

_ORIG_DECODE_ATTENTION_ROWS = Qwen3_5MoeAttention._decode_attention_rows
_MAX_ROWS = 128  # the partition tile of the d_head > 128 path


def _rows(t: torch.Tensor, B: int, b0: int, b1: int) -> torch.Tensor:
    """Rows [b0, b1) of the batch of t, whose first dimension is B or B * S (row major)."""
    n = t.shape[0]
    assert n % B == 0, (tuple(t.shape), B)
    s = n // B
    return t[b0 * s:b1 * s]


def _attention_rows(self, X, positions, cos, sin, block_table, B, S_decode, S_ctx, block_size):
    """One kernel call: KV data parallel (attn_kvdp.py) if it applies, else the original method."""
    from .attn_kvdp import kvdp_decode_attention_rows, use_kvdp

    if use_kvdp(self, B, S_decode):
        return kvdp_decode_attention_rows(self, X, positions, cos, sin, block_table, B, S_decode, S_ctx, block_size)
    return _ORIG_DECODE_ATTENTION_ROWS(self, X, positions, cos, sin, block_table, B, S_decode, S_ctx, block_size)


def _decode_attention_rows_chunked(self, X, positions, cos, sin, block_table, B, S_decode, S_ctx, block_size):
    if self.head_dim <= 128 or B * S_decode <= _MAX_ROWS:
        return _attention_rows(self, X, positions, cos, sin, block_table, B, S_decode, S_ctx, block_size)
    Bc = _MAX_ROWS // S_decode
    pos = positions.reshape(B * S_decode)
    outs, ks, vs = [], [], []
    for b0 in range(0, B, Bc):  # chunks of Bc rows; the last chunk takes the rest (e.g. 128 + 64 for a 192-row bucket)
        b1 = min(b0 + Bc, B)
        n = b1 - b0
        o, k, v = _attention_rows(
            self, X[b0:b1], _rows(pos, B, b0, b1), _rows(cos, B, b0, b1), _rows(sin, B, b0, b1),
            block_table[b0:b1], n, S_decode, S_ctx, block_size)
        # o [n * S, H]; k [D, n, S] (head-dim major); v [n, S, D]
        assert o.shape[0] == n * S_decode and k.shape[1] == n and v.shape[0] == n, (o.shape, k.shape, v.shape)
        outs.append(o)
        ks.append(k)
        vs.append(v)
    return torch.cat(outs, dim=0), torch.cat(ks, dim=1), torch.cat(vs, dim=0)


Qwen3_5MoeAttention._decode_attention_rows = _decode_attention_rows_chunked
