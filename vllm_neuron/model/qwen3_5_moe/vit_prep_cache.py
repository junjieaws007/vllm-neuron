# SPDX-License-Identifier: Apache-2.0
"""Per-frame host tables for the Qwen3-VL vision encoder (scene 1 videos, QWEN3VL_FRAME_TABLES=1).

model_common.embed_multimodal caches the rotary / position-interpolation tables and their block-packed copies by the
whole expanded grid, so every new video length (frame count T) misses and recomputes them on the host (~25-40 ms per
request on a loaded host, on every rank, while the device idles). A video is packed per frame and every frame of a
video has the same [1, H, W] grid, so:
  - compute_rotary_pos_emb / compute_position_indices_and_weights run once per (H, W) frame and are tiled T times;
  - packed_grid_tables tiles one packed full block (frames_per_block frames) when the assignment is the sequential
    per-frame fill, and falls back to the original otherwise.
Patched from outside (model_common / vision_block_packing source lines do not move). The results are the original
functions' values (checked by tools/vit_prep_cache_check.py).
"""
import torch

from vllm_neuron.model.qwen3_vl import model_common
from vllm_neuron.model.qwen3_vl.utils import vision_block_packing as vbp

_ORIG_ROT = model_common.compute_rotary_pos_emb
_ORIG_POS = model_common.compute_position_indices_and_weights
_ORIG_PACKED = vbp.packed_grid_tables
_FRAME: dict = {}
_BLOCK: dict = {}


def _same_frames(grid):
    rows = grid.reshape(-1, 3)
    if rows.shape[0] < 2 or int(rows[0, 0]) != 1:
        return None
    return rows.shape[0] if bool((rows == rows[:1]).all()) else None


def compute_rotary_pos_emb(grid_thw, *args, **kw):
    n = _same_frames(grid_thw)
    if n is None:
        return _ORIG_ROT(grid_thw, *args, **kw)
    key = ("rot", tuple(grid_thw.reshape(-1, 3)[0].tolist()), args, tuple(sorted(kw.items())))
    one = _FRAME.get(key)
    if one is None:
        one = _FRAME[key] = _ORIG_ROT(grid_thw.reshape(-1, 3)[:1], *args, **kw)
    return tuple(t.repeat(n, *([1] * (t.dim() - 1))) for t in one)


def compute_position_indices_and_weights(grid_thw, *args, **kw):
    n = _same_frames(grid_thw)
    if n is None:
        return _ORIG_POS(grid_thw, *args, **kw)
    key = ("pos", tuple(grid_thw.reshape(-1, 3)[0].tolist()), args, tuple(sorted(kw.items())))
    one = _FRAME.get(key)
    if one is None:
        one = _FRAME[key] = _ORIG_POS(grid_thw.reshape(-1, 3)[:1], *args, **kw)
    return tuple(t.repeat(*([1] * (t.dim() - 1)), n) for t in one)  # [4, H*W] -> [4, n*H*W]


def _sequential_fill(assignment, tokens_per_image):
    """frames_per_block if bins are [0..k), [k..2k), ... (then empty bins) of equal-size frames, else None."""
    if len(set(tokens_per_image)) != 1:
        return None
    n = len(tokens_per_image)
    bins = [sorted(b) for b in assignment.bins]
    k = len(bins[0]) if bins else 0
    if k == 0:
        return None
    i = 0
    for b in bins:
        want = list(range(i, min(i + k, n)))
        if b != want:
            return None if b else (k if i >= n else None)
        i += len(b)
    return k if i == n else None


def packed_grid_tables(grid_key, assignment, tokens_per_image, cos, sin, pos_emb_idx, pos_emb_weight):
    flat = grid_key[0] if isinstance(grid_key, tuple) and grid_key and isinstance(grid_key[0], tuple) else ()
    same_grid = len(flat) >= 3 and len(flat) % 3 == 0 and flat == flat[:3] * (len(flat) // 3)
    k = _sequential_fill(assignment, tokens_per_image) if same_grid else None
    if k is None:
        return _ORIG_PACKED(grid_key, assignment, tokens_per_image, cos, sin, pos_emb_idx, pos_emb_weight)
    hw, n, nb, bs = tokens_per_image[0], len(tokens_per_image), assignment.num_blocks, assignment.block_size
    tkey = (tuple(grid_key[0][:3]), grid_key[1:], hw, k, bs, cos.dtype, pos_emb_weight.dtype, tuple(cos.shape[1:]))
    tpl = _BLOCK.get(tkey)
    if tpl is None:  # one full block of k frames, from the first k frames (all frames are the same grid)
        sub = vbp.BlockAssignment(bins=[list(range(k))], num_blocks=1, block_size=bs)
        tpl = _BLOCK[tkey] = (
            _ORIG_PACKED(("vit_prep_cache", tkey), sub, [hw] * k, cos[:k * hw], sin[:k * hw],
                         pos_emb_idx[:, :k * hw], pos_emb_weight[:, :k * hw]))
    full, rem = divmod(n, k)
    used = full + (1 if rem else 0)
    out = []
    for ti, t in enumerate(tpl):  # cos/sin [1, bs, D]; idx/weight [4, 1, bs]
        blk_dim = 0 if ti < 2 else 1
        parts = [t.expand(*(full if d == blk_dim else -1 for d in range(t.dim())))] if full else []
        if rem:
            last = torch.zeros_like(t)
            sl = [slice(None)] * t.dim(); sl[blk_dim + 1] = slice(0, rem * hw)
            last[tuple(sl)] = t[tuple(sl)]
            parts.append(last)
        if nb > used:
            shp = list(t.shape); shp[blk_dim] = nb - used
            parts.append(t.new_zeros(shp))
        out.append(torch.cat(parts, dim=blk_dim).contiguous())
    return tuple(out)


model_common.compute_rotary_pos_emb = compute_rotary_pos_emb
model_common.compute_position_indices_and_weights = compute_position_indices_and_weights
vbp.packed_grid_tables = packed_grid_tables
model_common.packed_grid_tables = packed_grid_tables  # model_common imports the name
