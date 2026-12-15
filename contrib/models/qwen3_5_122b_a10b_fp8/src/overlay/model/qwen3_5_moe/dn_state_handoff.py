# SPDX-License-Identifier: Apache-2.0
"""DeltaNet state handoff from the row-group prefill (mixer at TP32 in four 32-rank row groups) into the TP128 decode
caches.

Row-group prefill rank 32 g + j (row group g, j = rank % 32) ends a step with, for its group's B_g sequences and each of
the 45 DeltaNet layers:
  final_states [L, B_g, 2, Dk, Dv]   fp32, v heads 2 j and 2 j + 1, the HF [Dk, Dv] layout
  conv_states  [L, B_g, 512, K - 1]  bf16, channels q | k of k head j // 2 (Dk each) | v of heads 2 j, 2 j + 1 (Dv each)
Decode rank r (TP128 with the v head split in two Dv halves, weight_loaders_bf16.deltanet_qkv_weight_loader) owns
v head r // 2, Dv half r % 2, and the q / k channels of k head r // 8:
  recurrent_state_cache [slots, 1, Dk, Dv / 2]  fp32 (with DN_STATE_VK the bytes of S^T in that declared shape)
  conv_state_cache      [slots, 2 Dk + Dv / 2, K - 1]  bf16
So prefill rank (g, j) feeds decode ranks 4 j .. 4 j + 3 (chunk c = r % 4 = 2 * local head + Dv half, same k head), and
decode rank r receives from the four ranks (g', r // 4), one per row group. pack_dn_state_handoff builds the four
chunks, dn_state_exchange moves them (two all_to_alls for all layers), unpack_dn_state_handoff writes them at
the step's state slots (in step order, group g's sequences at [g B_g, (g + 1) B_g)).
"""
import torch

N_GROUPS = 4  # row groups of 32 ranks (TP128)
CHUNKS = 4  # decode ranks per prefill rank: 2 v heads x 2 Dv halves


def handoff_payload_len(dk: int, dv_half: int, kc: int) -> int:
    """fp32 words per (layer, sequence) in a chunk: the Dv half of one v head's state, then its conv channels
    (2 Dk + Dv / 2, K - 1), bf16 values carried as fp32 (exact). Not bf16 pairs bit-cast to fp32 words: the model's
    graph capture rejects the dtype view ("Expected all tensors in the given list to be XLA tensors")."""
    return dk * dv_half + (2 * dk + dv_half) * kc


def pack_dn_state_handoff(final_states: torch.Tensor, conv_states: torch.Tensor, state_vk: bool,
                          final_states_vk: bool = False, order_after: torch.Tensor | None = None) -> torch.Tensor:
    """[4, L, B_g, P] fp32 send chunks of prefill rank (g, j); chunk t goes to decode rank 4 j + t (local v head t // 2,
    Dv half t % 2). With state_vk the state rows are S^T (Dv / 2 rows of Dk), the bytes the decode cache holds.
    final_states_vk: final_states hold the bytes of S^T in their declared [Dk, Dv] shape (the producer's DN_STATE_VK
    layout, e.g. the GDN kernel's cache layout) instead of HF S.
    order_after: a tensor that the send chunks must wait for (the exchange then starts after it). The chunks keep the
    same bytes. The edge goes on the conv part only (about 10% of the words), in the same pass as its fp32 cast."""
    L, Bg, nh, dk, dv = final_states.shape
    assert nh == 2 and dv % 2 == 0 and final_states.dtype == torch.float32
    if final_states_vk:  # S^T bytes -> HF S
        final_states = final_states.reshape(L, Bg, nh, dv, dk).transpose(-1, -2)
    dvh = dv // 2
    _, _, cd, kc = conv_states.shape
    assert cd == 2 * dk + nh * dv and conv_states.dtype == torch.bfloat16
    rec = final_states.reshape(L, Bg, 2, dk, 2, dvh).permute(2, 4, 0, 1, 3, 5)  # [head, half, L, Bg, Dk, Dv/2]
    if state_vk:
        rec = rec.transpose(-1, -2)
    rec = rec.reshape(CHUNKS, L, Bg, dk * dvh)
    qk = conv_states[:, :, :2 * dk]  # same k head for all four chunks
    v = conv_states[:, :, 2 * dk:].reshape(L, Bg, CHUNKS, dvh, kc)  # v columns: head 2j (halves 0, 1), head 2j+1
    conv = torch.cat([qk.unsqueeze(0).expand(CHUNKS, L, Bg, 2 * dk, kc), v.permute(2, 0, 1, 3, 4)], dim=3)
    conv = conv.to(torch.float32).reshape(CHUNKS, L, Bg, -1)  # bf16 values in fp32, exact
    if order_after is not None:
        from .model_bf16 import _after

        conv = _after(conv, order_after)
    out = torch.cat([rec, conv], dim=-1)
    assert out.shape[-1] == handoff_payload_len(dk, dvh, kc)
    return out


def unpack_dn_state_handoff(recv: torch.Tensor, state_slots: torch.Tensor, rec_caches, conv_caches) -> None:
    """recv [4 groups, L, B_g, P] fp32 on decode rank r (row group g's chunk from rank (g, r // 4)): write layer l's
    states into rec_caches[l] [slots, 1, Dk, Dv / 2] and conv_caches[l] [slots, 2 Dk + Dv / 2, K - 1] at state_slots
    [4 B_g] (step order = group order)."""
    G, L, Bg, P = recv.shape
    assert G == N_GROUPS and len(rec_caches) == len(conv_caches) == L and state_slots.numel() == G * Bg
    _, _, dk, dvh = rec_caches[0].shape
    _, cdr, kc = conv_caches[0].shape
    assert P == handoff_payload_len(dk, dvh, kc) and cdr == 2 * dk + dvh
    slots = state_slots.reshape(-1).to(torch.long)
    n_rec = dk * dvh
    rec = recv[..., :n_rec].reshape(G, L, Bg, 1, dk, dvh)  # the declared cache shape (S^T bytes with state_vk)
    conv = recv[..., n_rec:].reshape(G, L, Bg, cdr, kc)  # bf16 values in fp32: the cache's .to() below is exact
    for layer in range(L):
        rec_caches[layer].index_copy_(0, slots, rec[:, layer].reshape(G * Bg, 1, dk, dvh).to(rec_caches[layer].dtype))
        conv_caches[layer].index_copy_(0, slots, conv[:, layer].reshape(G * Bg, cdr, kc).to(conv_caches[layer].dtype))


SUB = 32  # sub-blocks per chunk: one per member of a row group in the first all_to_all
MAX_A2A_BYTES = 16 << 20  # per rank and all_to_all: larger exchanges run in pieces (see dn_state_exchange)
ROW_GROUPS = tuple(tuple(range(32 * g, 32 * g + 32)) for g in range(N_GROUPS))  # replica-group cells, ranks in order
WORLD_GROUP = (tuple(range(128)),)


def dn_state_exchange(send: torch.Tensor, a2a=None, max_bytes=None) -> torch.Tensor:
    """[4 chunks, L, B_g, P] on prefill rank (g, j) -> [4 groups, L, B_g, P] on decode rank r (chunk r % 4 of rank
    (g, r // 4) for g = 0..3): an all_to_all within the row group, then one over the world. The layouts are the same on
    every rank (no rank-dependent index). In rank bits, r = (g | j) with data c becomes (j | c) with data g; every chunk
    is cut in SUB sub-blocks s, the send buffer is [s, c, sub]:
      row group: block s to member s          -> rank (g | s), data [j, c, sub]
      world:     block 4 j + c to rank 4 j + c -> rank (j | c), data [g, s, sub]
    No route over the groups trn3 takes (LNC1; nccom-test and NEFF load) has fewer steps: collective_permute's
    arbitrary pairs are rejected ("cross-JBOG connection not possible"), and so are all_to_alls over stride-4 sets (32
    or 8 ranks); the strided 4-sets {k + 32 g} work but leave j's move to a world step anyway.
    a2a(x [n, E], cells) -> [n, E]: block i of x to member i of this rank's cell, block i of the result from member i.
    nccom-test, 11 MiB per rank: row-group all_to_all 417.7 us, world 539.9 us.
    An exchange above max_bytes (default MAX_A2A_BYTES) per rank runs as pieces, each a slice of every sub-block."""
    a2a = a2a or _a2a_nki
    max_bytes = MAX_A2A_BYTES if max_bytes is None else max_bytes
    C, L, Bg, P = send.shape
    E = L * Bg * P
    n_pieces = max(1, -(-C * E * send.element_size() // max_bytes))
    pad = (-E) % (SUB * n_pieces)
    x = send.reshape(C, E)
    if pad:
        x = torch.cat([x, x.new_zeros(C, pad)], dim=1)
    sub_p = (E + pad) // (SUB * n_pieces)
    # piece p of sub-block s of chunk c: [p, s, c, sub_p], so every piece is one contiguous [s, c, sub_p] send buffer
    x = x.reshape(C, SUB, n_pieces, sub_p).permute(2, 1, 0, 3).contiguous()
    recv = []
    for p in range(n_pieces):
        y = a2a(x[p].reshape(SUB, C * sub_p), ROW_GROUPS)  # [j, (c, sub_p)]
        recv.append(a2a(y.reshape(SUB * C, sub_p), WORLD_GROUP))  # [(g, s), sub_p]
    recv = torch.stack(recv).permute(1, 0, 2) if n_pieces > 1 else recv[0]  # [(g, s), p, sub_p]
    return recv.reshape(N_GROUPS, SUB * n_pieces * sub_p)[:, :E].reshape(N_GROUPS, L, Bg, P)


def make_ag_a2a(row_group, world_group, rank: torch.Tensor):
    """dn_state_exchange's a2a as all_gather + a slice (VLLM_NEURON_BACKEND_QWEN35_DN_HANDOFF_AG; NF.all_to_all's trn2
    path): over a cell of n members, gather every member's x [n, E] (member m's blocks at rows m n .. m n + n - 1) and keep
    block k of each, k = this rank's index in the cell (rank % n for the row groups, rank for the world), taken from the
    rank tensor (one graph for all ranks). n times the all_to_all's traffic. row_group / world_group: the group
    coordinators of ROW_GROUPS (the prefill row group) and WORLD_GROUP (the TP group)."""

    def a2a(x: torch.Tensor, cells) -> torch.Tensor:
        group = row_group if cells == ROW_GROUPS else world_group
        assert cells in (ROW_GROUPS, WORLD_GROUP) and group.world_size == len(cells[0])
        n = group.world_size
        k = (rank.reshape(-1)[:1].to(torch.int64) % n)
        g = group.all_gather(x.contiguous(), dim=0)  # [n * n, E]
        return g.reshape(n, n, -1).index_select(1, k).reshape(n, -1)

    return a2a


def _a2a_nki(x: torch.Tensor, cells) -> torch.Tensor:
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    return wrap_nki(dn_state_a2a_kernel)[1](x.contiguous(), cells=cells)


def dn_state_a2a_kernel(x, cells=()):
    """NKI: all_to_all of x [n, E] over the replica group `cells` (n members per cell), block i to member i
    (LNC1 collective buffers in private HBM; NEFF I/O can't be collective I/O)."""
    import nki.collectives as ncc
    import nki.isa as nisa
    import nki.language as nl

    n, E = x.shape
    src = nl.ndarray((n, E), dtype=x.dtype, buffer=nl.private_hbm)
    dst = nl.ndarray((n, E), dtype=x.dtype, buffer=nl.private_hbm)
    out = nl.ndarray((n, E), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=src, src=x)
    ncc.all_to_all(srcs=[src], dsts=[dst], replica_group=ncc.ReplicaGroup([list(c) for c in cells]), collective_dim=0)
    nisa.dma_copy(dst=out, src=dst)
    return out


def dn_state_handoff(final_states, conv_states, state_slots, targets, group_size=32, final_states_vk=False, a2a=None,
                     order_after=None):
    """The row-group prefill's end-of-step entry point (Qwen3_5MoeModel.forward, once after the layer loop): pack this
    TP32 rank's final states, exchange them, write the TP128 decode caches of `targets` (the layers' TP128 GatedDeltaNet
    modules) at state_slots (all B sequences of the step, step order; rank 32 g + j's are [g B_g, (g + 1) B_g)).
    final_states_vk: the layout of final_states (the producing module's state_vk); the targets' state_vk sets the
    caches' layout, so producer and consumer layouts are both explicit. a2a: dn_state_exchange's all_to_all (default the
    NKI kernel; make_ag_a2a on trn2; tests: the CPU simulation).
    order_after: the exchange starts after this tensor (pack_dn_state_handoff); the caches get the same bytes."""
    assert group_size == 32
    state_vk = bool(targets[0].state_vk)
    assert all(bool(t.state_vk) == state_vk for t in targets)
    recv = dn_state_exchange(pack_dn_state_handoff(final_states, conv_states, state_vk, final_states_vk,
                                                   order_after=order_after), a2a=a2a)
    unpack_dn_state_handoff(recv, state_slots, [t.recurrent_state_cache for t in targets],
                            [t.conv_state_cache for t in targets])
