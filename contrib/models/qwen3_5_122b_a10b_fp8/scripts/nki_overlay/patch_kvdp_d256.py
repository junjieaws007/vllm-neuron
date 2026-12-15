"""Patch the public nkilib attention_block_tkg for KVDP with d_head > 128 (d-tiled Q/K, q_heads == kv_heads == 1,
ALL_TO_ALL). Idempotent: run once on the host."""
import pathlib
import sys

D = pathlib.Path(sys.argv[1])
blk = D / "attention_block_tkg.py"
shd = D / "attention_block_tkg_sharding.py"

s = blk.read_text()
old = "        allocate_attn_out_on_HBM = not do_out_proj and not out_in_sb and not is_KVDP and not is_CP\n"
new = ("        # d>128 + KVDP: attention_tkg's d-tiled store targets HBM only, so the KVDP output collectives take\n"
       "        # the [B_attn, q_attn, d, S] HBM output (_KVDP_attn_output_all_to_all_hbm).\n"
       "        allocate_attn_out_on_HBM = (not do_out_proj and not out_in_sb and not is_KVDP and not is_CP) or (\n"
       "            is_KVDP and not is_CP and d_head > nl.tile_size.pmax\n"
       "        )\n")
if "is_KVDP and not is_CP and d_head > nl.tile_size.pmax" not in s:
    assert old in s
    s = s.replace(old, new)
    blk.write_text(s)

t = shd.read_text()
if "_KVDP_Q_input_all_to_all_dtiled" not in t:
    # ---- input collectives: d-tiled branch before the shape assertions ----
    anchor = ("    dtype = Q_tkg_sb.dtype\n    kv_dtype = K_tkg_sb.dtype\n"
              "    kernel_assert(K_tkg_sb.dtype == V_tkg_hbm.dtype, f\"K/V dtype mismatch: {K_tkg_sb.dtype} != {V_tkg_hbm.dtype}\")\n")
    assert anchor in t
    t = t.replace(anchor, anchor + '''
    if d_head > nl.tile_size.pmax:
        return _KVDP_attention_input_collectives_dtiled(
            Q_tkg_sb, K_tkg_sb, V_tkg_hbm, q_heads, kv_heads, d_head, KVDP, B, B_attn, S_tkg, replica_group, sbm,
            collective_mode, dynamic_KVDP_rank_sb,
        )
''')
    # ---- output collectives: HBM branch before the shape assertions ----
    anchor2 = "    # Shape assertions\n    q_heads_attn = q_heads * KVDP\n    kv_heads = V_tkg_hbm.shape[1]\n"
    assert anchor2 in t
    t = t.replace(anchor2, '''    if d_head > nl.tile_size.pmax:
        return _KVDP_attn_output_all_to_all_hbm(attn_sb, V_tkg_hbm, q_heads, d_head, KVDP, B_attn, S_tkg,
                                                replica_group, collective_mode)

''' + anchor2)
    t += '''

def _KVDP_attention_input_collectives_dtiled(
    Q_tkg_sb, K_tkg_sb, V_tkg_hbm, q_heads, kv_heads, d_head, KVDP, B, B_attn, S_tkg, replica_group, sbm,
    collective_mode, dynamic_KVDP_rank_sb,
):
    """KVDP input collectives for d_head > pmax: Q / K come d-tiled, [pmax, n_d * B * S] @ SBUF with the d tile
    outermost (attention_tkg's native d > 128 layout). One q head and one kv head per rank, ALL_TO_ALL only.

        Q: (pmax, n_d, KVDP, B_attn*S) @SBUF -> (KVDP, n_d, pmax, B_attn*S) @HBM -> all_to_all dim 0
           -> (pmax, n_d, B_attn, KVDP, S) @SBUF = [pmax, n_d * B_attn * q_attn * S], q heads innermost per row
        K: (pmax, n_d, KVDP, B_attn*S) -> select this rank's batch slice -> [pmax, n_d * B_attn * S] @SBUF
        V: (B, 1, S, d) @HBM -> (B_attn, 1, S, d) @HBM, as the d <= pmax path
    """
    P = nl.tile_size.pmax
    n_d = d_head // P
    BaS = B_attn * S_tkg
    dtype = Q_tkg_sb.dtype
    kv_dtype = K_tkg_sb.dtype
    kernel_assert(d_head % P == 0, f"d_head {d_head} must be a multiple of {P}")
    kernel_assert(q_heads == 1 and kv_heads == 1, f"KVDP d_head > {P}: one q and one kv head per rank, got "
                  f"q_heads={q_heads}, kv_heads={kv_heads}")
    kernel_assert(collective_mode == KVDPCollectiveMode.ALL_TO_ALL, f"KVDP d_head > {P}: ALL_TO_ALL only")
    kernel_assert(KVDP >= 4, f"ALL_TO_ALL requires KVDP >= 4, got {KVDP}")
    kernel_assert(Q_tkg_sb.shape == (P, n_d * B * S_tkg), f"Q_tkg_sb shape {Q_tkg_sb.shape} != {(P, n_d * B * S_tkg)}")
    kernel_assert(K_tkg_sb.shape == (P, n_d * B * S_tkg), f"K_tkg_sb shape {K_tkg_sb.shape} != {(P, n_d * B * S_tkg)}")
    kernel_assert(V_tkg_hbm.shape == (B, 1, S_tkg, d_head), f"V_tkg_hbm shape {V_tkg_hbm.shape}")

    # ---- Q: all_to_all of the KVDP batch slices ----
    Q_src = nl.ndarray((KVDP, n_d, P, BaS), dtype=dtype, buffer=nl.shared_hbm, name="Q_a2a_src_dt")
    for t in range(n_d):
        nisa.dma_copy(Q_src[:, t, :, :].permute((1, 0, 2)), Q_tkg_sb.reshape((P, n_d, KVDP, BaS))[:, t, :, :])
    Q_dst = nl.ndarray((KVDP, n_d, P, BaS), dtype=dtype, buffer=nl.shared_hbm, name="Q_a2a_dst_dt")
    ncc.all_to_all(dsts=[Q_dst], srcs=[Q_src], replica_group=replica_group, collective_dim=0)
    # dst[j, t, p, b*S + s] = q head j (the KVDP rank it came from) of this rank's row b
    Q_out = sbm.alloc_stack((P, n_d * BaS * KVDP), dtype=dtype, buffer=nl.sbuf)
    for t in range(n_d):
        Q_qBS = nl.ndarray((P, KVDP * BaS), dtype=dtype, buffer=nl.sbuf)
        nisa.dma_copy(Q_qBS.reshape((P, KVDP, BaS)), Q_dst[:, t, :, :].permute((1, 0, 2)))
        nisa.tensor_copy(Q_out.reshape((P, n_d, KVDP * BaS))[:, t, :],
                         Q_qBS.reshape((P, KVDP, B_attn, S_tkg)).permute((0, 2, 1, 3)))

    # ---- K: this rank's batch slice, per d tile (dynamic-AP DMA must touch DRAM: stage K in HBM) ----
    K_full = nl.ndarray((n_d, P, B * S_tkg), dtype=kv_dtype, buffer=nl.shared_hbm, name="K_full_dt")
    for t in range(n_d):
        nisa.dma_copy(K_full[t, :, :], K_tkg_sb.reshape((P, n_d, B * S_tkg))[:, t, :])
    K_out = sbm.alloc_stack((P, n_d * BaS), dtype=kv_dtype, buffer=nl.sbuf)
    for t in range(n_d):
        K_view = K_full[t, :, :].reshape((P, KVDP, BaS)).select(dim=1, index=dynamic_KVDP_rank_sb)
        nisa.dma_copy(dst=K_out.reshape((P, n_d, BaS))[:, t, :], src=K_view)

    # ---- V: this rank's batch slice ----
    V_view = (V_tkg_hbm.reshape((KVDP, B_attn, 1, S_tkg, d_head))).select(dim=0, index=dynamic_KVDP_rank_sb)
    V_out = nl.ndarray(V_view.shape, dtype=kv_dtype, buffer=nl.shared_hbm, name="V_tkg_hbm_out_dt")
    nisa.dma_copy(dst=V_out, src=V_view)
    return Q_out, K_out, V_out


def _KVDP_attn_output_all_to_all_hbm(attn_hbm, V_tkg_hbm, q_heads, d_head, KVDP, B_attn, S_tkg, replica_group,
                                     collective_mode):
    """KVDP output collectives for d_head > pmax: attention_tkg wrote [B_attn, q_attn, d, S] @ HBM (q_attn = KVDP:
    one q head per rank). all_to_all sends q head j's rows to rank j, which gets [KVDP, B_attn, d, S] = its own q head
    for all B = KVDP * B_attn rows in row order. Returns ([B, 1, d, S] @ HBM, None): V stays in HBM."""
    P = nl.tile_size.pmax
    kernel_assert(q_heads == 1, f"KVDP d_head > {P}: one q head per rank, got {q_heads}")
    kernel_assert(collective_mode == KVDPCollectiveMode.ALL_TO_ALL, f"KVDP d_head > {P}: ALL_TO_ALL only")
    kernel_assert(attn_hbm.shape == (B_attn, KVDP, d_head, S_tkg),
                  f"attn_hbm shape {attn_hbm.shape} != {(B_attn, KVDP, d_head, S_tkg)}")
    dtype = attn_hbm.dtype
    src = nl.ndarray((KVDP, B_attn, d_head, S_tkg), dtype=dtype, buffer=nl.shared_hbm, name="attn_a2a_src_dt")
    nisa.dma_copy(src.permute((1, 0, 2, 3)), attn_hbm)
    dst = nl.ndarray((KVDP, B_attn, d_head, S_tkg), dtype=dtype, buffer=nl.shared_hbm, name="attn_a2a_dst_dt")
    ncc.all_to_all(dsts=[dst], srcs=[src], replica_group=replica_group, collective_dim=0)
    return dst.reshape((KVDP * B_attn, 1, d_head, S_tkg)), None
'''
    shd.write_text(t)
print("patched")
