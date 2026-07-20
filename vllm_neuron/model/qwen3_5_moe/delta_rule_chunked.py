"""Unrolled chunked gated delta rule — matches HF's torch_chunk_gated_delta_rule exactly.

Avoids xla::unselect by building the attn matrix row-by-row with torch.stack
instead of in-place assignment. All reads use static slices (compile-time constants
when the loop is unrolled by the XLA compiler).
"""
import torch
import torch.nn.functional as F


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def torch_chunk_gated_delta_rule_unrolled(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    """Chunked gated delta rule — functional (no in-place mutation).

    Produces bit-for-bit identical output to HF's torch_chunk_gated_delta_rule.
    """
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query.float(), dim=-1).to(query.dtype)
        key = _l2norm(key.float(), dim=-1).to(key.dtype)

    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))

    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    # Reshape to chunks: [B, H, num_chunks, chunk_size, D]
    num_chunks = total_sequence_length // chunk_size
    query, key, value, k_beta, v_beta = [
        x.reshape(batch_size, num_heads, num_chunks, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(batch_size, num_heads, num_chunks, chunk_size)

    # Upper triangular mask
    mask_upper = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
    )

    # Chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()

    # Initial attention (lower triangular)
    attn_init = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask_upper, 0)

    # --- Unrolled lower-triangular correction ---
    # HF does:
    #   for i in range(1, chunk_size):
    #       row = attn[..., i, :i].clone()
    #       sub = attn[..., :i, :i].clone()
    #       attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    #
    # We build rows functionally: each new row depends on all previous (already-corrected) rows.
    # Row 0 is unchanged from attn_init.

    rows = []
    rows.append(attn_init[..., 0, :])  # row 0: [B, H, num_chunks, chunk_size]

    for i in range(1, chunk_size):
        # Original row i from attn_init, first i elements
        orig_row_i = attn_init[..., i, :i]  # [B, H, num_chunks, i]

        # Stack previously computed rows [0..i-1], take first i columns
        prev_rows = torch.stack(rows[:i], dim=-2)  # [B, H, num_chunks, i, chunk_size]
        sub = prev_rows[..., :i]  # [B, H, num_chunks, i, i]

        # Correction: (orig_row_i.unsqueeze(-1) * sub).sum(-2) → [B, H, num_chunks, i]
        correction = (orig_row_i.unsqueeze(-1) * sub).sum(-2)
        new_prefix = orig_row_i + correction  # [B, H, num_chunks, i]

        # Build full row: pad new_prefix to chunk_size, rest is 0 (upper triangle is 0)
        new_row = F.pad(new_prefix, (0, chunk_size - i))  # [B, H, num_chunks, chunk_size]
        rows.append(new_row)

    attn = torch.stack(rows, dim=-2)  # [B, H, num_chunks, chunk_size, chunk_size]

    # Add identity
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)

    # Apply attention to get corrected values
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

    # Recurrent state propagation across chunks
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    core_attn_out = torch.zeros_like(value)
    # mask for inter-chunk attention (not used in HF's code for masking, but for the outer loop)

    for i in range(num_chunks):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn_intra = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn_intra @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None

    core_attn_out = core_attn_out.reshape(
        batch_size, num_heads, -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)

    return core_attn_out, last_recurrent_state


def torch_chunk_gated_delta_rule_masked(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    return_chunk0_state=False,
    **kwargs,
):
    """Chunked gated delta rule — masked approach (no in-place mutation, no variable slicing).

    Uses fixed-size [chunk_size, chunk_size] operations with row selectors.
    Suitable for XLA/Neuron compilation.
    """
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1)
        key = _l2norm(key, dim=-1)

    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))

    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    # Reshape to chunks: [B, H, num_chunks, chunk_size, D]
    num_chunks = total_sequence_length // chunk_size
    query, key, value, k_beta, v_beta = [
        x.reshape(batch_size, num_heads, num_chunks, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(batch_size, num_heads, num_chunks, chunk_size)

    # Upper triangular mask
    mask_upper = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
    )

    # Chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()

    # Initial attention (lower triangular)
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask_upper, 0)

    # --- Masked correction loop ---
    # Fixed-size ops: row_i @ attn → correction, applied via selector.
    # No in-place mutation, no variable-size slicing.
    for i in range(1, chunk_size):
        row_i = attn[..., i:i+1, :]  # [B, H, num_chunks, 1, chunk_size]
        # Mask row to only first i elements (matching HF's :i slice)
        row_mask = (torch.arange(chunk_size, device=attn.device) < i).float()  # [chunk_size]
        row_i_masked = row_i * row_mask
        correction = row_i_masked @ attn  # [B, H, num_chunks, 1, chunk_size]
        # Zero out columns >= i (HF only writes to :i)
        col_mask = row_mask  # same mask
        correction = correction * col_mask
        # Apply correction only to row i
        selector = (torch.arange(chunk_size, device=attn.device) == i).float().unsqueeze(-1)  # [chunk_size, 1]
        attn = attn + selector * correction

    # Add identity
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)

    # Apply attention to get corrected values
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

    # Recurrent state propagation across chunks
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    core_attn_out = torch.zeros_like(value)

    chunk0_state = None
    for i in range(num_chunks):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn_intra = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn_intra @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )
        if i == 0:
            chunk0_state = last_recurrent_state

    if not output_final_state:
        last_recurrent_state = None

    core_attn_out = core_attn_out.reshape(
        batch_size, num_heads, -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)

    if return_chunk0_state:
        return core_attn_out, last_recurrent_state, chunk0_state
    return core_attn_out, last_recurrent_state
