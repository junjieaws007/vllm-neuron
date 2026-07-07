"""Quick test: verify chunked delta rule implementations match HF."""
import os
import torch
torch.set_num_threads(1)
from vllm_neuron.model.qwen3_5_moe.delta_rule_chunked import torch_chunk_gated_delta_rule_unrolled, torch_chunk_gated_delta_rule_masked
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import torch_chunk_gated_delta_rule as hf_torch_chunk_gated_delta_rule


def test():
    torch.manual_seed(42)
    B, T, H, D = 1, 8, 64, 128

    query = torch.randn(B, T, H, D, dtype=torch.bfloat16)
    key = torch.randn(B, T, H, D, dtype=torch.bfloat16)
    value = torch.randn(B, T, H, D, dtype=torch.bfloat16) * 0.1
    g = -torch.rand(B, T, H, dtype=torch.bfloat16) * 0.5
    beta = torch.sigmoid(torch.randn(B, T, H, dtype=torch.bfloat16))

    with torch.no_grad():
        # HF reference: all 64 heads
        hf_out, _ = hf_torch_chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta,
            chunk_size=64, use_qk_l2norm_in_kernel=True,
        )

        # HF 64xH=1
        hf_h1_list = []
        for h in range(H):
            out_h, _ = hf_torch_chunk_gated_delta_rule(
                query[:, :, h:h+1, :], key[:, :, h:h+1, :], value[:, :, h:h+1, :],
                g=g[:, :, h:h+1], beta=beta[:, :, h:h+1],
                chunk_size=64, use_qk_l2norm_in_kernel=True,
            )
            hf_h1_list.append(out_h)
        hf_h1_concat = torch.cat(hf_h1_list, dim=2)

        # Unrolled 64xH=1
        unrolled_h1_list = []
        for h in range(H):
            out_h, _ = torch_chunk_gated_delta_rule_unrolled(
                query[:, :, h:h+1, :], key[:, :, h:h+1, :], value[:, :, h:h+1, :],
                g=g[:, :, h:h+1], beta=beta[:, :, h:h+1],
                chunk_size=64, use_qk_l2norm_in_kernel=True,
            )
            unrolled_h1_list.append(out_h)
        unrolled_h1_concat = torch.cat(unrolled_h1_list, dim=2)

        # Masked 64xH=1
        masked_h1_list = []
        for h in range(H):
            out_h, _ = torch_chunk_gated_delta_rule_masked(
                query[:, :, h:h+1, :], key[:, :, h:h+1, :], value[:, :, h:h+1, :],
                g=g[:, :, h:h+1], beta=beta[:, :, h:h+1],
                chunk_size=64, use_qk_l2norm_in_kernel=True,
            )
            masked_h1_list.append(out_h)
        masked_h1_concat = torch.cat(masked_h1_list, dim=2)

    # Comparisons
    print(f"  HF 64xH=1 vs HF H=64:             max={(hf_out.float() - hf_h1_concat.float()).abs().max():.10f}")
    print(f"  Unrolled 64xH=1 vs HF H=64:        max={(hf_out.float() - unrolled_h1_concat.float()).abs().max():.10f}")
    print(f"  Masked 64xH=1 vs HF H=64:          max={(hf_out.float() - masked_h1_concat.float()).abs().max():.10f}")


def test_real_inputs():
    """Test with real model inputs dumped from test_deltanet."""
    inputs_path = "/home/hnchn/debug_tensors/delta_rule_inputs_all_heads.pt"
    if not os.path.exists(inputs_path):
        print("  Skipped: run test_deltanet first to dump inputs")
        return

    print("  Using real model inputs")
    inputs = torch.load(inputs_path)
    query = inputs['query']
    key = inputs['key']
    value = inputs['value']
    g = inputs['g']
    beta = inputs['beta']

    H = query.shape[2]
    if g.dim() == 4:
        g = g.squeeze(-1)
    if beta.dim() == 4:
        beta = beta.squeeze(-1)

    print(f"  Inputs: query={list(query.shape)} g={list(g.shape)} beta={list(beta.shape)}")

    with torch.no_grad():
        # HF reference: all 64 heads (single-threaded)
        hf_out, _ = hf_torch_chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta,
            chunk_size=64, use_qk_l2norm_in_kernel=True,
        )

        # Unrolled 64xH=1
        unrolled_h1_list = []
        for h in range(H):
            out_h, _ = torch_chunk_gated_delta_rule_unrolled(
                query[:, :, h:h+1, :], key[:, :, h:h+1, :], value[:, :, h:h+1, :],
                g=g[:, :, h:h+1], beta=beta[:, :, h:h+1],
                chunk_size=64, use_qk_l2norm_in_kernel=True,
            )
            unrolled_h1_list.append(out_h)
        unrolled_h1_concat = torch.cat(unrolled_h1_list, dim=2)

    diff = (hf_out.float() - unrolled_h1_concat.float()).abs()
    print(f"  Real inputs: Unrolled 64xH=1 vs HF H=64: max={diff.max():.10f}")

    with torch.no_grad():
        # Masked 64xH=1
        masked_h1_list = []
        for h in range(H):
            out_h, _ = torch_chunk_gated_delta_rule_masked(
                query[:, :, h:h+1, :], key[:, :, h:h+1, :], value[:, :, h:h+1, :],
                g=g[:, :, h:h+1], beta=beta[:, :, h:h+1],
                chunk_size=64, use_qk_l2norm_in_kernel=True,
            )
            masked_h1_list.append(out_h)
        masked_h1_concat = torch.cat(masked_h1_list, dim=2)

    diff_masked = (hf_out.float() - masked_h1_concat.float()).abs()
    print(f"  Real inputs: Masked 64xH=1 vs HF H=64:   max={diff_masked.max():.10f}")


if __name__ == "__main__":
    test()
    test_real_inputs()
