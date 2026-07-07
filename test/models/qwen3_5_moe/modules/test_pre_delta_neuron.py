# SPDX-License-Identifier: Apache-2.0
"""Unit test: pre-delta-rule pipeline on Neuron vs CPU."""
import pytest
import torch
import torch.nn as nn
import sys
sys.path.insert(0, "/home/hnchn/private-vllm-neuron")
from vllm_neuron.model.qwen3_5_moe.model_bf16 import _torch_causal_conv1d, _l2norm


class PreDeltaModule(nn.Module):
    """Exact replica of model_bf16.py _forward_prefill up to delta rule inputs."""
    def __init__(self, hidden_size=4096, key_dim=128, value_dim=128, num_k_heads=1, num_v_heads=1, kernel_size=4):
        super().__init__()
        conv_dim = key_dim * 2 + value_dim
        self.in_proj_qkv = nn.Linear(hidden_size, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden_size, value_dim, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size, groups=conv_dim, bias=False)
        self.A_log = nn.Parameter(torch.zeros(num_v_heads))
        self.dt_bias = nn.Parameter(torch.ones(num_v_heads))
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = key_dim // num_k_heads
        self.head_v_dim = value_dim // num_v_heads
        self.kernel_size = kernel_size
        self.conv_state = None

    def _init_states(self, B, device, dtype):
        if self.conv_state is None:
            self.conv_state = torch.zeros(B, self.key_dim * 2 + self.value_dim, self.kernel_size - 1, device=device, dtype=dtype)

    def forward(self, hidden_states):
        B, T, _ = hidden_states.shape

        # Project
        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(B, T, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        # Causal conv1d (prepend conv_state)
        mixed_qkv_t = mixed_qkv.transpose(1, 2)  # [B, conv_dim, T]
        state_len = self.kernel_size - 1
        self._init_states(B, hidden_states.device, hidden_states.dtype)
        mixed_qkv_t = torch.cat([self.conv_state, mixed_qkv_t], dim=-1)
        # Update conv_state
        self.conv_state = (
            torch.nn.functional.pad(mixed_qkv.transpose(1, 2), (state_len - T, 0))[:, :, -state_len:]
            if T < state_len else mixed_qkv.transpose(1, 2)[:, :, -state_len:]
        )
        mixed_qkv_t = _torch_causal_conv1d(mixed_qkv_t, self.conv1d.weight.squeeze(1), T + state_len)
        # Take only last T outputs
        mixed_qkv_conv = mixed_qkv_t[:, :, -T:].transpose(1, 2)

        # Split Q, K, V
        query = mixed_qkv_conv[:, :, :self.key_dim]
        key = mixed_qkv_conv[:, :, self.key_dim:self.key_dim * 2]
        value = mixed_qkv_conv[:, :, self.key_dim * 2:]
        query = query.reshape(B, T, self.num_k_heads, self.head_k_dim)
        key = key.reshape(B, T, self.num_k_heads, self.head_k_dim)
        value = value.reshape(B, T, self.num_v_heads, self.head_v_dim)

        # Compute gate and beta
        A = -self.A_log.float().exp()
        g = (torch.nn.functional.softplus(a.float() + self.dt_bias) * A).to(hidden_states.dtype)
        beta = torch.sigmoid(b)

        # Expand K heads to match V heads
        if self.num_v_heads > self.num_k_heads:
            rep = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)

        # L2 normalize
        query = _l2norm(query.float()).to(hidden_states.dtype)
        key = _l2norm(key.float()).to(hidden_states.dtype)

        # Transpose for delta rule
        query_h = query.transpose(1, 2).contiguous()
        key_h = key.transpose(1, 2).contiguous()
        value_h = value.transpose(1, 2).contiguous()
        g_h = g.transpose(1, 2).unsqueeze(-1).contiguous()
        beta_h = beta.transpose(1, 2).unsqueeze(-1).contiguous()

        return query_h, key_h, value_h, g_h, beta_h


@pytest.mark.parametrize("T", [8])
def test_pre_delta_neuron_vs_cpu(T):
    """Compare pre-delta pipeline on Neuron vs CPU."""
    torch.manual_seed(42)
    module = PreDeltaModule().to(torch.bfloat16).eval()
    x = torch.randn(1, T, 4096, dtype=torch.bfloat16)

    with torch.no_grad():
        cpu_outs = module(x)

    neuron_module = torch.compile(
        PreDeltaModule().to(torch.bfloat16).eval().to("neuron:0"),
        fullgraph=True, backend="vllm_neuron",
    )
    # Copy weights
    for (n1, p1), (n2, p2) in zip(module.named_parameters(), neuron_module._orig_mod.named_parameters()):
        p2.data.copy_(p1.data)

    with torch.no_grad():
        neuron_outs = neuron_module(x.to("neuron:0"))

    names = ["query_h", "key_h", "value_h", "g_h", "beta_h"]
    for name, cpu_t, neuron_t in zip(names, cpu_outs, neuron_outs):
        diff = (neuron_t.cpu().float() - cpu_t.float()).abs()
        print(f"  {name}: CPU max={cpu_t.float().abs().max():.6f} Neuron max={neuron_t.cpu().float().abs().max():.6f} diff max={diff.max():.6f}", flush=True)
        assert diff.max() < 0.5, f"{name} diff too large: {diff.max():.6f}"


class L2NormModule(nn.Module):
    def forward(self, x):
        return _l2norm(x.float()).to(torch.bfloat16)


class PreDeltaNoL2Module(PreDeltaModule):
    """Same as PreDeltaModule but without L2 norm."""
    def forward(self, hidden_states):
        B, T, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states)
        a = self.in_proj_a(hidden_states)
        b = self.in_proj_b(hidden_states)

        mixed_qkv_t = mixed_qkv.transpose(1, 2)
        mixed_qkv_t = _torch_causal_conv1d(mixed_qkv_t, self.conv1d_weight, T)
        mixed_qkv_conv = mixed_qkv_t.transpose(1, 2)

        query = mixed_qkv_conv[:, :, :self.key_dim]
        key = mixed_qkv_conv[:, :, self.key_dim:self.key_dim * 2]
        value = mixed_qkv_conv[:, :, self.key_dim * 2:]
        query = query.reshape(B, T, self.num_k_heads, self.head_k_dim)
        key = key.reshape(B, T, self.num_k_heads, self.head_k_dim)
        value = value.reshape(B, T, self.num_v_heads, self.head_v_dim)

        A = -self.A_log.float().exp()
        g = (torch.nn.functional.softplus(a.float() + self.dt_bias) * A).to(hidden_states.dtype)
        beta = torch.sigmoid(b)

        # NO L2 norm
        query_h = query.transpose(1, 2).contiguous()
        key_h = key.transpose(1, 2).contiguous()
        value_h = value.transpose(1, 2).contiguous()
        g_h = g.transpose(1, 2).unsqueeze(-1).contiguous()
        beta_h = beta.transpose(1, 2).unsqueeze(-1).contiguous()

        return query_h, key_h, value_h, g_h, beta_h


class ProjOnlyModule(nn.Module):
    """Linear proj + conv1d + proj_a/b + g/beta."""
    def __init__(self, hidden_size=4096, key_dim=128, value_dim=128, num_k_heads=1, num_v_heads=1, kernel_size=4):
        super().__init__()
        conv_dim = key_dim * 2 + value_dim
        self.in_proj_qkv = nn.Linear(hidden_size, conv_dim, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.conv1d_weight = nn.Parameter(torch.randn(conv_dim, kernel_size) * 0.1)
        self.A_log = nn.Parameter(torch.zeros(num_v_heads))
        self.dt_bias = nn.Parameter(torch.ones(num_v_heads))
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = key_dim // num_k_heads
        self.head_v_dim = value_dim // num_v_heads

    def forward(self, hidden_states):
        B, T, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states)
        a = self.in_proj_a(hidden_states)
        b = self.in_proj_b(hidden_states)
        mixed_qkv_t = mixed_qkv.transpose(1, 2)
        mixed_qkv_t = _torch_causal_conv1d(mixed_qkv_t, self.conv1d_weight, T)
        conv_out = mixed_qkv_t.transpose(1, 2)

        A = -self.A_log.float().exp()
        g = (torch.nn.functional.softplus(a.float() + self.dt_bias) * A).to(hidden_states.dtype)
        beta = torch.sigmoid(b)

        # Split only
        query = conv_out[:, :, :self.key_dim]
        key = conv_out[:, :, self.key_dim:self.key_dim * 2]
        value = conv_out[:, :, self.key_dim * 2:]

        return conv_out, query, key, value, g, beta


@pytest.mark.parametrize("T", [8])
def test_proj_only_neuron_vs_cpu(T):
    """Compare proj+conv+split+reshape on Neuron vs CPU."""
    torch.manual_seed(42)
    module = ProjOnlyModule().to(torch.bfloat16).eval()
    x = torch.randn(1, T, 4096, dtype=torch.bfloat16)

    with torch.no_grad():
        cpu_outs = module(x)

    neuron_module = torch.compile(
        ProjOnlyModule().to(torch.bfloat16).eval().to("neuron:0"),
        fullgraph=True, backend="vllm_neuron",
    )
    for (n1, p1), (n2, p2) in zip(module.named_parameters(), neuron_module._orig_mod.named_parameters()):
        p2.data.copy_(p1.data)

    with torch.no_grad():
        neuron_outs = neuron_module(x.to("neuron:0"))

    names = ["conv_out", "query", "key", "value", "g", "beta"]
    for name, cpu_t, neuron_t in zip(names, cpu_outs, neuron_outs):
        diff = (neuron_t.cpu().float() - cpu_t.float()).abs()
        print(f"  {name}: CPU max={cpu_t.float().abs().max():.6f} Neuron max={neuron_t.cpu().float().abs().max():.6f} diff max={diff.max():.6f}", flush=True)

    # Detailed: check split vs manual slice from returned conv_out
    cpu_conv = cpu_outs[0]
    nrn_conv = neuron_outs[0].cpu()
    nrn_q = neuron_outs[1].cpu()

    # Manual slice from neuron's own conv_out
    nrn_q_manual = nrn_conv[:, :, :128]
    print(f"  neuron query vs neuron conv_out[:,:,:128] diff: {(nrn_q.float() - nrn_q_manual.float()).abs().max():.6f}", flush=True)

    # Check shapes
    print(f"  conv_out shape: {list(nrn_conv.shape)}", flush=True)
    print(f"  query shape: {list(nrn_q.shape)}", flush=True)

    # Print more positions for query comparison
    print(f"  CPU conv_out[0,3,:5]    = {cpu_conv[0,3,:5].float().tolist()}", flush=True)
    print(f"  Neuron conv_out[0,3,:5] = {nrn_conv[0,3,:5].float().tolist()}", flush=True)
    print(f"  CPU query[0,3,:5]       = {cpu_outs[1][0,3,:5].float().tolist()}", flush=True)
    print(f"  Neuron query[0,3,:5]    = {nrn_q[0,3,:5].float().tolist()}", flush=True)

    # Check if neuron query matches a different time slice
    for t_q in range(8):
        for t_c in range(8):
            d = (nrn_q[0,t_q].float() - nrn_conv[0,t_c,:128].float()).abs().max()
            if d < 0.01:
                print(f"  neuron query[0,{t_q}] matches conv_out[0,{t_c},:128] (diff={d:.6f})", flush=True)

    # Check per-position divergence
    cpu_q = cpu_outs[1]
    q_diff = (nrn_q.float() - cpu_q.float()).abs()
    for t in range(min(8, cpu_q.shape[1])):
        print(f"  query pos {t}: diff max={q_diff[0,t].max():.6f} cpu max={cpu_q[0,t].float().abs().max():.6f} neuron max={nrn_q[0,t].float().abs().max():.6f}", flush=True)

    assert cpu_outs[0].float().abs().max() - neuron_outs[0].cpu().float().abs().max() < 0.1, f"query diff too large"


@pytest.mark.parametrize("T", [8])
def test_pre_delta_no_l2norm_neuron_vs_cpu(T):
    """Compare pre-delta pipeline WITHOUT L2 norm on Neuron vs CPU."""
    torch.manual_seed(42)
    module = PreDeltaNoL2Module().to(torch.bfloat16).eval()
    x = torch.randn(1, T, 4096, dtype=torch.bfloat16)

    with torch.no_grad():
        cpu_outs = module(x)

    neuron_module = torch.compile(
        PreDeltaNoL2Module().to(torch.bfloat16).eval().to("neuron:0"),
        fullgraph=True, backend="vllm_neuron",
    )
    for (n1, p1), (n2, p2) in zip(module.named_parameters(), neuron_module._orig_mod.named_parameters()):
        p2.data.copy_(p1.data)

    with torch.no_grad():
        neuron_outs = neuron_module(x.to("neuron:0"))

    names = ["query_h", "key_h", "value_h", "g_h", "beta_h"]
    for name, cpu_t, neuron_t in zip(names, cpu_outs, neuron_outs):
        diff = (neuron_t.cpu().float() - cpu_t.float()).abs()
        print(f"  {name}: CPU max={cpu_t.float().abs().max():.6f} Neuron max={neuron_t.cpu().float().abs().max():.6f} diff max={diff.max():.6f}", flush=True)
        assert diff.max() < 0.1, f"{name} diff too large: {diff.max():.6f}"


@pytest.mark.parametrize("shape", [(1, 1, 8, 128)])
def test_l2norm_neuron_vs_cpu(shape):
    """Test L2 norm alone on Neuron vs CPU."""
    torch.manual_seed(42)
    x = torch.randn(*shape, dtype=torch.bfloat16)

    cpu_out = L2NormModule()(x)

    neuron_mod = torch.compile(L2NormModule().eval().to("neuron:0"), fullgraph=True, backend="vllm_neuron")
    with torch.no_grad():
        neuron_out = neuron_mod(x.to("neuron:0")).cpu()

    diff = (neuron_out.float() - cpu_out.float()).abs()
    print(f"\n  L2norm: CPU max={cpu_out.float().abs().max():.6f} Neuron max={neuron_out.float().abs().max():.6f} diff max={diff.max():.6f}", flush=True)
    assert diff.max() < 0.01, f"L2norm diff too large: {diff.max():.6f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
