"""MoE isolation deep-dive.

Feeds GPU's real MoE input (layer{i}_post_attn_norm_input, the PRE-norm MoE input) into the
Neuron MoE (layer.mlp), padded to pad_len (padding rows = ZEROS, masked out via positions->
padding_mask), and compares:
  - moe_output   vs GPU dump layer{i}_moe_output.pt          (full MoE: routed + shared)
  - router logits/affinity/selection vs GPU router dumps      (isolates routing)
All comparisons print rel_max, max_abs_diff, mean, AND the actual Neuron/GPU values at the
max-diff element (per logs/RESULTS_LOG conventions).

NOTE on compilation: the isolated-MoE graph (RMSNorm + EP all_reduce with no preceding graph)
may trip neuronx-cc (_rsqrt LowerToSendRecv). If so, this file is the place to iterate on a
minimal workaround (e.g. a preceding op, or feeding post-norm input and bypassing the internal
RMSNorm) without touching the cluttered test_moe.py.
"""
import pytest
import torch
import torch.nn as nn
import torch.distributed as dist
import sys
import json
import os

sys.path.insert(0, "/home/hnchn/private-vllm-neuron")
sys.path.insert(0, os.path.dirname(__file__))

from transformers import AutoConfig
from vllm_neuron.model.qwen3_5_moe.model_bf16 import Qwen3_5MoeDecoderLayer
from vllm_neuron.model.qwen3_5_moe.config import Qwen3_5MoeConfig
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.utils.executor import MPExecutor
from test_moe import _load_moe_weights, MODEL_PATH

GPU_DUMPS = os.environ.get("GPU_DUMPS")
_CACHE_BASE = os.environ.get("NEURON_LIBTORCH_CACHE_ROOT", "/tmp/neuron_libtorch_test_cache")


def _isolate_compile_cache(variant, extra_env=None):
    """Give each kernel variant its own compile cache. The libtorch-lite cache key does not
    include the NKI kernel code or its constant arguments, so two variants of one graph (for
    example static vs dynamic MoE TKG) would otherwise share one NEFF."""
    tag = "_".join([variant] + [f"{k.rsplit('_', 2)[-2]}{k.rsplit('_', 1)[-1]}{v}" for k, v in sorted((extra_env or {}).items())])
    os.environ["NEURON_LIBTORCH_CACHE_ROOT"] = os.path.join(_CACHE_BASE, tag)


class MoEIsolationWrapper(nn.Module):
    """Runs ONLY layer.mlp on a given pre-norm MoE input, padded to pad_len with zeros.

    Exposes moe_output + router affinities/logits (fp32 debug buffers) for GPU comparison.
    positions = [0,1,...,real_len-1, 0,0,...] so the MoE's padding_mask (argmax(positions))
    excludes the padding rows.
    """
    def __init__(self, layer, real_len, pad_len, num_experts, aff_probe_scale=None, is_decode=False):
        super().__init__()
        self.mlp = layer.mlp
        self.is_decode = is_decode
        # Prefill (moe_cte) path: bypass the MoE's internal RMSNorm (feed the already-normed
        # input, post_attn_norm_output) to dodge the neuronx-cc _rsqrt LowerToSendRecv bug on
        # the isolated-MoE graph. post_attention_layernorm lives on layer.mlp.experts.
        # Decode (moe_block_tkg) path: the RMSNorm is FUSED into the TKG kernel via
        # gamma=(1+post_attention_layernorm.weight), so we must NOT replace it with Identity
        # (forward_decode reads .weight) and we feed the PRE-norm input instead.
        if not is_decode:
            self.mlp.experts.post_attention_layernorm = torch.nn.Identity()
        self.rank = dist.get_rank()
        self.real_len = real_len
        self.pad_len = pad_len
        self.mlp.experts.register_buffer(
            "_router_debug", torch.zeros(pad_len, num_experts, dtype=torch.float32), persistent=False
        )
        self.mlp.experts.register_buffer(
            "_router_logits_debug", torch.zeros(pad_len, num_experts, dtype=torch.float32), persistent=False
        )
        H = self.mlp.experts.hidden_size
        self.mlp.experts.register_buffer(
            "_shared_output_debug", torch.zeros(pad_len, H, dtype=torch.float32), persistent=False
        )
        self.mlp.experts.register_buffer(
            "_routed_output_debug", torch.zeros(pad_len, H, dtype=torch.float32), persistent=False
        )
        self.mlp.experts.register_buffer(
            "_aff_sum_debug", torch.zeros(pad_len, dtype=torch.float32), persistent=False
        )
        if aff_probe_scale is not None:
            self.mlp.experts.register_buffer(
                "_aff_probe_scale", torch.tensor(float(aff_probe_scale), dtype=torch.float32), persistent=False
            )
        nle = self.mlp.experts.num_local_experts
        self._nle = nle
        self.mlp.experts.register_buffer(
            "_eam_debug", torch.zeros(pad_len * nle, dtype=torch.float32), persistent=False
        )
        self.mlp.experts.register_buffer(
            "_eam_shape_debug", torch.zeros(2, dtype=torch.int32), persistent=False
        )
        self.mlp.experts.register_buffer(
            "_local_expert_indices_debug", torch.zeros(nle, dtype=torch.int32), persistent=False
        )
        _max_blocks = 512
        self.mlp.experts.register_buffer("_bbm_shapes_debug", torch.zeros(3, dtype=torch.int32), persistent=False)
        self.mlp.experts.register_buffer("_block_to_expert_debug", torch.zeros(_max_blocks, dtype=torch.int32), persistent=False)
        self.mlp.experts.register_buffer("_conditions_debug", torch.zeros(_max_blocks, dtype=torch.int32), persistent=False)
        self.mlp.experts.register_buffer("_token_position_sample_debug", torch.zeros(4096, dtype=torch.int32), persistent=False)

    def forward(self, moe_input):
        # moe_input: [real_len, H] — GPU MoE input.
        H = moe_input.shape[1]
        rank = torch.tensor(self.rank, device=moe_input.device, dtype=torch.int32)  # model rank tensors are int32
        if self.is_decode:
            # Decode: run the real decode tokens directly (no padding). forward_decode
            # ignores `positions` and applies the RMSNorm inside the TKG kernel via gamma,
            # so moe_input must be the PRE-norm input (post_attn_norm_input).
            positions = torch.arange(self.real_len, device=moe_input.device, dtype=torch.int32)
            moe_out = self.mlp(moe_input, positions=positions, is_decode=True, rank=rank)
        else:
            pad = torch.zeros(self.pad_len - self.real_len, H, dtype=moe_input.dtype, device=moe_input.device)
            hidden = torch.cat([moe_input, pad], dim=0)  # [pad_len, H], padding rows = 0 (masked)
            positions = torch.nn.functional.pad(
                torch.arange(self.real_len, device=moe_input.device, dtype=torch.int32),
                (0, self.pad_len - self.real_len),
            )  # -> argmax(positions) = real_len-1 -> padding_mask excludes rows >= real_len
            moe_out = self.mlp(hidden, positions=positions, is_decode=False, rank=rank)
        return (moe_out, self.mlp.experts._router_debug, self.mlp.experts._router_logits_debug,
                self.mlp.experts._shared_output_debug, self.mlp.experts._routed_output_debug,
                self.mlp.experts._aff_sum_debug,
                self.mlp.experts._eam_debug, self.mlp.experts._eam_shape_debug,
                self.mlp.experts._local_expert_indices_debug,
                self.mlp.experts._bbm_shapes_debug, self.mlp.experts._block_to_expert_debug,
                self.mlp.experts._conditions_debug, self.mlp.experts._token_position_sample_debug)


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("pad_len", [256])
@pytest.mark.parametrize("layer_idx", [0])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_isolation(world_size, layer_idx, pad_len):
    dt = torch.bfloat16

    def _load(name):
        p = os.path.join(GPU_DUMPS, f"layer{layer_idx}_{name}.pt")
        if not os.path.exists(p):
            pytest.skip(f"Missing GPU dump: {p}")
        return torch.load(p)

    x = _load("post_attn_norm_output")
    x = (x[0] if x.dim() == 3 else x).to(dt)          # [real_len, H] — ALREADY normed (norm bypassed)
    real_len = x.shape[0]
    gpu_moe = _load("moe_output")
    gpu_moe = (gpu_moe[0] if gpu_moe.dim() == 3 else gpu_moe).float()   # [real_len, H]
    gpu_routed = _load("routed_experts_output")
    gpu_routed = (gpu_routed[0] if gpu_routed.dim() == 3 else gpu_routed).float()  # [real_len, H] affinity-weighted
    gpu_shared = gpu_moe - gpu_routed   # post-gate shared (moe = routed + sigmoid(gate)*shared_mlp)
    gpu_scores = _load("router_scores").float()
    gpu_indices = _load("router_indices").long()
    if gpu_scores.dim() == 3:
        gpu_scores, gpu_indices = gpu_scores[0], gpu_indices[0]

    print(f"\n  === MoE isolation: layer{layer_idx} pad_len={pad_len} real_len={real_len} ===", flush=True)
    print(f"  input max={x.float().abs().max():.6f}  GPU moe_output max={gpu_moe.abs().max():.6f}", flush=True)

    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vllm_config = get_current_vllm_config()
        vllm_config.parallel_config.enable_expert_parallel = True
        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = layer_idx + 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layer = Qwen3_5MoeDecoderLayer(config, layer_idx=layer_idx).to(dt).eval()
        _load_moe_weights(layer, rank=rank, layer_idx=layer_idx)
        ne = layer.mlp.experts.total_num_experts
        # AFFINITY-SCALE PROBE: set to 0.5 to test if moe_cte applies POST_SCALE (routed should
        # halve vs the scale=1.0 baseline: tok0 routed|max| 0.03101). Set None to disable.
        aff_probe_scale = None
        wrapped = MoEIsolationWrapper(layer, real_len=real_len, pad_len=pad_len, num_experts=ne,
                                      aff_probe_scale=aff_probe_scale)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(x)
        res_all = executor.collect(timeout=1200)
        res = res_all[0]
        moe_out = res[0][:real_len].float()          # [real_len, H]
        router_aff = res[1][:real_len].float()       # [real_len, E]
        router_logits = res[2][:real_len].float()    # [real_len, E]
        shared_out = res[3][:real_len].float()       # [real_len, H]
        routed_out = res[4][:real_len].float()       # [real_len, H]
        aff_sum = res[5][:real_len].float()          # [real_len] total affinity per token (expect 1.0)
        print(f"\n  per-token TOTAL affinity into moe_cte (expect 1.0 if POST_SCALE input correct):", flush=True)
        print(f"    aff_sum: min={aff_sum.min().item():.5f} max={aff_sum.max().item():.5f} mean={aff_sum.mean().item():.5f} "
              f"| per-tok[:6]={[round(v,4) for v in aff_sum[:6].tolist()]}", flush=True)

        # ---- build_blockwise_mapping outputs (rank 0) ----
        bbm_shapes = [int(x) for x in res[9].tolist()]   # [block_to_expert.numel, conditions.numel, token_position_to_id.numel]
        num_blocks = bbm_shapes[0]
        bte = res[10]; cond = res[11]; tpti = res[12]
        bs = bbm_shapes[2] // max(num_blocks, 1)
        print(f"\n  === build_blockwise_mapping outputs (rank 0) ===", flush=True)
        print(f"    shapes: block_to_expert=[{bbm_shapes[0]}] conditions=[{bbm_shapes[1]}] token_position_to_id=[{bbm_shapes[2]}] => num_blocks={num_blocks}, block_size={bs}", flush=True)
        n_show = min(num_blocks, 512)
        valid = int((cond[:n_show] == 1).sum())
        print(f"    conditions: valid(=1) blocks = {valid}/{num_blocks} | conditions[:min(num_blocks,32)]={cond[:min(num_blocks,32)].tolist()}", flush=True)
        print(f"    block_to_expert[:min(num_blocks,32)]={bte[:min(num_blocks,32)].tolist()}", flush=True)
        # token_position_to_id: how many non -1 slots (real token assignments), and first block's contents
        tpti_valid = int((tpti[:min(bbm_shapes[2],512)] != -1).sum())
        print(f"    token_position_to_id: non(-1) slots in first {min(bbm_shapes[2],512)} = {tpti_valid} | first block[:min(bs,32)]={tpti[:min(bs,32)].tolist()}", flush=True)

        # ---- scan ALL ranks for real-token (id<real_len) block assignments ----
        print(f"\n  === scan all ranks for REAL tokens (id<{real_len}) in block mapping ===", flush=True)
        real_rank = None
        for r in range(len(res_all)):
            tpti_r = res_all[r][12]
            if bool((((tpti_r >= 0) & (tpti_r < real_len)).any()).item()):
                real_rank = r
                break
        if real_rank is None:
            print(f"    NO rank has real tokens in its blocks (!!) — real tokens dropped from all block mappings", flush=True)
        else:
            rr = res_all[real_rank]
            sh = [int(x) for x in rr[9].tolist()]; nb = sh[0]; bsz = sh[2]//max(nb,1)
            bte_r = rr[10]; cond_r = rr[11]; tp_r = rr[12]
            lei_r = rr[8].tolist()
            print(f"    first real-token rank = {real_rank} (local experts {lei_r})", flush=True)
            print(f"    num_blocks={nb} block_size={bsz} valid(cond=1)={int((cond_r[:nb]==1).sum())} | conditions[:min(nb,32)]={cond_r[:min(nb,32)].tolist()}", flush=True)
            print(f"    block_to_expert[:min(nb,32)]={bte_r[:min(nb,32)].tolist()}", flush=True)
            # per block: how many real vs padding tokens
            for b in range(min(nb, 12)):
                blk = tp_r[b*bsz:(b+1)*bsz]
                real_ids = blk[(blk >= 0) & (blk < real_len)].tolist()
                pad_ct = int(((blk >= real_len)).sum())
                print(f"    block {b} (expert local {int(bte_r[b].item())}): real_tokens={real_ids} pad_count={pad_ct}", flush=True)

        # ---- expert_affinities_masked fed to moe_cte: shape + values vs GPU ----
        eam_flat = res[6].float()
        eam_shape = [int(x) for x in res[7].tolist()]
        print(f"\n  === expert_affinities_masked (the tensor moe_cte consumes) ===", flush=True)
        print(f"    shape=[{eam_shape[0]}, {eam_shape[1]}]  | T*E_local would be {pad_len}*E_local ; (T+1)*E_local would be {pad_len+1}*E_local", flush=True)
        nle = eam_shape[0] // pad_len if pad_len > 0 else 0
        print(f"    shape[0]/pad_len({pad_len}) = {eam_shape[0]/pad_len:.4f}  => inferred E_local={nle} "
              f"({'clean [T*E_local]' if eam_shape[0] == pad_len*nle else 'NOT T*E_local — has extra rows'})", flush=True)
        if nle > 0:
            eam = eam_flat[:pad_len * nle].reshape(pad_len, nle)[:real_len]  # [real_len, nle] rank0 local experts 0..nle-1
            nz = (eam != 0)
            print(f"    nonzero entries (first {real_len} tokens): {int(nz.sum())} | per-token nz count[:8]={nz.sum(1)[:8].tolist()}", flush=True)
            for t in range(min(4, real_len)):
                idxs = nz[t].nonzero().flatten().tolist()
                pairs = [(e, round(eam[t, e].item(), 5)) for e in idxs]
                gi = gpu_indices[t].tolist(); gs = gpu_scores[t].tolist()
                gpu_local = [(e, round(gs[gi.index(e)], 5)) for e in gi if 0 <= e < nle]
                print(f"    tok{t}: eam(local_e,val)={pairs}  | GPU experts<{nle}=(e,score)={gpu_local}", flush=True)

        # ---- GLOBAL mask reconstruction across ALL ranks (the careful check) ----
        # Each rank r contributes eam[t, e] at global expert local_expert_indices_r[e].
        n_ranks = len(res_all)
        E_total = res_all[0][1].shape[-1]
        nle_local = res_all[0][8].shape[0]
        global_aff = torch.zeros(real_len, E_total)
        for r in range(n_ranks):
            eam_r = res_all[r][6][:pad_len * nle_local].reshape(pad_len, nle_local)[:real_len].float()
            lei_r = res_all[r][8].long()
            for e in range(nle_local):
                global_aff[:, int(lei_r[e].item())] = eam_r[:, e]
        g_aff = torch.zeros(real_len, E_total)
        g_aff.scatter_(1, gpu_indices, gpu_scores.float())
        nsel = (global_aff > 0); gsel = (g_aff > 0)
        sel_match = (nsel == gsel).all(dim=1)
        d = (global_aff - g_aff).abs()
        dfi = d.flatten().argmax()
        print(f"\n  === GLOBAL expert_affinities_masked reconstruction (all {n_ranks} ranks) vs GPU ===", flush=True)
        print(f"    per-token nonzero count: mask mean={nsel.sum(1).float().mean():.2f} (expect {gpu_indices.shape[1]}) | GPU mean={gsel.sum(1).float().mean():.2f}", flush=True)
        print(f"    selection(position) match: {sel_match.float().mean()*100:.1f}% ({int(sel_match.sum())}/{real_len})", flush=True)
        print(f"    value diff vs GPU: max={d.max():.6f} mean={d.mean():.8f} | mask={global_aff.flatten()[dfi]:.6f} GPU={g_aff.flatten()[dfi]:.6f} @(tok={(dfi//E_total).item()},e={(dfi%E_total).item()})", flush=True)
        print(f"    per-token mask sum[:6]={[round(v,4) for v in global_aff.sum(1)[:6].tolist()]} (expect ~1.0)", flush=True)
        for t in range(min(3, real_len)):
            m = sorted(global_aff[t].nonzero().flatten().tolist())
            gi_list = gpu_indices[t].tolist()
            g = sorted(gi_list)
            print(f"    tok{t}: mask experts={m}", flush=True)
            print(f"    tok{t}: GPU  experts={g}", flush=True)
            print(f"    tok{t}: mask vals={[round(global_aff[t, e].item(),5) for e in m]}", flush=True)
            # index gpu_scores by the expert's ORIGINAL position in gpu_indices[t] (not the sorted position)
            print(f"    tok{t}: GPU  vals={[round(gpu_scores[t][gi_list.index(e)].item(),5) for e in g]}", flush=True)

        # ---- moe_output vs GPU ----
        diff = (moe_out - gpu_moe).abs()
        fi = diff.flatten().argmax()
        gmax = gpu_moe.abs().max()
        rel = (diff.max() / gmax).item() if gmax > 0 else float("inf")
        print(f"\n  moe_output: rel_max={rel:.4f} diff_max={diff.max():.6f} mean={diff.mean():.6f} "
              f"median={diff.flatten().median():.6f} | Neuron={moe_out.flatten()[fi].item():.6f} "
              f"GPU={gpu_moe.flatten()[fi].item():.6f} @flat_idx={fi.item()}/{moe_out.numel()}", flush=True)

        # ---- shared vs routed breakdown at the max-diff element ----
        H = moe_out.shape[1]
        tok, ch = (fi // H).item(), (fi % H).item()
        print(f"\n  === breakdown @ max-diff element (token={tok}, ch={ch}) ===", flush=True)
        print(f"    Neuron shared={shared_out[tok, ch].item():.6f}  routed={routed_out[tok, ch].item():.6f}  "
              f"sum={shared_out[tok, ch].item()+routed_out[tok, ch].item():.6f}  moe_out={moe_out[tok, ch].item():.6f}", flush=True)
        print(f"    GPU    shared={gpu_shared[tok, ch].item():.6f}  routed={gpu_routed[tok, ch].item():.6f}  "
              f"moe_out={gpu_moe[tok, ch].item():.6f}", flush=True)

        # ---- ROUTED: Neuron vs GPU (element-wise) ----
        rdiff = (routed_out - gpu_routed).abs()
        rfi = rdiff.flatten().argmax()
        print(f"\n  routed  vs GPU: rel_max={(rdiff.max()/gpu_routed.abs().max()).item():.4f} diff_max={rdiff.max():.6f} "
              f"mean={rdiff.mean():.6f} | Neuron={routed_out.flatten()[rfi].item():.6f} GPU={gpu_routed.flatten()[rfi].item():.6f} "
              f"@(tok={(rfi//H).item()},ch={(rfi%H).item()})", flush=True)
        print(f"    @max-moe elem (tok={tok},ch={ch}): Neuron routed={routed_out[tok,ch].item():.6f} GPU routed={gpu_routed[tok,ch].item():.6f} "
              f"diff={abs(routed_out[tok,ch].item()-gpu_routed[tok,ch].item()):.6f}", flush=True)

        # ---- SHARED: Neuron vs GPU (post-gate) ----
        sdiff = (shared_out - gpu_shared).abs()
        sfi = sdiff.flatten().argmax()
        print(f"  shared  vs GPU: rel_max={(sdiff.max()/gpu_shared.abs().max()).item():.4f} diff_max={sdiff.max():.6f} "
              f"mean={sdiff.mean():.6f} | Neuron={shared_out.flatten()[sfi].item():.6f} GPU={gpu_shared.flatten()[sfi].item():.6f} "
              f"@(tok={(sfi//H).item()},ch={(sfi%H).item()})", flush=True)
        print(f"    reconstruction |shared+routed - moe_out|={abs(shared_out[tok,ch].item()+routed_out[tok,ch].item()-moe_out[tok,ch].item()):.2e}", flush=True)
        print(f"    magnitudes: Neuron routed|max|={routed_out.abs().max().item():.4f} GPU routed|max|={gpu_routed.abs().max().item():.4f} | "
              f"Neuron shared|max|={shared_out.abs().max().item():.4f} GPU shared|max|={gpu_shared.abs().max().item():.4f}", flush=True)

        # ---- per-token routed magnitude ratio (is the ~5x systematic or token0-only?) ----
        print(f"\n  per-token routed |max| ratio (Neuron/GPU):", flush=True)
        for t in range(real_len):
            nr, gr = routed_out[t], gpu_routed[t]
            d = (nr - gr).abs()
            ci = d.argmax().item()
            gmx = gr.abs().max().item()
            ratio = (nr.abs().max().item() / gmx) if gmx > 0 else float("inf")
            print(f"    tok{t:2d}: |max| N={nr.abs().max().item():.5f} G={gmx:.5f} ratio={ratio:.2f} | "
                  f"max_diff={d.max().item():.6f}@ch{ci} N={nr[ci].item():.6f} G={gr[ci].item():.6f}", flush=True)

        # ---- router selection + logits + affinity vs GPU ----
        E = router_aff.shape[-1]
        g_aff = torch.zeros(real_len, E)
        g_aff.scatter_(1, gpu_indices, gpu_scores)
        n_sel = (router_aff > 0)
        g_sel = (g_aff > 0)
        match = (n_sel == g_sel).all(dim=1)
        adiff = (router_aff - g_aff).abs()
        print(f"  expert-selection match: {match.float().mean()*100:.1f}% ({int(match.sum())}/{real_len})", flush=True)
        afi = adiff.flatten().argmax()
        print(f"  affinity: rel_max={(adiff.max()/g_aff.abs().max()).item():.4f} diff_max={adiff.max():.6f} "
              f"mean={adiff.mean():.6f} | Neuron={router_aff.flatten()[afi].item():.6f} "
              f"GPU={g_aff.flatten()[afi].item():.6f}", flush=True)
        # per-mismatched-token per-expert logits (union of Neuron/GPU top-k)
        for t in (~match).nonzero().flatten().tolist():
            n_e = sorted(router_aff[t].nonzero().flatten().tolist())
            g_e = sorted(gpu_indices[t].tolist())
            union = sorted(set(n_e) | set(g_e))
            print(f"    token {t}: Neuron sel={n_e}", flush=True)
            print(f"    token {t}: GPU    sel={g_e}", flush=True)
            for e in union:
                print(f"      token {t} expert {e}: logit Neuron={router_logits[t][e].item():.5f} "
                      f"GPU=(n/a: dump has no full logits)", flush=True)
        assert diff.max() < 1.0, f"MoE isolation diff too large: {diff.max():.6f}"
    finally:
        executor.shutdown()


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("layer_idx", [0])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_isolation_decode(world_size, layer_idx):
    """Decode-stage MoE isolation: feed the GPU decode MoE input into layer.mlp with
    is_decode=True and compare moe_output vs the GPU dump.

    This exercises forward_decode -> NF.moe_block_tkg (the TKG kernel), NOT moe_cte. When the
    dynamic wiring in model_bf16.forward_decode is re-enabled (is_all_expert_dynamic), this test
    covers that path — use it to check dynamic-vs-static accuracy regression by running it once
    with the dynamic wiring commented (static all-expert = golden) and once uncommented.

    Input is the PRE-norm MoE input (post_attn_norm_input): forward_decode fuses the RMSNorm
    into the kernel via gamma, so we must feed pre-norm and must NOT bypass the norm module.
    Set GPU_DUMPS to the directory holding the decode dumps (layer{idx}_post_attn_norm_input.pt,
    layer{idx}_moe_output.pt).
    """
    dt = torch.bfloat16

    def _load(name):
        p = os.path.join(GPU_DUMPS, f"layer{layer_idx}_{name}.pt")
        if not os.path.exists(p):
            pytest.skip(f"Missing GPU decode dump: {p}")
        return torch.load(p)

    x = _load("post_attn_norm_input")                 # PRE-norm MoE input (kernel norms internally)
    x = (x[0] if x.dim() == 3 else x).to(dt)          # [real_len, H]
    real_len = x.shape[0]
    gpu_moe = _load("moe_output")
    gpu_moe = (gpu_moe[0] if gpu_moe.dim() == 3 else gpu_moe).float()   # [real_len, H]

    print(f"\n  === MoE DECODE isolation: layer{layer_idx} real_len={real_len} ===", flush=True)
    print(f"  input max={x.float().abs().max():.6f}  GPU moe_output max={gpu_moe.abs().max():.6f}", flush=True)

    def model_load():
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        vllm_config = get_current_vllm_config()
        vllm_config.parallel_config.enable_expert_parallel = True
        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = layer_idx + 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": 64})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layer = Qwen3_5MoeDecoderLayer(config, layer_idx=layer_idx).to(dt).eval()
        _load_moe_weights(layer, rank=rank, layer_idx=layer_idx)
        ne = layer.mlp.experts.total_num_experts
        wrapped = MoEIsolationWrapper(layer, real_len=real_len, pad_len=real_len,
                                      num_experts=ne, is_decode=True)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=64)
    try:
        executor.dispatch(x)
        res_all = executor.collect(timeout=1200)
        res = res_all[0]
        moe_out = res[0][:real_len].float()          # [real_len, H]

        # ---- moe_output vs GPU ----
        diff = (moe_out - gpu_moe).abs()
        fi = diff.flatten().argmax()
        gmax = gpu_moe.abs().max()
        rel = (diff.max() / gmax).item() if gmax > 0 else float("inf")
        H = moe_out.shape[1]
        print(f"\n  moe_output(decode): rel_max={rel:.4f} diff_max={diff.max():.6f} mean={diff.mean():.6f} "
              f"median={diff.flatten().median():.6f} | Neuron={moe_out.flatten()[fi].item():.6f} "
              f"GPU={gpu_moe.flatten()[fi].item():.6f} @(tok={(fi//H).item()},ch={(fi%H).item()})", flush=True)

        # ---- per-token magnitude ratio (localizes any token/expert-specific regression) ----
        print(f"\n  per-token moe_output |max| ratio (Neuron/GPU):", flush=True)
        for t in range(real_len):
            nr, gr = moe_out[t], gpu_moe[t]
            d = (nr - gr).abs()
            ci = d.argmax().item()
            gmx = gr.abs().max().item()
            ratio = (nr.abs().max().item() / gmx) if gmx > 0 else float("inf")
            print(f"    tok{t:2d}: |max| N={nr.abs().max().item():.5f} G={gmx:.5f} ratio={ratio:.2f} | "
                  f"max_diff={d.max().item():.6f}@ch{ci} N={nr[ci].item():.6f} G={gr[ci].item():.6f}", flush=True)

        assert diff.max() < 1.0, f"MoE decode isolation diff too large: {diff.max():.6f}"
    finally:
        executor.shutdown()


def _decode_moe_outputs(inputs, layer_idx, world_size, dynamic, extra_env=None):
    """Run layer.mlp.forward_decode (NF.moe_block_tkg) on each [T, H] input with the dynamic
    all-expert path forced on (dynamic=True) or off (static all-expert). extra_env sets more
    model switches (envs.py names). Returns rank-0 outputs."""
    dt = torch.bfloat16

    def model_load():
        from vllm_neuron import envs
        # Fail when the checkout has no switch. Otherwise both runs use the same kernel.
        assert "VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC" in envs.environment_variables, envs.__file__
        os.environ["VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC"] = "1" if dynamic else "0"
        for k, v in (extra_env or {}).items():
            assert k in envs.environment_variables, k
            os.environ[k] = v
        _isolate_compile_cache(f"moe_decode_dynamic{int(dynamic)}", extra_env)
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        get_current_vllm_config().parallel_config.enable_expert_parallel = True
        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = layer_idx + 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": world_size})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layer = Qwen3_5MoeDecoderLayer(config, layer_idx=layer_idx).to(dt).eval()
        _load_moe_weights(layer, rank=rank, layer_idx=layer_idx)
        ne = layer.mlp.experts.total_num_experts
        max_len = max(x.shape[0] for x in inputs)
        wrapped = MoEIsolationWrapper(layer, real_len=max_len, pad_len=max_len,
                                      num_experts=ne, is_decode=True)
        return torch.compile(wrapped.to("neuron:0"), fullgraph=True, backend="neuron_libtorch")

    outs = []
    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=world_size)
    try:
        for x in inputs:
            executor.dispatch(x)
            outs.append(executor.collect(timeout=1200)[0][0][: x.shape[0]].float())
    finally:
        executor.shutdown()
    return outs


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("layer_idx", [0])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_decode_dynamic_matches_static(world_size, layer_idx):
    """Parity: the dynamic all-expert MoE TKG (selected for sparse routing, T*top_k <= E_total)
    must match the static all-expert kernel it replaces, on the real layer weights.

    Edge cases: T=1 from the GPU decode dump (also checked vs GPU), random T=4, and random
    T=32 (routing density 0.625, still sparse, many local experts hit at once). Each mode gets
    its own executor so each compiles exactly one kernel path.
    """
    dt = torch.bfloat16
    H = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    H = (H.text_config if hasattr(H, "text_config") else H).hidden_size
    gen = torch.Generator().manual_seed(1234)
    cases, gpu_ref = [], None
    if GPU_DUMPS and os.path.exists(os.path.join(GPU_DUMPS, f"layer{layer_idx}_post_attn_norm_input.pt")):
        x = torch.load(os.path.join(GPU_DUMPS, f"layer{layer_idx}_post_attn_norm_input.pt"))
        cases.append(("gpu_T1", (x[0] if x.dim() == 3 else x).to(dt)))
        g = torch.load(os.path.join(GPU_DUMPS, f"layer{layer_idx}_moe_output.pt"))
        gpu_ref = (g[0] if g.dim() == 3 else g).float()
    for T in (4, 32):
        cases.append((f"rand_T{T}", (torch.randn(T, H, generator=gen) * 0.5).to(dt)))

    inputs = [x for _, x in cases]
    static = _decode_moe_outputs(inputs, layer_idx, world_size, dynamic=False)
    dynamic = _decode_moe_outputs(inputs, layer_idx, world_size, dynamic=True)

    for (name, _), s, d in zip(cases, static, dynamic):
        diff = (d - s).abs()
        rel = (diff.max() / s.abs().max()).item()
        print(f"\n  [{name}] dynamic vs static: rel_max={rel:.6f} diff_max={diff.max():.6f} "
              f"mean={diff.mean():.7f} identical={bool(torch.equal(d, s))}", flush=True)
        if name == "gpu_T1" and gpu_ref is not None:
            for tag, o in (("static", s), ("dynamic", d)):
                gd = (o - gpu_ref).abs()
                print(f"  [{name}] {tag:7s} vs GPU: rel_max={(gd.max() / gpu_ref.abs().max()).item():.4f} "
                      f"diff_max={gd.max():.6f}", flush=True)
        assert rel < 2e-2, f"[{name}] dynamic vs static rel_max {rel:.4f} exceeds 2e-2"


class MoEPrefillWrapper(nn.Module):
    """Runs layer.mlp.forward_prefill (NF.moe_cte) on a flat [B*T_pad, H] post-norm input with
    per-row positions [B, T_pad] (padding = position 0 after the last real token, as the runner
    builds them). B = positions.shape[0] is the batched-prefill row count (num_prefill_seqs)."""

    def __init__(self, layer):
        super().__init__()
        self.mlp = layer.mlp
        # Feed the post-norm input and bypass the MoE RMSNorm (see MoEIsolationWrapper).
        self.mlp.experts.post_attention_layernorm = torch.nn.Identity()
        self.rank = dist.get_rank()

    def forward(self, hidden, positions):
        rank = torch.tensor(self.rank, device=hidden.device, dtype=torch.int32)
        return self.mlp(hidden, positions=positions.reshape(-1), is_decode=False, rank=rank,
                        num_prefill_seqs=positions.shape[0])


def _prefill_moe_outputs(cases, layer_idx, world_size, hybrid, extra_env=None):
    """Run the prefill MoE on each (hidden [B*T_pad, H], positions [B, T_pad]) case with moe_cte
    forced to shard_on_i_hybrid (hybrid=True) or shard_on_block. extra_env sets more model
    switches (envs.py names). Returns rank-0 outputs."""
    dt = torch.bfloat16

    def model_load():
        from vllm_neuron import envs
        # Fail when the checkout has no switch. Otherwise both runs use the same kernel.
        assert "VLLM_NEURON_BACKEND_QWEN35_MOE_CTE_HYBRID" in envs.environment_variables, envs.__file__
        os.environ["VLLM_NEURON_BACKEND_QWEN35_MOE_CTE_HYBRID"] = "1" if hybrid else "0"
        for k, v in (extra_env or {}).items():
            assert k in envs.environment_variables, k
            os.environ[k] = v
        _isolate_compile_cache(f"moe_prefill_hybrid{int(hybrid)}", extra_env)
        rank = dist.get_rank()
        from vllm.config import get_current_vllm_config
        get_current_vllm_config().parallel_config.enable_expert_parallel = True
        hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if hasattr(hf_config, "text_config"):
            hf_config.text_config.num_hidden_layers = layer_idx + 1
        neuron_config = NeuronConfig.from_dict({"quantization": "bf16", "ep_degree": world_size})
        config = Qwen3_5MoeConfig.from_configs(hf_config, neuron_config)
        layer = Qwen3_5MoeDecoderLayer(config, layer_idx=layer_idx).to(dt).eval()
        _load_moe_weights(layer, rank=rank, layer_idx=layer_idx)
        return torch.compile(MoEPrefillWrapper(layer).to("neuron:0"), fullgraph=True,
                             backend="neuron_libtorch")

    outs = []
    executor = MPExecutor(world_size=world_size, model_load=model_load, ep_degree=world_size)
    try:
        for hidden, positions in cases:
            executor.dispatch(hidden, positions)
            outs.append(executor.collect(timeout=1800)[0].float())
    finally:
        executor.shutdown()
    return outs


def _prefill_case(real_lens, t_pad, H, gen, gpu_x=None):
    """Batched-prefill input: row b holds real_lens[b] tokens then zero padding."""
    dt = torch.bfloat16
    B = len(real_lens)
    hidden = torch.zeros(B, t_pad, H, dtype=dt)
    positions = torch.zeros(B, t_pad, dtype=torch.int32)
    for b, n in enumerate(real_lens):
        hidden[b, :n] = gpu_x[:n] if gpu_x is not None else (torch.randn(n, H, generator=gen) * 0.5).to(dt)
        positions[b, :n] = torch.arange(n, dtype=torch.int32)
    return hidden.reshape(B * t_pad, H), positions


@pytest.mark.parametrize("world_size", [int(os.environ.get("MOE_AB_WORLD_SIZE", "64"))])
@pytest.mark.parametrize("layer_idx", [0])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_prefill_hybrid_matches_shard_on_block(world_size, layer_idx):
    """Parity: prefill moe_cte as shard_on_i_hybrid (computes only routed blocks) must match the
    shard_on_block kernel it replaces (computes all worst-case blocks), on the real layer weights.

    Edge cases (real tokens only are compared):
      - gpu_1x256: the GPU prefill input, one row padded to 256 (also checked vs GPU).
      - sparse_1x256: 3 real tokens in 256 -> most ranks have 0 routed blocks < num_static_block.
      - short_128x64: 128 rows x T_pad 64 with 10-30 real tokens (the b128 benchmark shape).
      - dense_32x256: 32 full rows -> every rank has more routed blocks than num_static_block,
        so the dynamic loop runs.
    MOE_AB_WORLD_SIZE (default 64) sets the TP/EP degree. Use 128 for LNC-1 (1 shard per program).
    """
    H = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    H = (H.text_config if hasattr(H, "text_config") else H).hidden_size
    gen = torch.Generator().manual_seed(1234)
    specs, gpu_ref = [], None
    if GPU_DUMPS and os.path.exists(os.path.join(GPU_DUMPS, f"layer{layer_idx}_post_attn_norm_output.pt")):
        x = torch.load(os.path.join(GPU_DUMPS, f"layer{layer_idx}_post_attn_norm_output.pt"))
        x = (x[0] if x.dim() == 3 else x).to(torch.bfloat16)
        specs.append(("gpu_1x256", [x.shape[0]], 256, x))
        g = torch.load(os.path.join(GPU_DUMPS, f"layer{layer_idx}_moe_output.pt"))
        gpu_ref = (g[0] if g.dim() == 3 else g).float()
    specs.append(("sparse_1x256", [3], 256, None))
    specs.append(("short_128x64", torch.randint(10, 31, (128,), generator=gen).tolist(), 64, None))
    specs.append(("dense_32x256", [256] * 32, 256, None))
    cases = [_prefill_case(lens, t_pad, H, gen, gx) for _, lens, t_pad, gx in specs]

    ref = _prefill_moe_outputs(cases, layer_idx, world_size, hybrid=False)
    new = _prefill_moe_outputs(cases, layer_idx, world_size, hybrid=True)

    for (name, lens, t_pad, _), (_, positions), r, n in zip(specs, cases, ref, new):
        real = torch.zeros(len(lens), t_pad, dtype=torch.bool)
        for b, k in enumerate(lens):
            real[b, :k] = True
        real = real.reshape(-1)
        r, n = r[real], n[real]
        diff = (n - r).abs()
        rel = (diff.max() / r.abs().max()).item()
        print(f"\n  [{name}] hybrid vs shard_on_block: tokens={int(real.sum())} rel_max={rel:.6f} "
              f"diff_max={diff.max():.6f} mean={diff.mean():.7f} identical={bool(torch.equal(n, r))}",
              flush=True)
        if name == "gpu_1x256" and gpu_ref is not None:
            for tag, o in (("block", r), ("hybrid", n)):
                gd = (o - gpu_ref).abs()
                print(f"  [{name}] {tag:6s} vs GPU: rel_max={(gd.max() / gpu_ref.abs().max()).item():.4f} "
                      f"diff_max={gd.max():.6f}", flush=True)
        assert rel < 2e-2, f"[{name}] hybrid vs shard_on_block rel_max {rel:.4f} exceeds 2e-2"


@pytest.mark.parametrize("world_size", [int(os.environ.get("MOE_AB_WORLD_SIZE", "64"))])
@pytest.mark.parametrize("layer_idx", [0])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_decode_static_ab(world_size, layer_idx):
    """A/B parity for a change inside the static all-expert MoE TKG kernel (nki_library swap).

    Runs layer.mlp.forward_decode on the real layer weights for T=128 (GPU b128 decode input,
    also checked vs GPU) and random T=64 and T=32, the token counts where the kernel picks a
    T-dependent PE tiling. Set MOE_DECODE_AB_REF to a .pt path: the first run (reference
    kernel) saves its outputs there; a later run (new kernel) loads and compares them.
    MOE_AB_WORLD_SIZE (default 64) sets the TP/EP degree, so an LNC-1 run (128 ranks,
    NEURON_LOGICAL_NC_CONFIG=1) can compare against an LNC-2 reference (64 ranks).
    """
    dt = torch.bfloat16
    ref_path = os.environ.get("MOE_DECODE_AB_REF")
    if not ref_path:
        pytest.skip("MOE_DECODE_AB_REF not set")
    H = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    H = (H.text_config if hasattr(H, "text_config") else H).hidden_size
    gen = torch.Generator().manual_seed(1234)
    cases, gpu_ref = [], None
    if GPU_DUMPS and os.path.exists(os.path.join(GPU_DUMPS, f"layer{layer_idx}_post_attn_norm_input.pt")):
        x = torch.load(os.path.join(GPU_DUMPS, f"layer{layer_idx}_post_attn_norm_input.pt"))
        x = x.reshape(-1, x.shape[-1]).to(dt)
        cases.append((f"gpu_T{x.shape[0]}", x))
        g = torch.load(os.path.join(GPU_DUMPS, f"layer{layer_idx}_moe_output.pt"))
        gpu_ref = g.reshape(-1, g.shape[-1]).float()
    for T in (64, 32):
        cases.append((f"rand_T{T}", (torch.randn(T, H, generator=gen) * 0.5).to(dt)))

    outs = _decode_moe_outputs([x for _, x in cases], layer_idx, world_size, dynamic=False)
    if not os.path.exists(ref_path):
        torch.save({name: o for (name, _), o in zip(cases, outs)}, ref_path)
        print(f"\n  [AB] saved reference outputs for {[n for n, _ in cases]} to {ref_path}", flush=True)
    ref = torch.load(ref_path)
    for (name, _), o in zip(cases, outs):
        r = ref[name]
        diff = (o - r).abs()
        rel = (diff.max() / r.abs().max()).item()
        print(f"\n  [AB {name}] new vs reference kernel: rel_max={rel:.6f} diff_max={diff.max():.6f} "
              f"mean={diff.mean():.7f} identical={bool(torch.equal(o, r))}", flush=True)
        if name.startswith("gpu_") and gpu_ref is not None:
            for tag, t in (("reference", r), ("new", o)):
                gd = (t - gpu_ref).abs()
                print(f"  [AB {name}] {tag:9s} vs GPU: rel_max={(gd.max() / gpu_ref.abs().max()).item():.4f} "
                      f"diff_max={gd.max():.6f} mean={gd.mean():.7f}", flush=True)
        assert rel < 2e-2, f"[{name}] new vs reference kernel rel_max {rel:.4f} exceeds 2e-2"


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("layer_idx", [0])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_fused_all_reduce_matches_separate(world_size, layer_idx):
    """Parity: in decode, one fp32 all-reduce of (routed + gated shared-expert) partials must
    match the separate bf16 routed and fp32 shared-expert all-reduces, on the real layer
    weights. Cases: random T=1 and T=128, and T=128 made of 4 rows repeated 32 times.
    """
    dt = torch.bfloat16
    H = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    H = (H.text_config if hasattr(H, "text_config") else H).hidden_size
    gen = torch.Generator().manual_seed(1234)
    fused = {"VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR": "1"}
    separate = {"VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR": "0"}

    cases = [(f"decode_T{T}", (torch.randn(T, H, generator=gen) * 0.5).to(dt)) for T in (1, 128)]
    cases.append(("decode_rep4_T128", (torch.randn(4, H, generator=gen) * 0.5).to(dt).repeat(32, 1)))
    ref = _decode_moe_outputs([x for _, x in cases], layer_idx, world_size, dynamic=True, extra_env=separate)
    new = _decode_moe_outputs([x for _, x in cases], layer_idx, world_size, dynamic=True, extra_env=fused)

    for (name, _), r, n in zip(cases, ref, new):
        diff = (n - r).abs()
        rel = (diff.max() / r.abs().max()).item()
        print(f"\n  [{name}] fused vs separate all-reduce: rel_max={rel:.6f} diff_max={diff.max():.6f} "
              f"mean={diff.mean():.7f} identical={bool(torch.equal(n, r))}", flush=True)
        assert rel < 2e-2, f"[{name}] fused vs separate all-reduce rel_max {rel:.4f} exceeds 2e-2"


@pytest.mark.parametrize("world_size", [int(os.environ.get("MOE_AB_WORLD_SIZE", "64"))])
@pytest.mark.parametrize("layer_idx", [0])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_prefill_fused_all_reduce_matches_separate(world_size, layer_idx):
    """Parity: in prefill (bf16 prefill all-reduces), one all-reduce of (routed + gated shared-expert) partials
    (VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL) must match the separate routed and shared-expert all-reduces, on
    the real layer weights. Cases: one row of 256 tokens padded to 512, and 4 rows of 2048 with 2048/1500/1024/700 real
    tokens (the 4 x 2048 prefill step of the long-prompt runs)."""
    H = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    H = (H.text_config if hasattr(H, "text_config") else H).hidden_size
    gen = torch.Generator().manual_seed(4321)
    base = {"VLLM_NEURON_BACKEND_QWEN35_PREFILL_AR_BF16": "1"}
    fused = {**base, "VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL": "1"}
    separate = {**base, "VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL": "0"}
    specs = [("1x256_in_512", [256], 512), ("4x2048", [2048, 1500, 1024, 700], 2048)]
    cases = [_prefill_case(lens, t_pad, H, gen) for _, lens, t_pad in specs]
    ref = _prefill_moe_outputs(cases, layer_idx, world_size, hybrid=True, extra_env=separate)
    new = _prefill_moe_outputs(cases, layer_idx, world_size, hybrid=True, extra_env=fused)

    for (name, lens, t_pad), (_, positions), r, n in zip(specs, cases, ref, new):
        real = (positions.reshape(-1) > 0) | (torch.arange(positions.numel()) % t_pad == 0)
        r, n = r[real], n[real]
        diff = (n - r).abs()
        rel = (diff.max() / r.abs().max()).item()
        rms = ((n - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item()
        print(f"\n  [{name}] fused vs separate prefill all-reduce: rel_max={rel:.6f} rel_rms={rms:.2e} "
              f"diff_max={diff.max():.6f} identical={bool(torch.equal(n, r))}", flush=True)
        assert rel < 2e-2, f"[{name}] fused vs separate prefill all-reduce rel_max {rel:.4f} exceeds 2e-2"


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.parametrize("layer_idx", [0])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_decode_dynamic_dense_matches_static(world_size, layer_idx):
    """Parity: the dynamic all-expert MoE TKG at dense routing (tokens x top_k > experts,
    VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC_DENSE=1) must match the static all-expert
    kernel, on the real layer weights.

    Cases: T=128 from the GPU b128 decode dump (also checked vs GPU), random T=128, and
    T=128 made of 4 distinct random rows repeated 32 times (the run_perf benchmark pattern,
    where most local experts get no token).
    """
    dt = torch.bfloat16
    H = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    H = (H.text_config if hasattr(H, "text_config") else H).hidden_size
    gen = torch.Generator().manual_seed(1234)
    cases, gpu_ref = [], None
    if GPU_DUMPS and os.path.exists(os.path.join(GPU_DUMPS, f"layer{layer_idx}_post_attn_norm_input.pt")):
        x = torch.load(os.path.join(GPU_DUMPS, f"layer{layer_idx}_post_attn_norm_input.pt"))
        cases.append((f"gpu_T{x.reshape(-1, x.shape[-1]).shape[0]}", x.reshape(-1, x.shape[-1]).to(dt)))
        g = torch.load(os.path.join(GPU_DUMPS, f"layer{layer_idx}_moe_output.pt"))
        gpu_ref = g.reshape(-1, g.shape[-1]).float()
    cases.append(("rand_T128", (torch.randn(128, H, generator=gen) * 0.5).to(dt)))
    cases.append(("rep4_T128", (torch.randn(4, H, generator=gen) * 0.5).to(dt).repeat(32, 1)))

    inputs = [x for _, x in cases]
    dense = {"VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC_DENSE": "1"}
    static = _decode_moe_outputs(inputs, layer_idx, world_size, dynamic=False)
    dynamic = _decode_moe_outputs(inputs, layer_idx, world_size, dynamic=True, extra_env=dense)

    for (name, _), s, d in zip(cases, static, dynamic):
        diff = (d - s).abs()
        rel = (diff.max() / s.abs().max()).item()
        print(f"\n  [{name}] dynamic-dense vs static: rel_max={rel:.6f} diff_max={diff.max():.6f} "
              f"mean={diff.mean():.7f} identical={bool(torch.equal(d, s))}", flush=True)
        if name.startswith("gpu_") and gpu_ref is not None:
            for tag, o in (("static", s), ("dynamic", d)):
                gd = (o - gpu_ref).abs()
                print(f"  [{name}] {tag:7s} vs GPU: rel_max={(gd.max() / gpu_ref.abs().max()).item():.4f} "
                      f"diff_max={gd.max():.6f}", flush=True)
        assert rel < 2e-2, f"[{name}] dynamic-dense vs static rel_max {rel:.4f} exceeds 2e-2"


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_teacher_forced_vs_gpu(world_size):
    """Per-layer MoE isolation on teacher-forced prompts: feed the GPU's post-norm MoE input
    (layer{i}_post_attn_norm_output.pt) to layer i's prefill MoE and compare with
    layer{i}_moe_output.pt at every position. GPU_DUMPS_TF has one subdirectory per prompt (see
    test_4layers_teacher_forced_vs_gpu). Separates MoE error from mixer error in the 4-layer test.
    """
    dt = torch.bfloat16
    root = os.environ.get("GPU_DUMPS_TF", "/home/hnchn/qwen3_5/gpu/dumps_4L_distinct")
    names = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "input_ids.pt")))
    if not names:
        pytest.skip(f"no teacher-forced dumps under {root}")

    def _load(name, f):
        t = torch.load(os.path.join(root, name, f))
        return t[0] if t.dim() == 3 else t

    for layer_idx in range(4):
        cases, refs = [], []
        for name in names:
            x = _load(name, f"layer{layer_idx}_post_attn_norm_output.pt").to(dt)
            T = x.shape[0]
            t_pad = ((T + 63) // 64) * 64
            hidden = torch.zeros(t_pad, x.shape[1], dtype=dt)
            hidden[:T] = x
            positions = torch.zeros(1, t_pad, dtype=torch.int32)
            positions[0, :T] = torch.arange(T, dtype=torch.int32)
            cases.append((hidden, positions))
            refs.append((name, T, _load(name, f"layer{layer_idx}_moe_output.pt").float()[:T]))
        outs = _prefill_moe_outputs(cases, layer_idx, world_size, hybrid=True)
        for (name, T, g), o in zip(refs, outs):
            n = o[:T]
            d = (n - g).abs().amax(dim=-1) / g.abs().amax(dim=-1).clamp(min=1e-6)
            rel = ((n - g).abs().max() / g.abs().max()).item()
            quart = [f"{float(c.mean()):.4f}" for c in torch.chunk(d, 4)]
            print(f"\n  [MoE-TF layer {layer_idx} {name}] T={T} rel_max={rel:.4f} per-pos mean={d.mean():.4f} "
                  f"max={d.max():.4f}@{int(d.argmax())} by quarter={quart}", flush=True)


@pytest.mark.parametrize("world_size", [64])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_decode_teacher_forced_vs_gpu(world_size):
    """Decode MoE (forward_decode, NF.moe_block_tkg) on the GPU's exact MoE inputs at the decode positions.

    For each prompt in GPU_DUMPS_TF, the rows at positions prompt_len.. of the pre-norm MoE input
    (layer{i}_post_attn_norm_input.pt; forward_decode fuses the RMSNorm) go through the decode MoE as one
    batch of 64 tokens. The MoE treats each token alone, so this equals 64 decode steps. The test compares
    the output with the GPU parallel MoE output (layer{i}_moe_output.pt) and prints the GPU floor:
    rel(GPU true decode, GPU parallel) from GPU_DUMPS_TF_DECODE. In the 4-layer forced decode, the MoE gets
    the Neuron residual stream. This test gives the same MoE the GPU inputs, so it separates the MoE error
    from the sensitivity of the router to a perturbed input.
    """
    root = os.environ.get("GPU_DUMPS_TF", "/home/hnchn/qwen3_5/gpu/dumps_4L_distinct")
    dec_root = os.environ.get("GPU_DUMPS_TF_DECODE", root + "_decode")
    names = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "meta.json")))
    if not names:
        pytest.skip(f"no teacher-forced dumps under {root}")
    rows = 64

    def _load(base, name, f):
        t = torch.load(os.path.join(base, name, f)).float()
        return t.reshape(-1, t.shape[-1])

    for layer_idx in range(4):
        inputs, refs = [], []
        for name in names:
            plen = json.load(open(os.path.join(root, name, "meta.json")))["prompt_len"]
            x = _load(root, name, f"layer{layer_idx}_post_attn_norm_input.pt")[plen:plen + rows]
            g = _load(root, name, f"layer{layer_idx}_moe_output.pt")[plen:plen + rows]
            n = x.shape[0]
            fd = os.path.join(dec_root, name, "decode", f"layer{layer_idx}_moe_output.pt")
            gd = _load(dec_root, name, os.path.join("decode", f"layer{layer_idx}_moe_output.pt"))[:n] if os.path.exists(fd) else None
            # Pad to a fixed batch so every prompt uses one compiled graph. Pad rows repeat the last row.
            xp = torch.cat([x, x[-1:].expand(rows - n, -1)]) if n < rows else x
            inputs.append(xp.to(torch.bfloat16))
            refs.append((name, n, g, gd))
        outs = _decode_moe_outputs(inputs, layer_idx, world_size, dynamic=False)
        for (name, n, g, gd), o in zip(refs, outs):
            o = o[:n]
            rel = (o - g).norm(dim=-1) / g.norm(dim=-1).clamp(min=1e-6)
            line = (f"\n  [MoE-decode-TF layer {layer_idx} {name}] rows={n} rel L2 vs GPU parallel: "
                    f"mean={rel.mean():.4f} median={rel.median():.4f} max={rel.max():.4f}@{int(rel.argmax())}")
            if gd is not None:
                fl = (gd - g).norm(dim=-1) / g.norm(dim=-1).clamp(min=1e-6)
                line += f" | GPU floor (decode vs parallel): mean={fl.mean():.4f} max={fl.max():.4f}"
            print(line, flush=True)


@pytest.mark.parametrize("world_size", [int(os.environ.get("MOE_AB_WORLD_SIZE", "64"))])
@pytest.mark.usefixtures("dist_cleanup")
def test_moe_prefill_lnc_ab(world_size):
    """Prefill MoE (moe_cte shard_on_block) on layer 0 at LNC-2 (64 ranks) vs LNC-1 (128 ranks).

    Set MOE_PREFILL_AB_REF to a .pt path. The first run saves its outputs there, and a later run
    (another MOE_AB_WORLD_SIZE / NEURON_LOGICAL_NC_CONFIG) compares. Cases: the b128 benchmark shape
    (128 rows x T_pad 64, 10-30 real tokens) and one dense row of 256 tokens.
    """
    ref_path = os.environ.get("MOE_PREFILL_AB_REF")
    if not ref_path:
        pytest.skip("MOE_PREFILL_AB_REF not set")
    H = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    H = (H.text_config if hasattr(H, "text_config") else H).hidden_size
    gen = torch.Generator().manual_seed(1234)
    specs = [("short_128x64", torch.randint(10, 31, (128,), generator=gen).tolist(), 64),
             ("dense_1x256", [256], 256)]
    cases = [_prefill_case(lens, t_pad, H, gen) for _, lens, t_pad in specs]
    outs = _prefill_moe_outputs(cases, 0, world_size, hybrid=False)
    named = {}
    for (name, lens, t_pad), o in zip(specs, outs):
        real = torch.zeros(len(lens), t_pad, dtype=torch.bool)
        for b, k in enumerate(lens):
            real[b, :k] = True
        named[name] = o[real.reshape(-1)]
    if not os.path.exists(ref_path):
        torch.save(named, ref_path)
        print(f"\n  [AB prefill] saved reference outputs to {ref_path}", flush=True)
    ref = torch.load(ref_path)
    for name, o in named.items():
        r = ref[name]
        diff = (o - r).abs()
        rel = (diff.max() / r.abs().max()).item()
        print(f"\n  [AB prefill {name}] world {world_size} vs reference: rel_max={rel:.6f} "
              f"mean={diff.mean():.7f}", flush=True)
        assert rel < 2e-2, f"[{name}] rel_max {rel:.4f} exceeds 2e-2"
