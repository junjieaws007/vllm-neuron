"""VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE numerics on real activations: layer-0 DeltaNet input of real prompts (rows of
prompts_b128_long.json), per-rank slices as at TP128 (key head r // 8, value head r // 2, half r % 2). The in_proj
output p is computed as on the device (bf16 x, bf16 W, fp32 accumulate, bf16 round). Three prologues from that p:
fp32 reference (no rounding after p), the model's torch path (test_gdn_prefill_prologue._torch_path, CONV_SHIFT conv,
per-op bf16 l2norm) and gdn_prefill_prologue_kernel (NKI simulator); then gdn_prefill_kernel (simulator) on each.
Prints relative L2 errors vs the fp32 reference. Needs the checkpoint (not a pytest test).
Usage: PYTHONPATH=<repo> python test/models/qwen3_5_moe/check_gdn_prefill_prologue_real.py CHECKPOINT_DIR PROMPTS_JSON ROW [ROW ...]
2026-10-28 (trn3, prompts_b128_long rows 59 and 19): the kernel is closer to fp32 than the torch path on q, k, kb and on
the GDN kernel's output and final state in all 6 rank slices; vb and g equal."""
import json, os, sys
import numpy as np, torch
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_gdn_prefill_prologue as t  # noqa: E402
import nki  # noqa: E402
from vllm_neuron.model.qwen3_5_moe.gdn_prefill_kernel import gdn_prefill_consts, gdn_prefill_kernel  # noqa: E402

M, PROMPTS, ROWS = sys.argv[1], sys.argv[2], [int(r) for r in sys.argv[3:]]
idx = json.load(open(f"{M}/model.safetensors.index.json"))["weight_map"]
def W(name):
    with safe_open(f"{M}/{idx[name]}", "pt") as f:
        return f.get_tensor(name)
L = "model.language_model.layers.0."
emb = W("model.language_model.embed_tokens.weight"); ln = W(L + "input_layernorm.weight")
wqkv, wz, wb, wa = (W(L + f"linear_attn.{n}.weight") for n in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"))
cw, A_log, dt = W(L + "linear_attn.conv1d.weight").squeeze(1), W(L + "linear_attn.A_log"), W(L + "linear_attn.dt_bias")
print("dtypes", emb.dtype, wqkv.dtype, cw.dtype, A_log.dtype, dt.dtype, flush=True)
tok = AutoTokenizer.from_pretrained(M)
prompts = json.load(open(PROMPTS))
T, bf = 2048, torch.bfloat16

def rmsnorm(h):
    x = h.float(); x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    return ((1.0 + ln.float()) * x).to(bf)

def rel(a, b):
    a, b = torch.as_tensor(np.asarray(a, dtype=np.float32)).flatten(), torch.as_tensor(np.asarray(b, dtype=np.float32)).flatten()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()

def fp32_ref(p, conv_w, mask, A_log1, dt1):
    CD = 2 * t.Dk + t.Dv
    x = p[..., :CD].float(); w = conv_w.float(); Tn = x.shape[1]
    xs = torch.cat([torch.zeros(1, 3, CD), x], 1)
    conv = sum(xs[:, j:j + Tn] * w[:, j] for j in range(4))
    conv = torch.nn.functional.silu(conv) * mask[:, :, None]
    q, k, v = conv[..., :t.Dk], conv[..., t.Dk:2 * t.Dk], conv[..., 2 * t.Dk:]
    l2 = lambda z: z * torch.rsqrt((z * z).sum(-1, keepdim=True) + 1e-6)
    q, k = l2(q) * t.Dk ** -0.5, l2(k)
    beta = torch.sigmoid(p[..., CD + t.Dv:CD + t.Dv + 1].float()) * mask[:, :, None]
    g = -A_log1.float().exp() * torch.nn.functional.softplus(p[..., CD + t.Dv + 1:].float() + dt1.float()) * mask[:, :, None]
    return q, k, k * beta, v * beta, g[..., 0]

for row in ROWS:
    ids = tok(prompts[row]).input_ids; n = len(ids)
    x = rmsnorm(emb[torch.tensor(ids + [0] * (T - n))]).unsqueeze(0)        # padded rows: token 0, masked
    mask = torch.zeros(1, T); mask[0, :n] = 1
    for r in (0, 37, 101):
        kh, vh, half = r // 8, r // 2, r % 2
        rows_q = torch.arange(kh * 128, kh * 128 + 128); rows_k = 2048 + rows_q
        rows_v = 4096 + vh * 128 + half * 64 + torch.arange(64)
        rows_z = vh * 128 + half * 64 + torch.arange(64)
        Wr = torch.cat([wqkv[rows_q], wqkv[rows_k], wqkv[rows_v], wz[rows_z], wb[vh:vh + 1], wa[vh:vh + 1]], 0)   # [386, H]
        p = (x.float() @ Wr.float().T).to(bf)
        conv_w = cw[torch.cat([rows_q, rows_k, rows_v])]
        A1, dt1 = A_log[vh:vh + 1], dt[vh:vh + 1]
        ref = fp32_ref(p, conv_w, mask, A1, dt1)
        (tens, c), _, _ = t._torch_path(p, conv_w, mask, A1, dt1, conv_shift=True)
        ker = t._prologue(p, conv_w, mask, A1, dt1)
        names = ("q", "k", "kb", "vb", "g")
        e_t = [rel(a.reshape(b.shape), b) for a, b in zip(tens[:5], (z.reshape(tens[i].shape) for i, z in enumerate(ref)))]
        e_k = [rel(a.reshape(b.shape), b) for a, b in zip(ker, (z.reshape(tens[i].shape) for i, z in enumerate(ref)))]
        consts = [z.numpy() for z in gdn_prefill_consts(128, t.Dk, "cpu")]
        sim = nki.simulate(gdn_prefill_kernel)
        o_ref, s_ref = sim(*(z.reshape(tens[i].shape).float().numpy() for i, z in enumerate(ref)), *consts, **c)
        o_t, s_t = sim(*(z.numpy() for z in tens[:5]), *consts, **c)
        o_k, s_k = sim(*(z.reshape(tens[i].shape).numpy() for i, z in enumerate(ker)), *consts, **c)
        nn_ = n  # real rows only for the output error
        o_ref, o_t, o_k = (np.asarray(o, np.float32)[:, :nn_] for o in (o_ref, o_t, o_k))
        print(f"row {row} (n {n}) rank {r} (k{kh} v{vh}.{half}): prologue rel err vs fp32  torch " +
              " ".join(f"{a}={b:.2e}" for a, b in zip(names, e_t)) + "  | kernel " + " ".join(f"{a}={b:.2e}" for a, b in zip(names, e_k)) +
              f"\n    GDN out rel err vs fp32: torch {rel(o_t, o_ref):.3e} kernel {rel(o_k, o_ref):.3e};  state: torch {rel(s_t, s_ref):.3e} kernel {rel(s_k, s_ref):.3e}", flush=True)
