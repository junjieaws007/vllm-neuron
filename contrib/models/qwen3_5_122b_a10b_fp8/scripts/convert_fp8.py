"""Convert Qwen/Qwen3.5-122B-A10B-FP8 (block-wise 128x128 FP8, e4m3fn) for vLLM-Neuron on trn2.

python convert_fp8.py --src FP8_DIR --dst OUT_DIR --mode neuron   # FP8 routed experts, everything else BF16
python convert_fp8.py --src FP8_DIR --dst OUT_DIR --mode bf16     # every weight dequantized (HF reference)
python convert_fp8.py --src FP8_DIR --dst OUT_DIR --mode neuron-channel  # FP8 experts re-quantized per output channel

Both modes write the BF16 checkpoint's key layout: routed experts fused per layer as
  model.language_model.layers.L.mlp.experts.gate_up_proj [E, 2I, H]  (gate rows, then up rows)
  model.language_model.layers.L.mlp.experts.down_proj    [E, H, I]
Dequantization: w = fp8 * weight_scale_inv (per 128x128 block), rounded once to bf16.
neuron mode keeps the experts in float8_e4m3fn with every value halved (exact for normal values; trn2's
float8_e4m3 caps at 240) and stores the matching fused block scales x 2 in fp32:
  ...mlp.experts.gate_up_proj_scale_inv [E, 2I/128, H/128], ...mlp.experts.down_proj_scale_inv [E, H/128, I/128].
neuron-channel mode (GLM-5.2 prefill recipe): per output row r, s_r = max_j scale_inv[r/128, j];
  w' = e4m3(w * scale_inv[r/128, c/128] / s_r * 240/448)  (|w'| <= 240), per-channel scale S_r = s_r * 448/240.
  ...gate_up_proj_scale_inv [E, 2I, 1], ...down_proj_scale_inv [E, H, 1] (fp32), for nkilib moe_cte shard_on_i.
mtp.* is dropped. config.json: quantization_config removed; neuron mode sets text_config.expert_weight_dtype.
"""
import argparse
import json
import os
import re
import shutil
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

B = 128
EXP = re.compile(r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.weight$")


def requant_channel(w, s):
    """fp8 [R, C] with block scales [R/128, C/128] -> (e4m3 values <= 240 [R, C], per-row fp32 scale [R])."""
    R, C = w.shape
    sb = s.float()
    s_row_blk = sb.amax(dim=1)  # [R/128]
    ratio = (sb / s_row_blk[:, None]).repeat_interleave(B, 0)[:R].repeat_interleave(B, 1)[:, :C]
    w2 = (w.float() * ratio * (240.0 / 448.0)).to(torch.float8_e4m3fn)
    s_row = s_row_blk.repeat_interleave(B)[:R] * (448.0 / 240.0)
    return w2, s_row


def dequant(w, s):
    """fp8 [R, C] x block scales [ceil(R/128), ceil(C/128)] -> bf16 (fp32 product, one rounding)."""
    R, C = w.shape
    sf = s.float().repeat_interleave(B, 0)[:R].repeat_interleave(B, 1)[:, :C]
    return (w.float() * sf).to(torch.bfloat16)


class Reader:
    def __init__(self, d):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.files = {}

    def get(self, k):
        f = self.map[k]
        if f not in self.files:
            self.files[f] = safe_open(os.path.join(self.d, f), "pt")
        return self.files[f].get_tensor(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--mode", choices=["neuron", "bf16", "neuron-channel"], required=True)
    ap.add_argument("--threads", type=int, default=64)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.dst, exist_ok=True)
    rd = Reader(a.src)
    keys = [k for k in rd.map if not k.startswith("mtp.")]
    experts = {}  # layer -> {(e, proj): key}
    plain = []
    for k in keys:
        if k.endswith("weight_scale_inv"):
            continue
        m = EXP.match(k)
        if m:
            experts.setdefault(int(m.group(2)), {})[(int(m.group(3)), m.group(4))] = k
        else:
            plain.append(k)
    index, t0 = {}, time.time()

    # 1. Non-expert tensors: dequantize the FP8 ones, copy the rest. One output file per ~4 GB.
    buf, n_buf, part = {}, 0, 0

    def flush():
        nonlocal buf, n_buf, part
        if buf:
            name = f"model-other-{part:03d}.safetensors"
            save_file(buf, os.path.join(a.dst, name), metadata={"format": "pt"})
            index.update({k: name for k in buf})
            buf, n_buf, part = {}, 0, part + 1
    for k in plain:
        t = rd.get(k)
        sk = k + "_scale_inv"
        if t.dtype == torch.float8_e4m3fn:
            assert sk in rd.map, f"fp8 tensor without a scale: {k}"
            t = dequant(t, rd.get(sk))
        buf[k] = t.contiguous()
        n_buf += t.numel() * t.element_size()
        if n_buf > 4 << 30:
            flush()
    flush()
    print(f"non-expert tensors: {len(plain)} in {time.time() - t0:.0f}s", flush=True)

    # 2. Routed experts, one file per layer.
    for L in sorted(experts):
        ex = experts[L]
        E = 1 + max(e for e, _ in ex)
        prefix = EXP.match(ex[(0, "gate")]).group(1)
        gu, gus, dn, dns = [], [], [], []
        for e in range(E):
            g, u, d = (rd.get(ex[(e, p)]) for p in ("gate", "up", "down"))
            sg, su, sd = (rd.get(ex[(e, p)] + "_scale_inv") for p in ("gate", "up", "down"))
            if a.mode == "bf16":
                gu.append(torch.cat([dequant(g, sg), dequant(u, su)], 0))
                dn.append(dequant(d, sd))
            elif a.mode == "neuron-channel":
                (g2, gs), (u2, us), (d2, ds) = requant_channel(g, sg), requant_channel(u, su), requant_channel(d, sd)
                gu.append(torch.cat([g2, u2], 0))
                gus.append(torch.cat([gs, us], 0).reshape(-1, 1))
                dn.append(d2)
                dns.append(ds.reshape(-1, 1))
            else:
                assert g.shape[0] % B == 0 and g.shape[1] % B == 0 and d.shape[1] % B == 0, "128-aligned blocks"
                gu.append(torch.cat([g, u], 0))
                gus.append(torch.cat([sg, su], 0).float())
                dn.append(d)
                dns.append(sd.float())
        out = {}
        if a.mode == "bf16":
            out[f"{prefix}.gate_up_proj"] = torch.stack(gu).contiguous()
            out[f"{prefix}.down_proj"] = torch.stack(dn).contiguous()
        elif a.mode == "neuron-channel":
            out[f"{prefix}.gate_up_proj"] = torch.stack(gu).contiguous()
            out[f"{prefix}.down_proj"] = torch.stack(dn).contiguous()
            out[f"{prefix}.gate_up_proj_scale_inv"] = torch.stack(gus).contiguous()  # [E, 2I, 1]
            out[f"{prefix}.down_proj_scale_inv"] = torch.stack(dns).contiguous()    # [E, H, 1]
        else:
            half = lambda w: (w.float() * 0.5).to(torch.float8_e4m3fn)
            out[f"{prefix}.gate_up_proj"] = half(torch.stack(gu)).contiguous()
            out[f"{prefix}.down_proj"] = half(torch.stack(dn)).contiguous()
            out[f"{prefix}.gate_up_proj_scale_inv"] = (torch.stack(gus) * 2.0).contiguous()
            out[f"{prefix}.down_proj_scale_inv"] = (torch.stack(dns) * 2.0).contiguous()
        name = f"model-experts-{L:03d}.safetensors"
        save_file(out, os.path.join(a.dst, name), metadata={"format": "pt"})
        index.update({k: name for k in out})
        print(f"layer {L}: {E} experts in {time.time() - t0:.0f}s", flush=True)

    json.dump({"metadata": {}, "weight_map": index}, open(os.path.join(a.dst, "model.safetensors.index.json"), "w"),
              indent=1)
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    cfg.pop("quantization_config", None)
    cfg.get("text_config", {}).pop("quantization_config", None)
    if a.mode == "neuron":
        cfg["text_config"]["expert_weight_dtype"] = "float8_e4m3fn"
    elif a.mode == "neuron-channel":
        cfg["text_config"]["expert_weight_dtype"] = "float8_e4m3fn_channel"
    json.dump(cfg, open(os.path.join(a.dst, "config.json"), "w"), indent=2)
    for f in os.listdir(a.src):
        if not f.endswith(".safetensors") and f not in ("config.json", "model.safetensors.index.json") \
                and os.path.isfile(os.path.join(a.src, f)):
            shutil.copy(os.path.join(a.src, f), os.path.join(a.dst, f))
    print(f"DONE {a.mode} in {time.time() - t0:.0f}s -> {a.dst}", flush=True)


if __name__ == "__main__":
    main()
