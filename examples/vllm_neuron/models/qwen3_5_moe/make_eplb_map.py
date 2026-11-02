# SPDX-License-Identifier: Apache-2.0
"""Build a static EPLB map (vllm_neuron/model/qwen3_5_moe/eplb_static.py) from a routing histogram: per layer, the
per-expert routed token counts (n_e), averaged over the histogram's steps, placed with vLLM's EPLB policy.
Calibrate on prompts disjoint from the benchmarks. Optionally report the predicted max / mean 128-token blocks per rank
on another histogram (out of sample).

python make_eplb_map.py --hist calib.json --out map.json [--ranks 128] [--redundant 128] [--keep] [--eval bench.json]
  --keep: keep the contiguous experts as each rank's first slots (eplb_place_keep; bf16, no padding slot)
  --perm: an expert permutation map instead (VLLM_NEURON_BACKEND_QWEN35_EXPERT_PERM_MAP): LPT packing of each layer's
          loads onto the ranks, no replicas (eplb_place(counts, ranks, 0)); --null-layers-of map.json leaves out the
          layers a static EPLB map covers (a layer takes one or the other)
  hist: list of {"step", "layer", "n_e": [E counts]} rows (mxfp4-trn3/scripts/routing_hist.py)."""
import argparse
import importlib.util
import json
import math
import os

try:
    from vllm_neuron.model.qwen3_5_moe.eplb_static import eplb_place, eplb_place_keep, pad_even
except (ImportError, TypeError):  # without the package's runtime deps: load the module file itself
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "vllm_neuron", "model",
                      "qwen3_5_moe", "eplb_static.py")
    _spec = importlib.util.spec_from_file_location("eplb_static", _p)
    _m = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_m)
    eplb_place, eplb_place_keep, pad_even = _m.eplb_place, _m.eplb_place_keep, _m.pad_even


def layer_counts(path):
    rows = json.load(open(path))
    acc, n = {}, {}
    for r in rows:
        a = acc.setdefault(r["layer"], [0.0] * len(r["n_e"]))
        n[r["layer"]] = n.get(r["layer"], 0) + 1
        for i, v in enumerate(r["n_e"]):
            a[i] += v
    return [[v / n[l] for v in acc[l]] for l in sorted(acc)]


def blocks_per_rank(slots, counts, ranks, block=128):
    per = len(slots) // ranks
    reps = {}
    for e in slots:
        if e >= 0:
            reps[e] = reps.get(e, 0) + 1
    return [sum(math.ceil(counts[e] / reps[e] / block - 1e-9) if e >= 0 and counts[e] > 0 else 0
                for e in slots[r * per:(r + 1) * per]) for r in range(ranks)]


ap = argparse.ArgumentParser()
ap.add_argument("--hist", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ranks", type=int, default=128)
ap.add_argument("--redundant", type=int, default=128)
ap.add_argument("--eval", default=None)
ap.add_argument("--keep", action="store_true")
ap.add_argument("--perm", action="store_true")
ap.add_argument("--null-layers-of", default=None, help="null the layers this map covers")
ap.add_argument("--top-layers", type=int, default=0,
                help="replicas only in the K layers with the largest drop in max blocks per rank on --hist (others null)")
ap.add_argument("--tokens", type=float, default=0, help="scale --hist counts to this many tokens per step")
ap.add_argument("--static-blocks", type=int, default=0, help="blocks the kernel runs per call regardless (gain floor)")
ap.add_argument("--block", type=int, default=128)
ap.add_argument("--source", default="")
a = ap.parse_args()
fit = layer_counts(a.hist)
E = len(fit[0])
if a.perm:
    layers = [eplb_place(c, a.ranks, 0) for c in fit]
elif a.keep:
    layers = [eplb_place_keep(c, a.ranks, a.redundant) for c in fit]
else:
    layers = [pad_even(eplb_place(c, a.ranks, a.redundant), a.ranks) for c in fit]  # even slots: block-mapping kernel
S = len(layers[0]) // a.ranks
if a.top_layers:
    sc = (a.tokens / (sum(fit[0]) / 10)) if a.tokens else 1.0  # top-10 routing: sum(n_e) = 10 x tokens
    st = a.static_blocks  # the kernel runs this many blocks per call whether they hold rows or not
    gain = sorted(((max(st, *blocks_per_rank(list(range(E)), [x * sc for x in c], a.ranks, a.block))
                    - max(st, *blocks_per_rank(layers[l], [x * sc for x in c], a.ranks, a.block)), -l)
                   for l, c in enumerate(fit)), reverse=True)
    keep = {-g[1] for g in gain[:a.top_layers]}
    layers = [layers[l] if l in keep else None for l in range(len(layers))]
    print(f"replica layers (top {a.top_layers} on --hist): {sorted(keep)}")
if a.null_layers_of:
    other = json.load(open(a.null_layers_of))["layers"]
    layers = [None if other[l] is not None else s for l, s in enumerate(layers)]
    print(f"null layers (in {a.null_layers_of}): {[l for l, s in enumerate(other) if s is not None]}")
desc = ("expert permutation (LPT, no replicas)" if a.perm else
        f"vLLM EPLB policy{', contiguous experts kept' if a.keep else ''}, +{a.redundant} redundant")
json.dump({"num_ranks": a.ranks, "num_experts": E, "slots_per_rank": S, "layers": layers,
           "source": a.source or f"{desc}, fit on {a.hist}"}, open(a.out, "w"))
print(f"{len(layers)} layers, {E} experts, {a.ranks} ranks x {S} slots -> {a.out}")
if a.eval:
    ev = layer_counts(a.eval)
    base = [e for e in range(E)]
    mx0, mx1, r1 = [], [], []
    for l, c in enumerate(ev):
        b0 = blocks_per_rank(base, c, a.ranks, a.block)
        b1 = blocks_per_rank(layers[l] if layers[l] is not None else base, c, a.ranks, a.block)
        mx0.append(max(b0))
        mx1.append(max(b1))
        r1.append(max(b1) / (sum(b1) / len(b1)))
    r1.sort()
    print(f"eval on {a.eval}: max blocks/rank (mean over layers) contiguous {sum(mx0) / len(mx0):.1f} -> EPLB "
          f"{sum(mx1) / len(mx1):.1f}; median max/mean {r1[len(r1) // 2]:.2f}; sum of max blocks {sum(mx0)} -> {sum(mx1)}")
