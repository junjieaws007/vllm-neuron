#!/usr/bin/env bash
# build_nki_overlay.sh <out_dir>: make the scene-1 nkilib tree. It is a copy of the installed nkilib with:
#   - the scene-1 prefill MoE kernel (nki_overlay/core/moe/moe_cte: FP8 double row, HW DGE, per-token dynamic FP8,
#     engine rebalance, two-block pipelining, pre-quantized all-gather rows; flags NKILIB_MOE_*),
#   - the KVDP attention patch for d_head > 128 (patch_kvdp_d256.py).
# serve_fp8dr4x.sh puts <out_dir> first on PYTHONPATH.
set -euo pipefail
OUT=${1:?usage: build_nki_overlay.sh <out_dir>}
HERE=$(cd "$(dirname "$0")" && pwd)
# The installed nkilib package (SDK 2.34: site-packages/nkilib).
SRC=$(python3 -c 'import nkilib, os; print(os.path.dirname(nkilib.__file__))')
rm -rf "$OUT" && mkdir -p "$OUT"
cp -a "$SRC" "$OUT/nkilib"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
cp "$HERE"/nki_overlay/core/moe/moe_cte/*.py "$OUT/nkilib/core/moe/moe_cte/"
python3 "$HERE/nki_overlay/patch_kvdp_d256.py" "$OUT/nkilib/experimental/transformer"
echo "nkilib overlay at $OUT (from $SRC)"
