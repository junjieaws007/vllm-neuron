#!/usr/bin/env bash
# smoke_4layer.sh <replica>: 4-layer fp8dr4x (3 DeltaNet + 1 attention layer) with small buckets, to check that the
# graphs trace, compile and serve before the 48-layer cold compile. Outputs are not meaningful text.
export HF_OVERRIDES='{"text_config": {"num_hidden_layers": 4, "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]}}'
export MAXLEN=${MAXLEN:-4096} TPAD=${TPAD:-4096} ENC_BUCKET=${ENC_BUCKET:-8192, 16384}
export CACHE_ROOT=${CACHE_ROOT:-$HOME/scene1/cache_smoke4}
exec bash "$(dirname "$0")/serve_fp8dr4x.sh" "${1:-0}"
