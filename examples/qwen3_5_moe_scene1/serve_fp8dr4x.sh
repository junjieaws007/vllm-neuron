#!/usr/bin/env bash
# serve_fp8dr4x.sh <replica 0|1>: Qwen3.5-122B-A10B scene-1 service (video caption, offline throughput) on
# trn2.48xlarge. Two replicas per node, TP64 at LNC 1 each: replica i uses physical cores 64*i .. 64*i+63 and port
# 8000+i. Start replica 0, wait for "Application startup complete" in its log, then start replica 1.
#
# Configuration (fp8dr4x):
#   - W8A8 routed experts: per-channel FP8 weights (convert_fp8.py --mode neuron-channel) and per-token dynamic FP8
#     activations. Decode runs the decode giga kernel with fp8a_moe_block. Prefill runs the nki_overlay moe_cte.
#   - MoE all-gather in FP8 (pre-quantized rows, router before the all-gather).
#   - KVDP decode attention with KVDP-local KV: 32 KV pools (2 row groups x 16 KVDP slices).
#   - bf16 vision tower, ViT TP8 x DP8, rank-local pixel packing.
#   - Host: per-frame ViT tables, vision encoder before the wait for the previous step, no NRT completion busy-poll.
#   - Greedy-only on-device sampling, max_num_seqs 128 in one decode bucket, BF16 KV, max_model_len 16384.
#
# Env: MODEL (converted checkpoint), CACHE_ROOT (compile cache; use a new directory after a code or kernel edit),
#      NKI_OVERLAY (build_nki_overlay.sh output), LOG_DIR, API_SERVERS (24), MAXLEN (16384), EXTRA_ENV ("K=V ...").
#      ENC_CACHE_BLOCKS (65537: the on-device encoder cache in merged tokens, + 1 scratch block).
#      VLLM_EXTRA_ARGS (more vllm serve arguments, e.g. --enable-log-requests).
#      Smoke tests: HF_OVERRIDES (JSON, e.g. 4 layers), TPAD (prefill buckets), ENC_BUCKET (vision buckets).
set -euo pipefail
I=${1:-0}
MODEL=${MODEL:?set MODEL to the converted checkpoint (convert_fp8.py --mode neuron-channel)}
CACHE_ROOT=${CACHE_ROOT:-$HOME/scene1/cache_fp8dr4x}
NKI_OVERLAY=${NKI_OVERLAY:-$HOME/scene1/nki_overlay}
LOG_DIR=${LOG_DIR:-$HOME/scene1/logs}
TP=64; NS=128; MAXLEN=${MAXLEN:-16384}
TPAD=${TPAD:-2048,3072,4096,6144,8192,10240,16384}; ENC_BUCKET=${ENC_BUCKET:-8192, 16384, 24576, 40960}
mkdir -p "$LOG_DIR" "$CACHE_ROOT"

# Runtime and platform.
export PYTHONPATH="$NKI_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=1 NEURON_RT_IO_RING_CACHE_SIZE=4
export NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION=0
export VLLM_CACHE_ROOT=$CACHE_ROOT NKI_COMPILE_CACHE_URL=$CACHE_ROOT/nki_compile_cache NKI_TRACE_CACHE_URL=$CACHE_ROOT/nki_trace_cache
export VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 VLLM_NEURON_COMPILATION_TIMEOUT=7200 \
  VLLM_WORKER_TIMEOUT=7200
export VLLM_VIDEO_LOADER_BACKEND=opencv VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB=1024 VLLM_MQ_MAX_CHUNK_BYTES_MB=256
# Scheduler and KV.
export VLLM_NEURON_BACKEND_KV_ADMIT_BY_REQUEST_LEN=1 VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.15
export VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV=1 VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS=1
export VLLM_NEURON_BACKEND_QWEN35_KVDP_LOCAL_KV=1 VLLM_NEURON_BACKEND_QWEN35_KV_POOL_GROUPS=32
export VLLM_NEURON_BACKEND_EMPTY_CACHE_AFTER_WARMUP=1
# Language model kernels.
export VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC=0 VLLM_NEURON_BACKEND_QWEN35_MOE_CTE_HYBRID=1
export VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE=1
export VLLM_NEURON_BACKEND_QWEN35_FP8_GK=1 VLLM_NEURON_BACKEND_QWEN35_FP8_GK_A8=1
export VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_PRE_AG=1 VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_AG_FP8=1
export NKILIB_MOE_FP8_DR=1 NKILIB_MOE_HWDGE=1 NKILIB_MOE_FP8_DYN=1 NKILIB_MOE_BAL_FD=1 NKILIB_MOE_BAL_AB=1 NKILIB_MOE_PAIR=3
# Vision tower and host path.
export VLLM_NEURON_BACKEND_QWEN35_VISION_FP32=0
export VLLM_NEURON_BACKEND_QWEN3VL_RANK_LOCAL_PACK=1 VLLM_NEURON_BACKEND_QWEN3VL_LOCAL_PIXELS=1
export QWEN3VL_FRAME_TABLES=1 QWEN35_EARLY_ENCODER=1
for kv in ${EXTRA_ENV:-}; do export "$kv"; done

CFG=$(cat <<JSON
{"neuron_config": {"quantization": "bf16", "num_batched_tokens_buckets": [$TPAD], "num_seqs_buckets": [$NS],
                   "ep_degree": $TP, "max_prefills_per_batch": 1, "max_logprobs": 0,
                   "on_device_sampling_config": {"all_greedy": true}},
 "encoder_neuron_config": {"num_encoder_input_buckets": [$ENC_BUCKET], "encoder_attention_block_size": 512,
                           "tp_size": 8, "dp_size": 8, "encoder_cache_num_blocks": ${ENC_CACHE_BLOCKS:-65537}}}
JSON
)
C0=$((TP * I)); C1=$((TP * I + TP - 1)); PORT=$((8000 + I)); LOG=$LOG_DIR/serve_fp8dr4x_$I.log
env | grep -E '^(VLLM|NEURON_|NKI|NKILIB|QWEN|PYTHONPATH)' | sort > "$LOG.env"
NEURON_VISIBLE_DEVICES=$C0-$C1 setsid nohup vllm serve "$MODEL" --served-model-name Qwen/Qwen3.5-122B-A10B --port $PORT \
  --tensor-parallel-size $TP --enable-expert-parallel --max-model-len $MAXLEN \
  --max-num-seqs $NS --max-num-batched-tokens $(echo $TPAD | tr ',' '\n' | sort -n | tail -1) --block-size 128 --kv-cache-dtype auto \
  --no-enable-chunked-prefill --no-enable-prefix-caching \
  --default-chat-template-kwargs '{"enable_thinking": false}' --trust-request-mm-kwargs \
  --limit-mm-per-prompt '{"image": 0, "video": 1}' --media-io-kwargs '{"video": {"fps": 4}}' \
  --mm-processor-kwargs '{"fps": 4, "max_frames": 160}' --api-server-count ${API_SERVERS:-24} \
  ${HF_OVERRIDES:+--hf-overrides "$HF_OVERRIDES"} ${VLLM_EXTRA_ARGS:-} --additional-config "$CFG" > "$LOG" 2>&1 < /dev/null &
echo "replica $I: TP$TP cores $C0-$C1 port $PORT pid $! log $LOG"
