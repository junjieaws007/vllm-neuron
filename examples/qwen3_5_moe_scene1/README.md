# Qwen3.5-122B-A10B scene 1 (video caption, offline throughput) on trn2.48xlarge

This example serves Qwen3.5-122B-A10B for video captioning at high offline throughput: two replicas per node, TP64 at
LNC 1, and W8A8 routed experts. The configuration name is fp8dr4x. `serve_fp8dr4x.sh` describes each part.

Tested on the Deep Learning AMI Neuron vLLM 0.32.0.1.3.0 (Neuron SDK 2.34, Ubuntu 24.04).

## Steps

1. Install this repository into the AMI vLLM venv:

   ```bash
   source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate
   pip install --no-deps -e .
   ```

2. Convert the FP8 checkpoint. The routed experts are re-quantized per output channel:

   ```bash
   huggingface-cli download Qwen/Qwen3.5-122B-A10B-FP8 --local-dir $HOME/models/Qwen3.5-122B-A10B-FP8
   python examples/qwen3_5_moe_scene1/convert_fp8.py --src $HOME/models/Qwen3.5-122B-A10B-FP8 \
     --dst $HOME/models/Qwen3.5-122B-A10B-FP8-neuron-ch --mode neuron-channel
   ```

3. Build the nkilib overlay. It contains the prefill MoE kernel and the KVDP attention patch:

   ```bash
   bash examples/qwen3_5_moe_scene1/build_nki_overlay.sh $HOME/scene1/nki_overlay
   ```

4. (Optional) Run a 4-layer smoke test. It compiles in a few minutes and its output text is not meaningful:

   ```bash
   MODEL=$HOME/models/Qwen3.5-122B-A10B-FP8-neuron-ch bash examples/qwen3_5_moe_scene1/smoke_4layer.sh
   ```

5. Start the two replicas. Start replica 1 only after replica 0 logs "Application startup complete". The first
   start compiles for approx. 35 minutes; later starts with the same `CACHE_ROOT` load from the cache.

   ```bash
   export MODEL=$HOME/models/Qwen3.5-122B-A10B-FP8-neuron-ch
   bash examples/qwen3_5_moe_scene1/serve_fp8dr4x.sh 0   # cores 0-63, port 8000
   bash examples/qwen3_5_moe_scene1/serve_fp8dr4x.sh 1   # cores 64-127, port 8001
   ```

   Use a new `CACHE_ROOT` after you change the model code or a kernel.

6. Send OpenAI chat requests with one video each to both ports. The service samples greedily, with thinking off,
   fps 4 and at most 160 frames.

## Accuracy check

`tf_text_server.py` runs teacher-forced top-1 agreement against reference HF BF16 logits. Near-ties (HF top-1/top-2
margin <= 0.375) are reported apart from the other differences.

## Notes

- Qwen3.5 MoE uses the V1 Neuron model runner (`model_runner_v2_policy.py` excludes it from the hybrid V2-only rule).
- These settings are off by default and `serve_fp8dr4x.sh` turns them on: `VLLM_NEURON_BACKEND_QWEN3VL_RANK_LOCAL_PACK`,
  `VLLM_NEURON_BACKEND_QWEN3VL_LOCAL_PIXELS`, `VLLM_NEURON_BACKEND_EMPTY_CACHE_AFTER_WARMUP`, and
  `VLLM_NEURON_BACKEND_KV_ADMIT_BY_REQUEST_LEN`.
