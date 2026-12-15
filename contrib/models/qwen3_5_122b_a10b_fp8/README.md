# Qwen3.5-122B-A10B scene 1 (video caption, offline throughput) on trn2.48xlarge

Serve [Qwen/Qwen3.5-122B-A10B-FP8](https://huggingface.co/Qwen/Qwen3.5-122B-A10B-FP8)
(`Qwen3_5MoeForConditionalGeneration`) for video captioning at high offline throughput: two replicas per node, TP64 at
LNC 1 each, W8A8 routed experts. The configuration name is fp8dr4x; `scripts/serve_fp8dr4x.sh` lists each part.

> **Note:** Contrib models are community contributions and may have limited testing or performance optimization
> compared to the officially-supported models under `vllm_neuron/model/`. The compatibility matrix and the results
> below record what was tested.

## Compatibility

| Item | Tested |
|---|---|
| Instance | trn2.48xlarge (2 replicas x 64 NeuronCores, LNC 1) |
| vllm-neuron | 0.32.0.1.3.0 (exactly: the plugin changes are diffs against this version) |
| Neuron SDK | 2.34 (Deep Learning AMI Neuron vLLM 0.32.0.1.3.0, Ubuntu 24.04) |
| Checkpoint | `Qwen/Qwen3.5-122B-A10B-FP8`, converted with `scripts/convert_fp8.py --mode neuron-channel` |

## How this folder works

The model code is Han Chen's Qwen3.5 MoE implementation for vllm-neuron (branch `hnchn/qwen3.5moe-perf`) plus the
scene-1 changes. Some of the implementation is in the plugin itself: the model runner, the worker and the scheduler
(row-group-local KV pools, DeltaNet state slots, the V1 runner for this hybrid model), and small changes to the
kernel wrappers and the Qwen3-VL vision helpers. This folder applies those changes at run time and does not edit the
installed plugin:

| Path | Contents |
|---|---|
| `src/plugin.py` | `register()`, the `vllm.general_plugins` entry point. It calls `core_patch.install()` in every vLLM process |
| `src/core_patch.py` | Applies the diffs in `src/core_patches/` to the installed plugin modules: a module that is not imported yet loads from the patched file; an imported module runs the patched source and keeps its classes. A diff that does not apply exactly stops the process |
| `src/core_patches/` | One unified diff per plugin module (25 modules), against vllm-neuron 0.32.0.1.3.0. `model.registry.py.patch` adds the architectures to `get_models()` |
| `src/overlay/model/qwen3_5_moe/` | The model package, imported as `vllm_neuron.model.qwen3_5_moe` |
| `src/overlay/vllm/` | New plugin modules: `core/row_group_kv_pools.py`, `worker/row_group_rows.py`, `worker/worker_gc.py` |
| `scripts/` | Checkpoint conversion, nkilib overlay (prefill MoE kernel and KVDP d256 patch), serve scripts, accuracy script |
| `test/` | `unit/test_core_patch.py` (CPU: every diff applies), `integration/test_model.py` (teacher-forced top-1 on a server) |

## Usage

1. Install this folder into the AMI vLLM venv (vllm-neuron 0.32.0.1.3.0 is installed there):

   ```bash
   source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate
   pip install --no-deps -e contrib/models/qwen3_5_122b_a10b_fp8
   ```

   `pip uninstall vllm-neuron-contrib-qwen3-5-122b-a10b-fp8` removes the plugin changes.

2. Convert the checkpoint. The routed experts are re-quantized per output channel:

   ```bash
   hf download Qwen/Qwen3.5-122B-A10B-FP8 --local-dir $HOME/models/Qwen3.5-122B-A10B-FP8
   python contrib/models/qwen3_5_122b_a10b_fp8/scripts/convert_fp8.py --mode neuron-channel \
     --src $HOME/models/Qwen3.5-122B-A10B-FP8 --dst $HOME/models/Qwen3.5-122B-A10B-FP8-neuron-ch
   ```

3. Build the nkilib overlay:

   ```bash
   bash contrib/models/qwen3_5_122b_a10b_fp8/scripts/build_nki_overlay.sh $HOME/scene1/nki_overlay
   ```

4. (Optional) A 4-layer smoke test compiles in a few minutes. Its output text is not meaningful:

   ```bash
   MODEL=$HOME/models/Qwen3.5-122B-A10B-FP8-neuron-ch bash contrib/models/qwen3_5_122b_a10b_fp8/scripts/smoke_4layer.sh 0
   ```

5. Start the two replicas. Start replica 1 after replica 0 logs "Application startup complete". The first start
   compiles for approx. 40 minutes; a later start with the same `CACHE_ROOT` loads from the cache:

   ```bash
   export MODEL=$HOME/models/Qwen3.5-122B-A10B-FP8-neuron-ch
   bash contrib/models/qwen3_5_122b_a10b_fp8/scripts/serve_fp8dr4x.sh 0   # cores 0-63, port 8000
   bash contrib/models/qwen3_5_122b_a10b_fp8/scripts/serve_fp8dr4x.sh 1   # cores 64-127, port 8001
   ```

   Send some requests to each replica before you measure: the first requests of a new shape load lazily.

6. Send OpenAI chat requests with one video each to both ports. The service samples greedily, with thinking off,
   fps 4 and at most 160 frames.

## Tests

```bash
pytest contrib/models/qwen3_5_122b_a10b_fp8/test/unit -v          # CPU, needs vllm-neuron 0.32.0.1.3.0
QWEN35_TF_CORPUS=tf_corpus.json QWEN35_TF_REF=tf_hf.json \
  pytest contrib/models/qwen3_5_122b_a10b_fp8/test/integration -v -s   # needs a running replica on port 8000
```

`scripts/tf_text_server.py` describes the corpus and reference format; make the reference with HF BF16 on CPU.

## Results

Measured 2026-12-15 on one trn2.48xlarge (spot), vllm-neuron 0.32.0.1.3.0 from the AMI, this folder installed.

| Check | Result |
|---|---|
| Unit tests (`test/unit`, CPU) | 26 passed |
| Text accuracy (`test/integration`, teacher-forced top-1 vs HF BF16, 954 positions) | 931/954 = 97.59 %; 20 of the 23 differences are near-ties (HF margin <= 0.375) |
| Customer video benchmark, c192 per replica, 60 s warm-up + 480 s, both replicas at once, after one warm-up pass | 1,088 + 1,088 requests, 0 errors; prompt + generated tokens 7,682 + 7,638 = **15,320 tok/s per node = 958 tok/s per chip**; TPOT p50 39.6 ms, TTFT p50 28 s |

The same code with the changes applied in the plugin source gives the same text and video outputs (byte-identical
captions, same accuracy) and 15,475 tok/s per node. On vllm-neuron 0.31 (SDK 2.28) the configuration measured
16,825 tok/s per node; the 0.32 port is approx. 8 % slower, not yet investigated.
