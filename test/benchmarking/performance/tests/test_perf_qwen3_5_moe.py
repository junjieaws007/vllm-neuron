# SPDX-License-Identifier: Apache-2.0
"""Performance test for Qwen3.5-397B-A17B (MoE) on Trn2 via the patched LLMPerf client.

Modeled on ``test_perf_qwen3_235bmoe.py``: starts a vLLM OpenAI server through
``run_performance.py`` and drives load with the Qwen3-MoE LLMPerf client,
reporting TTFT / inter-token latency / e2e latency / throughput.

Architecture note — this model is NOT the same as Qwen3-235B:
  Qwen3.5-397B-A17B is a hybrid GatedDeltaNet (linear-attention) + full-attention
  MoE: 512 routed experts, 10 active per token (+1 shared), 60 layers, hidden
  4096, moe_intermediate 1024, num_key_value_heads 2. The only parallelism proven
  in bring-up (examples/vllm_neuron/models/qwen3_5_moe/run_perf.py) is TP=64 with
  pure expert parallelism EP=64 (so moe_tp = TP/EP = 1), BF16 weights + BF16 KV.
  The 235B test's attention-DP / context-parallel / kernel flags are 235B-specific
  and deliberately NOT copied here.

TUNABLES: the perf-scenario shape below (BATCH_SIZE, MAX_SEQ_LEN, MEAN_IN/OUT,
concurrency, request count) are starting points. They must be validated against
what actually compiles and fits in HBM at full 60-layer depth; bring-up so far
has only exercised batch=1 / seq=256. Adjust before treating numbers as real.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from test.utils.fsx_utils.model_path import resolve_model_dir

import pytest

TEST_DIR = Path(__file__).resolve().parent.parent
RUNNER = TEST_DIR / "run_performance.py"
CHAT_TMPL = TEST_DIR.parent.parent / "utils" / "server" / "prompt-template.jinja"

# Qwen3.5-397B-A17B weights live at a custom FSx path (not under the
# neuronx-distributed/inference registry root), so pass the absolute path —
# resolve_model_dir returns absolute paths unchanged. Overridable via env.
MODEL, _ = resolve_model_dir(
    os.environ.get(
        "QWEN35_MODEL_PATH", "/ustore/fsx/shared_rw/models/Qwen3.5-397B-A17B"
    ),
    use_fsx_only=True,
)

# Matches the proven bring-up shape (examples/.../qwen3_5_moe/run_perf.py):
# max_model_len 256, single 256-token batched-tokens bucket, batch=1. The model
# only supports a 256-token context today, so MEAN_IN + MEAN_OUT must stay <= 256.
TP = 64
BATCH_SIZE = 1       # proven shape is batch=1 (num_seqs_buckets=[1]); raise only after it fits at 60 layers
MAX_SEQ_LEN = 256    # total context the model currently supports

MEAN_IN = 128        # input tokens; MEAN_IN + MEAN_OUT must be <= MAX_SEQ_LEN (256)
STDDEV_IN = 0        # fixed length: no risk of a sampled prompt exceeding the 256 budget
MEAN_OUT = 64        # output tokens (matches run_perf.py max_tokens=64)
STDDEV_OUT = 0


def set_neuron_environment():
    """Set required Neuron environment variables."""
    neuron_env = {
        "NEURON_RT_INSPECT_ENABLE": "0",
        "NEURON_RT_NUM_CORES": "64",
        "NEURON_RT_VIRTUAL_CORE_SIZE": "2",
        "XLA_HANDLE_SPECIAL_SCALAR": "1",
    }
    for key, value in neuron_env.items():
        os.environ[key] = value
        print(f"Set {key}={value}")


@pytest.mark.timeout(14400)
def test_qwen3_5_moe_performance(tmp_path: Path):
    assert RUNNER.exists(), f"perf runner not found: {RUNNER}"

    set_neuron_environment()

    # Proven Qwen3.5 config: TP=64 with pure expert parallelism (EP=64 → moe_tp=1),
    # BF16 weights + BF16 KV. Mirrors examples/.../qwen3_5_moe/run_perf.py, which
    # sets ep_degree=64 + enable_expert_parallel=True (the two-key EP contract).
    # Matches examples/vllm_neuron/models/qwen3_5_moe/run_perf.py's effective
    # config: the 5 neuron_config keys it sets, plus tp_degree/seq_len (which
    # offline derives from LLM(tensor_parallel_size=64, max_model_len=256) but
    # the server path expects stated explicitly in the neuron_config blob).
    neuron_config = {
        "tp_degree": TP,
        "seq_len": MAX_SEQ_LEN,
        "ep_degree": 64,          # pure EP; each rank owns 512/64 = 8 experts, moe_tp = TP/EP = 1
        "quantization": "bf16",
        "on_device_sampling_config": {},
        "num_batched_tokens_buckets": [MAX_SEQ_LEN],
        "num_seqs_buckets": [BATCH_SIZE],
    }

    # Persistent compile cache so reruns skip the (long) 60-layer compile: set the
    # COMPILED_MODEL_PATH env var to a fixed dir (e.g. an FSx path). Falls back to
    # the pytest tmp dir (recompiles each run) when the env var is unset.
    _compiled = os.environ.get("COMPILED_MODEL_PATH")
    compiled_dir = Path(_compiled) if _compiled else (tmp_path / f"compiled_qwen3_5_397b_bs{BATCH_SIZE}")
    compiled_dir.mkdir(parents=True, exist_ok=True)

    server_cfg = {
        "name": "perf-qwen3_5-397b-a17b-tp64-ep64-bs1-sl256",
        "model_path": MODEL,
        "batch_size": BATCH_SIZE,
        "tp_degree": TP,
        "server_port": 8000,
        "max_model_len": MAX_SEQ_LEN,
        "block_size": 128,                # matches offline run_perf.py block_size=128
        "n_vllm_threads": TP,
        "custom_chat_template_path": str(CHAT_TMPL),
        "compiled_model_path": str(compiled_dir),
        # The vLLM-Neuron backend reads additional_config["neuron_config"]
        # (neuron_model_runner.py:449); "override_neuron_config" is a legacy
        # transformers-neuronx ModelConfig field that this NxDI fork never reads,
        # so passing it there silently drops the whole blob and the runner falls
        # back to defaults (e.g. num_batched_tokens_buckets -> [128, 256]).
        "additional_config": {"neuron_config": neuron_config},
        "enable_expert_parallel": True,   # second half of the EP two-key contract
        "enable_chunked_prefill": False,
        "enable_prefix_caching": False,
    }

    tok_path, _ = resolve_model_dir(MODEL, require_fsx=False)

    perf_cfg = {
        "client_type": "qwen3_moe_llm_perf",
        "max_concurrent_requests": BATCH_SIZE,
        "max_num_completed_requests": 100,
        "input_size": MEAN_IN,
        "output_size": MEAN_OUT,
        "stddev_input_tokens": STDDEV_IN,
        "stddev_output_tokens": STDDEV_OUT,
        "results_dir": str(tmp_path / "results"),
        "timeout": 1720000,
        "tokenizer": tok_path,
        "sampling_mode": "greedy",
    }

    env = os.environ.copy()

    cmd = [
        sys.executable,
        str(RUNNER),
        "--server",
        json.dumps(server_cfg),
        "--perf",
        json.dumps(perf_cfg),
        "--upload-artifact",
    ]
    print("Running:", " ".join(cmd))
    rc = subprocess.call(cmd, env=env)
    assert rc == 0, f"performance run failed (rc={rc})"
