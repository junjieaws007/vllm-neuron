# SPDX-License-Identifier: Apache-2.0
import argparse
import os
from vllm import LLM, SamplingParams

os.environ["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] = "3600"
os.environ["VLLM_NEURON_COMPILATION_TIMEOUT"] = "3600"
os.environ["VLLM_WORKER_TIMEOUT"] = "3600"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-checkpoint",
        type=str,
        default="Qwen/Qwen3.5-397B-A17B",
        help="Path to the model checkpoint",
    )
    parser.add_argument(
        "--multimodal",
        action="store_true",
        help="Enable multimodal (vision) support",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help="Override num_hidden_layers (for faster compilation during bring-up)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=50,
        help="Max output tokens generated per prompt",
    )
    args = parser.parse_args()

    additional_config = {
        "neuron_config": {
            "quantization": "bf16",
            "on_device_sampling_config": {},
            "num_batched_tokens_buckets": [256],
            "num_seqs_buckets": [1],
            "ep_degree": 64,
        },
        # NRT profiling via vLLM's profiler interface (see
        # doc/vllm_neuron/source/design/vllm/neuron-profiling.md).
        # Toggled at runtime with llm.start_profile() / llm.stop_profile().
        "neuron_profiler": {
            "activities": ["device_profile", "system_profile", "host_memory"],
            "neuron_cores": [0],  # rank 0 only -> one NeuronCore -> small footprint
            "output_dir": os.environ.get("NEURON_RT_INSPECT_OUTPUT_DIR"),
        },
    }

    kwargs = {}
    if args.multimodal:
        additional_config["vision_neuron_config"] = {
            "num_vision_tokens_buckets": [256, 512, 1024],
            "vision_attention_block_size": 2048,
            "tp_size": -1,
            "vision_token_merge_factor": 4,
        }

    if args.num_layers is not None:
        def _override_layers(hf_config):
            if hasattr(hf_config, "text_config") and hf_config.text_config is not None:
                hf_config.text_config.num_hidden_layers = args.num_layers
            else:
                hf_config.num_hidden_layers = args.num_layers
            return hf_config
        kwargs["hf_overrides"] = _override_layers

    llm = LLM(
        model=args.model_checkpoint,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=1,
        block_size=128,
        tensor_parallel_size=64,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        enable_expert_parallel=True,
        additional_config=additional_config,
        profiler_config={"profiler": "cuda"},
        **kwargs,
    )

    token_prompts = [
        "I am gonna keep counting forever, 1 2 3 4 5 ",
        "The capital of France is ",
        "Once upon a time, there was a ",
        "def fibonacci(n):",
    ]

    sampling_params = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, top_p=1.0, logprobs=5)

    llm.start_profile()
    outputs = llm.generate(token_prompts, sampling_params)
    llm.stop_profile()

    for output in outputs:
        prompt = output.prompt
        print(f"\n{'='*60}")
        print(f"Prompt: {prompt!r}")
        first_logprobs = output.outputs[0].logprobs[0] if output.outputs[0].logprobs else None
        if first_logprobs:
            print("First token top-5 logprobs:")
            sorted_lp = sorted(first_logprobs.items(), key=lambda x: x[1].logprob, reverse=True)[:5]
            for i, (tok_id, lp) in enumerate(sorted_lp):
                print(f"  {i+1}. {tok_id:>6} ({lp.decoded_token!r:>12}): {lp.logprob:.4f}")
        print(f"Output: {output.outputs[0].text!r}")


if __name__ == "__main__":
    main()
