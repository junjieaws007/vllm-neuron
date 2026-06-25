# SPDX-License-Identifier: Apache-2.0
"""CPU reference inference using HuggingFace transformers.

Used to verify Neuron implementation accuracy by comparing logits/outputs.

Usage:
    python run_cpu.py --model-checkpoint /kaena/models/Qwen3.5-397B-A17B --num-layers 4
"""
import argparse
print("run_cpu.py: imports starting", flush=True)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
print("run_cpu.py: imports done", flush=True)


def main():
    print("run_cpu.py: starting", flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-checkpoint",
        type=str,
        default="Qwen/Qwen3.5-397B-A17B",
        help="Path to the model checkpoint",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=4,
        help="Number of layers to load (default: 4 for quick verification)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=20,
        help="Max tokens to generate",
    )
    parser.add_argument(
        "--output-logits",
        action="store_true",
        help="Print first-token logits for comparison",
    )
    args = parser.parse_args()

    print(f"Loading config from {args.model_checkpoint}...", flush=True)
    config = AutoConfig.from_pretrained(args.model_checkpoint, trust_remote_code=True)

    # Override num_hidden_layers
    if hasattr(config, "text_config") and config.text_config is not None:
        config.text_config.num_hidden_layers = args.num_layers
    else:
        config.num_hidden_layers = args.num_layers
    print(f"Using {args.num_layers} layers", flush=True)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_checkpoint, trust_remote_code=True)

    print("Loading model (CPU, bf16)...")
    model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    # Load weights (only matching layers)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_checkpoint,
        config=config,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    model.eval()

    prompts = [
        "I am gonna keep counting forever, 1 2 3 4 5 ",
        "The capital of France is ",
        "Once upon a time, there was a ",
        "def fibonacci(n):",
    ]

    for prompt in prompts:
        print(f"\n{'='*60}")
        print(f"Prompt: {prompt!r}")

        inputs = tokenizer(prompt, return_tensors="pt")

        if args.output_logits:
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits[0, -1, :]  # last token logits
                top5 = torch.topk(logits.float(), 5)
                print("Top-5 logits (token_id: logit):")
                for idx, (val, tok_id) in enumerate(zip(top5.values, top5.indices)):
                    token_str = tokenizer.decode([tok_id.item()])
                    print(f"  {idx+1}. {tok_id.item():>6} ({token_str!r:>10}): {val.item():.4f}")

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        output_text = tokenizer.decode(generated[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"Output: {output_text!r}")


if __name__ == "__main__":
    main()
