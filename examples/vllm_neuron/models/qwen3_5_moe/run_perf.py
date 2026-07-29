# SPDX-License-Identifier: Apache-2.0
"""Perf-measurement run for Qwen3.5-397B-A17B on Neuron (vLLM offline).

Reports per-request TTFT / TPOT / E2E / throughput. Prefers vLLM's per-request
RequestOutput.metrics (scheduler-accurate TTFT/TPOT); falls back to wall-clock
(with a separate max_tokens=1 pass for TTFT) if metrics aren't populated.

Runs one warmup pass first (excludes compile / first-run), then --iters measured
iterations over the prompts for stable numbers.

Same engine config as run.py (TP=64, EP=64, 256 bucket, block_size=128, num_seqs=1).
"""
import argparse
import os
import statistics as st
import time

from vllm import LLM, SamplingParams

os.environ["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] = "10800"
os.environ["VLLM_NEURON_COMPILATION_TIMEOUT"] = "10800"
os.environ["VLLM_WORKER_TIMEOUT"] = "10800"

PROMPTS = [
    "I am gonna keep counting forever, 1 2 3 4 5 ",
    "The capital of France is ",
    "Once upon a time, there was a ",
    "def fibonacci(n):",
]


def build_llm(args):
    additional_config = {
        "neuron_config": {
            "quantization": "bf16",
            "on_device_sampling_config": {},
            "num_batched_tokens_buckets": [256],
            "num_seqs_buckets": [1],
            "ep_degree": 64,
        },
    }
    kwargs = {}
    if args.num_layers is not None:
        def _override_layers(hf_config):
            if hasattr(hf_config, "text_config") and hf_config.text_config is not None:
                hf_config.text_config.num_hidden_layers = args.num_layers
            else:
                hf_config.num_hidden_layers = args.num_layers
            return hf_config
        kwargs["hf_overrides"] = _override_layers

    return LLM(
        model=args.model_checkpoint,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=1,
        block_size=128,
        tensor_parallel_size=64,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        enable_expert_parallel=True,
        distributed_timeout_seconds=10800,
        additional_config=additional_config,
        **kwargs,
    )


def _metrics_ttft_tpot(out, n_out):
    """Extract (ttft, tpot, e2e) from vLLM RequestOutput.metrics if available, else None."""
    m = getattr(out, "metrics", None)
    if m is None:
        return None
    at = getattr(m, "arrival_time", None)
    ft = getattr(m, "first_token_time", None)
    lt = getattr(m, "last_token_time", None)
    fin = getattr(m, "finished_time", None)
    if at is None or ft is None:
        return None
    ttft = ft - at
    e2e = (fin - at) if fin is not None else None
    tpot = ((lt - ft) / (n_out - 1)) if (lt is not None and n_out > 1) else None
    return ttft, tpot, e2e


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-checkpoint", type=str, default="Qwen/Qwen3.5-397B-A17B")
    parser.add_argument("--num-layers", type=int, default=None,
                        help="Override num_hidden_layers (for faster compilation during bring-up)")
    parser.add_argument("--max-tokens", type=int, default=64, help="Output tokens per request")
    parser.add_argument("--iters", type=int, default=3, help="Measured iterations over the prompt set")
    args = parser.parse_args()

    llm = build_llm(args)
    sp = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, top_p=1.0)
    sp1 = SamplingParams(max_tokens=1, temperature=0.0, top_p=1.0)

    # ---- Warmup (compile / first-run; discarded) ----
    print("\n=== Perf warmup (discarded) ===", flush=True)
    _ = llm.generate(PROMPTS, sp)
    print("=== Warmup done ===", flush=True)

    rows = []
    metric_src = None
    for it in range(args.iters):
        for idx, p in enumerate(PROMPTS):
            t0 = time.perf_counter()
            outs = llm.generate([p], sp, use_tqdm=False)
            wall_e2e = time.perf_counter() - t0

            o = outs[0]
            n_out = len(o.outputs[0].token_ids)

            mt = _metrics_ttft_tpot(o, n_out)
            if mt is not None:
                ttft, tpot, e2e = mt
                if tpot is None and n_out > 1:
                    tpot = (wall_e2e - ttft) / (n_out - 1)
                if e2e is None:
                    e2e = wall_e2e
                metric_src = "vllm-metrics"
            else:
                # Fallback: separate max_tokens=1 pass approximates TTFT (prefill + 1 token).
                t1 = time.perf_counter()
                _ = llm.generate([p], sp1, use_tqdm=False)
                ttft = time.perf_counter() - t1
                tpot = (wall_e2e - ttft) / (n_out - 1) if n_out > 1 else float("nan")
                e2e = wall_e2e
                metric_src = "wallclock"

            decode_tps = (1.0 / tpot) if tpot and tpot == tpot and tpot > 0 else float("nan")
            e2e_tps = (n_out / e2e) if e2e and e2e > 0 else float("nan")
            print(
                f"  iter{it} P{idx}: TTFT={ttft*1000:.1f} ms | TPOT={tpot*1000:.1f} ms "
                f"({decode_tps:.1f} tok/s) | E2E={e2e*1000:.1f} ms for {n_out} tok "
                f"({e2e_tps:.1f} tok/s) | out={o.outputs[0].text[:40]!r}",
                flush=True,
            )
            rows.append({"ttft": ttft, "tpot": tpot, "e2e": e2e, "n_out": n_out})

    # ---- Summary ----
    valid_tpot = [r["tpot"] for r in rows if r["tpot"] == r["tpot"]]  # drop NaN
    print(f"\n=== NEURON PERF SUMMARY ({metric_src}) — {len(rows)} runs, "
          f"max_tokens={args.max_tokens} ===", flush=True)
    print(f"  mean TTFT = {st.mean([r['ttft'] for r in rows])*1000:.1f} ms "
          f"(p50={st.median([r['ttft'] for r in rows])*1000:.1f})", flush=True)
    if valid_tpot:
        print(f"  mean TPOT = {st.mean(valid_tpot)*1000:.1f} ms "
              f"(p50={st.median(valid_tpot)*1000:.1f}) -> {1/st.mean(valid_tpot):.1f} tok/s decode", flush=True)
    print(f"  mean E2E  = {st.mean([r['e2e'] for r in rows])*1000:.1f} ms", flush=True)


if __name__ == "__main__":
    main()
