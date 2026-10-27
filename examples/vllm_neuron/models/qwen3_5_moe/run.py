# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import statistics as st
import time
from vllm import LLM, SamplingParams

os.environ["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] = "3600"
os.environ["VLLM_NEURON_COMPILATION_TIMEOUT"] = "3600"
os.environ["VLLM_WORKER_TIMEOUT"] = "3600"


def auto_sampling_dp(sampling_dp, tp, decode_batch):
    """--sampling-dp, or by default TP at TP 128 (LNC-1) when the decode batch is a multiple of TP, else 1. At TP 128
    the all-rank top-k gather of 128 x 256 candidates costs 1-1.5 ms per decode step; sampling_dp 128 removes it
    (sampling_dp 8 hangs at TP 128)."""
    if sampling_dp is not None:
        return sampling_dp
    return tp if tp == 128 and decode_batch % tp == 0 else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, default=64,
                        help="Tensor-parallel and expert-parallel degree. 64 at LNC-2 on trn2.48xlarge; 128 at "
                             "LNC-1 (set NEURON_LOGICAL_NC_CONFIG=1).")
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
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=None,
        help="How many prompts to run. Defaults to all built-in prompts. "
             "If greater than the number of built-in prompts, they are cycled.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of discarded warmup passes before the measured run "
             "(excludes compile / first-run overhead). 0 to disable.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="If set, run a batched throughput pass that submits this many prompts in a "
             "single generate() call so they decode together (decode batch ~= concurrency, "
             "rounded up to a num_seqs bucket). Requires max_num_seqs >= concurrency and the "
             "matching bucket in num_seqs_buckets (e.g. 128).",
    )
    parser.add_argument(
        "--prefill-batch",
        type=int,
        default=None,
        help="Number of prompts prefilled together per batched-prefill step "
             "(= max_prefills_per_batch). Defaults to --concurrency (prefill the whole batch "
             "at once). Set smaller (e.g. 64/32) to prefill in chunks and cut the prefill "
             "activation HBM (bucket = prefill_batch * T_pad); decode still runs at "
             "--concurrency. Must divide --concurrency evenly (the scheduler admits exactly "
             "this many at a time, so a non-dividing remainder would stall).",
    )
    parser.add_argument(
        "--no-profile",
        action="store_true",
        help="Disable NRT profiling. The rank-0 device profile reserves ~4 GB of HBM for "
             "profiler buffers, which no longer fits next to the 60-layer weights + KV cache.",
    )
    parser.add_argument(
        "--num-seqs-bucket",
        type=int,
        default=128,
        help="Decode batch bucket (num_seqs_buckets=[N], max_num_seqs=N). 128 serves the "
             "batched runs; use 1 to measure true batch-1 decode latency (a single request "
             "is otherwise padded to the 128 bucket). Must be >= --concurrency.",
    )
    parser.add_argument("--sampling-dp", type=int, default=None,
                        help="Sampling data-parallel degree (on_device_sampling_config.sampling_dp_degree). With N > 1, an "
                             "all-to-all gives each rank batch/N rows over N vocab shards, so the top-k gather "
                             "spans TP/N ranks. 1 keeps the all-rank gather. Default: TP at TP 128 (LNC-1) when "
                             "the decode batch is a multiple of TP, else 1.")
    parser.add_argument(
        "--prefill-tpad",
        type=int,
        default=256,
        help="Per-row prefill length T_pad for batched prefill. Every prompt must fit in T_pad. "
             "The prefill bucket is prefill_batch * T_pad. The default 256 equals max_model_len. "
             "Short prompts can use a smaller T_pad (e.g. 64) to cut padding.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=256,
        help="max_model_len (prompt + output tokens). The default 256 fits the short prompt sets; production-length "
             "prompts need a larger one (and --prefill-tpad up to it).",
    )
    parser.add_argument(
        "--prompts-file",
        type=str,
        default=None,
        help="JSON list of prompt strings. It replaces the built-in prompts. --num-prompts selects from it.",
    )
    args = parser.parse_args()
    if args.concurrency and args.concurrency > args.num_seqs_bucket:
        raise ValueError(
            f"--concurrency ({args.concurrency}) exceeds --num-seqs-bucket ({args.num_seqs_bucket})"
        )

    # Batched (batch-dim) prefill: when concurrency > 1, pack B prompts into one prefill step.
    # Each row is padded to T_pad (--prefill-tpad, default max_model_len), so the per-step prefill token bucket is
    # B * T_pad. B = 1 keeps classic single-sequence prefill. Requires every prompt <= T_pad.
    # B defaults to --concurrency (prefill the whole batch at once); --prefill-batch overrides
    # it to prefill in smaller chunks (decode still runs at --concurrency) to cut prefill HBM.
    _max_model_len = args.max_model_len
    _pf_tpad = args.prefill_tpad
    if not 0 < _pf_tpad <= _max_model_len:
        raise ValueError(f"--prefill-tpad ({_pf_tpad}) must be in 1..{_max_model_len} (max_model_len)")
    _conc = args.concurrency if (args.concurrency and args.concurrency > 1) else 1
    if args.prefill_batch is not None:
        if args.prefill_batch < 1:
            raise ValueError(f"--prefill-batch must be >= 1, got {args.prefill_batch}")
        if args.prefill_batch > _conc:
            raise ValueError(
                f"--prefill-batch ({args.prefill_batch}) must be <= --concurrency ({_conc})"
            )
        if _conc % args.prefill_batch != 0:
            raise ValueError(
                f"--concurrency ({_conc}) must be divisible by --prefill-batch "
                f"({args.prefill_batch}); the scheduler admits exactly prefill_batch prompts "
                f"per step, so a non-dividing remainder would stall."
            )
        _pf_batch = args.prefill_batch
    else:
        _pf_batch = _conc
    _prefill_total = _pf_tpad * _pf_batch

    sdp = auto_sampling_dp(args.sampling_dp, args.tp, args.num_seqs_bucket)
    additional_config = {
        "neuron_config": {
            "quantization": "bf16",
            "on_device_sampling_config": (
                {"sampling_dp_degree": sdp} if sdp > 1 else {}
            ),
            "num_batched_tokens_buckets": [_prefill_total],
            "num_seqs_buckets": [args.num_seqs_bucket],
            "ep_degree": args.tp,
            "max_prefills_per_batch": _pf_batch,
        },
    }
    if not args.no_profile:
        # NRT profiling via vLLM's profiler interface (see
        # doc/vllm_neuron/source/design/vllm/neuron-profiling.md).
        # Toggled at runtime with llm.start_profile() / llm.stop_profile().
        additional_config["neuron_profiler"] = {
            "activities": ["device_profile", "system_profile", "host_memory"],
            # Rank 0 only by default (small footprint). QWEN35_PROFILE_CORES="0,64" also profiles a
            # core on another chip, to compare collective arrival times across ranks.
            "neuron_cores": [int(c) for c in os.environ.get("QWEN35_PROFILE_CORES", "0").split(",")],
            "output_dir": os.environ.get("NEURON_RT_INSPECT_OUTPUT_DIR"),
        }

    kwargs = {}
    if args.multimodal:
        additional_config["encoder_neuron_config"] = {
            "num_encoder_input_buckets": [256, 512, 1024],
            "encoder_attention_block_size": 2048,
            "tp_size": -1,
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
        max_model_len=_max_model_len,
        max_num_batched_tokens=_prefill_total,
        max_num_seqs=args.num_seqs_bucket,
        block_size=128,
        tensor_parallel_size=args.tp,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        enable_expert_parallel=True,
        additional_config=additional_config,
        **({} if args.no_profile else {"profiler_config": {"profiler": "cuda"}}),
        **kwargs,
    )

    token_prompts = [
        "I am gonna keep counting forever, 1 2 3 4 5 ",
        "The capital of France is ",
        "Once upon a time, there was a ",
        "def fibonacci(n):",
    ]
    if args.prompts_file:
        with open(args.prompts_file) as f:
            token_prompts = json.load(f)

    # Select how many prompts to run: default all; cycle the base list if more
    # are requested than are built in.
    if args.num_prompts is not None:
        if args.num_prompts <= 0:
            raise ValueError(f"--num-prompts must be positive, got {args.num_prompts}")
        base = token_prompts
        token_prompts = [base[i % len(base)] for i in range(args.num_prompts)]
    print(f"Running {len(token_prompts)} prompt(s), max_tokens={args.max_tokens}")

    sampling_params = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, top_p=1.0, logprobs=5)

    # Warmup pass(es): discarded so the profiled + measured run excludes compile /
    # first-run overhead. Kept outside start_profile() so the profile captures the
    # warm steady state.
    _batched_mode = bool(args.concurrency and args.concurrency > 1)

    # Per-request latency loop (always batch 1). Skipped when concurrency > 1 -- in that
    # case only the batched throughput run at the end executes.
    if not _batched_mode:
        for w in range(max(args.warmup, 0)):
            print(f"=== Warmup {w+1}/{args.warmup} (discarded) ===", flush=True)
            _ = llm.generate(token_prompts, sampling_params, use_tqdm=False)
        if args.warmup > 0:
            print("=== Warmup done ===", flush=True)

        # ---- Measured run (wall-clock) ----
        # RequestOutput.metrics is not populated by the offline V1 engine, so time each
        # request with the host wall clock. One prompt at a time gives per-request E2E
        # (max_num_seqs=1 means batching wouldn't help anyway). TTFT comes from a
        # separate max_tokens=1 pass (prefill + first token); TPOT is the remaining
        # decode wall time / (n_out - 1). NOTE: wall-clock includes host dispatch /
        # detokenize overhead, so treat these as relative (e.g. GPU vs Neuron) numbers,
        # not absolute device latency (use the NRT device profile for that).
        sp_ttft = SamplingParams(max_tokens=1, temperature=0.0, top_p=1.0)

        if not args.no_profile:
            llm.start_profile()
        results = []  # (RequestOutput, e2e_wall_seconds)
        t_all0 = time.perf_counter()
        for p in token_prompts:
            t0 = time.perf_counter()
            outs = llm.generate([p], sampling_params, use_tqdm=False)
            results.append((outs[0], time.perf_counter() - t0))
        wall_total = time.perf_counter() - t_all0
        if not args.no_profile:
            llm.stop_profile()

        # TTFT pass (max_tokens=1), outside the profile so it doesn't pollute the trace.
        ttft_by_idx = {}
        for idx, p in enumerate(token_prompts):
            t0 = time.perf_counter()
            _ = llm.generate([p], sp_ttft, use_tqdm=False)
            ttft_by_idx[idx] = time.perf_counter() - t0

        rows = []
        for idx, (output, e2e) in enumerate(results):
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

            # Per-request TTFT / TPOT / E2E (wall-clock).
            n_out = len(output.outputs[0].token_ids)
            ttft = ttft_by_idx[idx]
            tpot = (e2e - ttft) / (n_out - 1) if n_out > 1 else float("nan")
            decode_tps = (1.0 / tpot) if (tpot == tpot and tpot > 0) else float("nan")
            e2e_tps = (n_out / e2e) if e2e > 0 else float("nan")
            print(f"Perf[wallclock]: TTFT={ttft*1000:.1f} ms | TPOT={tpot*1000:.1f} ms "
                  f"({decode_tps:.1f} tok/s) | E2E={e2e*1000:.1f} ms for {n_out} tok "
                  f"({e2e_tps:.1f} tok/s)")
            rows.append({"ttft": ttft, "tpot": tpot, "e2e": e2e, "n_out": n_out})

        # ---- Summary ----
        ttfts = [r["ttft"] for r in rows]
        valid_tpot = [r["tpot"] for r in rows if r["tpot"] == r["tpot"]]  # drop NaN
        e2es = [r["e2e"] for r in rows]
        print(f"\n=== PERF SUMMARY (wallclock) — {len(rows)} prompts, max_tokens={args.max_tokens} ===")
        if ttfts:
            print(f"  mean TTFT = {st.mean(ttfts)*1000:.1f} ms (p50={st.median(ttfts)*1000:.1f})")
        if valid_tpot:
            print(f"  mean TPOT = {st.mean(valid_tpot)*1000:.1f} ms "
                  f"(p50={st.median(valid_tpot)*1000:.1f}) -> {1/st.mean(valid_tpot):.1f} tok/s decode")
        if e2es:
            print(f"  mean E2E  = {st.mean(e2es)*1000:.1f} ms")
        print(f"  wall-clock total (measured passes) = {wall_total*1000:.1f} ms")

    # ---- Batched concurrency run (throughput) ----
    # Submits `--concurrency` prompts in ONE generate() call so they decode together,
    # forming a decode batch of that size (rounded up to a num_seqs bucket). This is how
    # to exercise batch>1: the per-request loop above always runs at batch 1. Requires
    # max_num_seqs >= concurrency and the matching bucket in num_seqs_buckets.
    if _batched_mode:
        conc = args.concurrency
        conc_prompts = [token_prompts[i % len(token_prompts)] for i in range(conc)]
        for w in range(max(args.warmup, 0)):
            print(f"=== Warmup {w+1}/{args.warmup} (discarded, batch {conc}) ===", flush=True)
            _ = llm.generate(conc_prompts, sampling_params, use_tqdm=False)
        print(f"\n=== Batched concurrency run: {conc} prompts submitted together "
              f"(decode batch ~{conc}), max_tokens={args.max_tokens} ===", flush=True)
        if not args.no_profile:
            llm.start_profile()
        t0 = time.perf_counter()
        conc_outs = llm.generate(conc_prompts, sampling_params, use_tqdm=False)
        wall = time.perf_counter() - t0
        if not args.no_profile:
            llm.stop_profile()
        total_out = sum(len(o.outputs[0].token_ids) for o in conc_outs)
        print(f"  {conc} reqs | {total_out} output tokens | wall={wall*1000:.1f} ms "
              f"| aggregate throughput={total_out / wall:.1f} tok/s", flush=True)
        for o in conc_outs[:3]:
            print(f"  sample output: {o.outputs[0].text!r}", flush=True)

        # Batch-correctness: under greedy, all sequences sharing a prompt must produce
        # byte-identical token ids. Divergence => cross-sequence contamination at batch>1
        # (KV / DeltaNet state / routing bleeding across the batch).
        from collections import defaultdict
        groups = defaultdict(list)
        for i, o in enumerate(conc_outs):
            groups[conc_prompts[i]].append((i, tuple(o.outputs[0].token_ids), o.outputs[0].text))
        print(f"\n=== Batch-consistency check (same prompt -> identical greedy output) ===", flush=True)
        all_match = True
        for items in groups.values():
            ref_idx, ref_ids, ref_text = items[0]
            bad = [(i, txt) for i, ids, txt in items if ids != ref_ids]
            ok = not bad
            all_match = all_match and ok
            print(f"  prompt idx {ref_idx} x{len(items)}: "
                  f"{'MATCH' if ok else f'MISMATCH at idx {[i for i, _ in bad]}'}", flush=True)
            # Always show the prompt + reference output (even on MATCH), so it can be
            # compared against the single-seq ground truth for the same prompt.
            print(f"    prompt: {conc_prompts[ref_idx]!r}", flush=True)
            print(f"    ref idx {ref_idx}: {ref_text!r}", flush=True)
            if not ok:
                for i, txt in bad:
                    print(f"    bad idx {i}: {txt!r}", flush=True)
        print(f"  RESULT: {'ALL IDENTICAL' if all_match else 'DIVERGENCE DETECTED'}", flush=True)

        # Full per-row dump: every row's prompt + output text, so each batched row can be
        # checked against the single-seq output for the SAME prompt (identical prompt +
        # greedy => every row must equal the single-seq ground truth, not just each other).
        print(f"\n=== Batched per-row outputs (all {len(conc_outs)} rows) ===", flush=True)
        for i, o in enumerate(conc_outs):
            print(f"  idx {i:>3}: prompt={conc_prompts[i]!r} -> {o.outputs[0].text!r}", flush=True)


if __name__ == "__main__":
    main()
