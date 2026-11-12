# SPDX-License-Identifier: Apache-2.0
"""Perf-measurement run for Qwen3.5-397B-A17B on Neuron (vLLM offline).

Reports per-request TTFT / TPOT / E2E / throughput. Prefers vLLM's per-request
RequestOutput.metrics (scheduler-accurate TTFT/TPOT); falls back to wall-clock
(with a separate max_tokens=1 pass for TTFT) if metrics aren't populated.

Runs one warmup pass first (excludes compile / first-run), then --iters measured
iterations over the prompts for stable numbers.

Same engine config as run.py (TP=64, EP=64, 256 bucket, block_size=128, num_seqs=1).
"""
import json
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


def auto_sampling_dp(sampling_dp, tp, decode_batch):
    """--sampling-dp, or by default TP at TP 128 (LNC-1) when the decode batch is a multiple of TP, else 1. At TP 128
    the all-rank top-k gather of 128 x 256 candidates costs 1-1.5 ms per decode step; sampling_dp 128 removes it
    (sampling_dp 8 hangs at TP 128)."""
    if sampling_dp is not None:
        return sampling_dp
    return tp if tp == 128 and decode_batch % tp == 0 else 1


def _tpads(args):
    """The prefill T_pad buckets: --prefill-tpad-buckets (comma list, ascending) or the single --prefill-tpad."""
    if getattr(args, "prefill_tpad_buckets", None):
        return sorted(int(t) for t in args.prefill_tpad_buckets.split(","))
    return [args.prefill_tpad]


def build_llm(args):
    sdp = auto_sampling_dp(args.sampling_dp, args.tp, args.concurrency)
    additional_config = {
        "neuron_config": {
            "quantization": "bf16",
            "on_device_sampling_config": {
                **({"sampling_dp_degree": sdp} if sdp > 1 else {}),
                # greedy decoding only: the sampler takes the distributed argmax instead of top-k / top-p
                **({"all_greedy": True} if args.all_greedy else {}),
            },
            # --prefill-tpad-buckets: one compiled prefill bucket per T_pad; a batched prefill step takes the
            # smallest whose T_pad holds its longest prompt (NeuronScheduler._batched_prefill_bucket)
            "num_batched_tokens_buckets": [args.prefill_batch * t for t in _tpads(args)],
            "num_seqs_buckets": [args.num_seqs_bucket],
            "ep_degree": args.tp,
            "max_prefills_per_batch": args.prefill_batch,
            # 0: the decode graph does not gather the full logits for logprobs (an all-gather of [batch, vocab]
            # and its transpose on every step). vLLM's model default (20) would turn the gather on.
            "max_logprobs": args.max_logprobs,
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
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.prefill_batch * max(_tpads(args)),
        max_num_seqs=args.num_seqs_bucket,
        block_size=128,
        tensor_parallel_size=args.tp,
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


# ---- QWEN35_DEBUG_HOSTGAP=1 (DEBUG, trn3 decode 10-31): host-side timing of each decode step on worker ranks 0 and 127.
# Wraps the worker's model_runner.execute_model / _prepare_model_input / _run_forward_adapter / sample_tokens and the async
# output's get_output with perf_counter stamps (host only; the compiled graphs are unchanged). Analysis: decode steps of the
# last full pass (no new requests, one token per request), per phase median, and the start-to-start step interval.
_HG_RANKS = (0, 127)


def _hg_install(llm):
    if os.environ.get("QWEN35_DEBUG_HOSTGAP", "0") != "1":
        return

    def _inst(self):
        import time as _t

        import torch.distributed as dist
        r = dist.get_rank() if dist.is_initialized() else -1
        if r not in _HG_RANKS:
            return None
        mr = self.model_runner
        if getattr(mr, "_hg_ev", None) is not None:
            return r
        mr._hg_ev = []
        ev = mr._hg_ev
        import gc as _gc
        _gcs = {}

        def _gc_cb(phase, info):  # Python GC pauses on this worker
            if phase == "start":
                _gcs["t"] = _t.perf_counter()
            elif "t" in _gcs:
                ev.append(("gc", _gcs.pop("t"), _t.perf_counter(), [int(info.get("generation", -1))]))
        _gc.callbacks.append(_gc_cb)

        def wrap(obj, name, info=None):
            orig = getattr(obj, name)

            def w(*a, **k):
                t0 = _t.perf_counter()
                out = orig(*a, **k)
                t1 = _t.perf_counter()
                ev.append((name, t0, t1, info(*a, **k) if info else None))
                return out
            setattr(obj, name, w)

        def so_info(so, *a, **k):
            new = len(getattr(so, "scheduled_new_reqs", None) or [])
            ntok = int(getattr(so, "total_num_scheduled_tokens", -1) or -1)
            nreq = len(getattr(so, "num_scheduled_tokens", {}) or {})
            cr = getattr(so, "scheduled_cached_reqs", None)
            nb = getattr(cr, "new_block_ids", None) or []
            nblk = sum(1 for ids in nb if ids and any(len(g) for g in ids))  # requests that got a new KV block
            fin = len(getattr(so, "finished_req_ids", None) or [])
            return [new, ntok, nreq, nblk, fin]
        wrap(mr, "execute_model", so_info)
        for nm in ("_prepare_model_input", "_run_forward_adapter", "sample_tokens", "_dn_flush_deferred_handoff"):
            if hasattr(mr, nm):
                wrap(mr, nm)
        import vllm_neuron.vllm.worker.neuron_model_runner_v2 as m
        cls = getattr(m, "_AsyncNeuronModelRunnerOutput", None)
        if cls is not None and not getattr(cls, "_hg_wrapped", False):
            orig = cls.get_output

            def g(this):
                t0 = _t.perf_counter()
                out = orig(this)
                ev.append(("async_get_output", t0, _t.perf_counter(), None))
                return out
            cls.get_output = g
            cls._hg_wrapped = True
        return r

    ok = [x for x in llm.collective_rpc(_inst) if x is not None]
    print(f"HOSTGAP installed on ranks {ok}", flush=True)


def _hg_mark(llm, tag):
    if os.environ.get("QWEN35_DEBUG_HOSTGAP", "0") != "1":
        return

    def _m(self, tag=tag):
        import time as _t
        mr = self.model_runner
        if getattr(mr, "_hg_ev", None) is not None:
            mr._hg_ev.append(("mark:" + tag, _t.perf_counter(), _t.perf_counter(), None))
        return None
    llm.collective_rpc(_m)


def _hg_report(llm, last_tag):
    if os.environ.get("QWEN35_DEBUG_HOSTGAP", "0") != "1":
        return

    def _c(self):
        import torch.distributed as dist
        mr = self.model_runner
        ev = getattr(mr, "_hg_ev", None)
        if ev is None:
            return None
        return [dist.get_rank(), [list(e[:3]) + [e[3]] for e in ev]]
    res = [x for x in llm.collective_rpc(_c) if x is not None]
    raw = os.environ.get("QWEN35_DEBUG_HOSTGAP_RAW")  # every wrapped call of every pass, for offline pass-to-pass diffs
    if raw:
        for rank, ev in res:
            with open(f"{raw}.rank{rank}.json", "w") as fh:
                json.dump(ev, fh, default=str)
    import statistics as stt
    ttag = last_tag.replace("full", "ttft")
    for rank, ev in res:  # the TTFT pass (max_tokens=1): every wrapped call, ms from the pass's start mark
        try:
            a = next(i for i, e in enumerate(ev) if e[0] == f"mark:{ttag}:start")
            b = next(i for i, e in enumerate(ev) if e[0] == f"mark:{ttag}:end")
        except StopIteration:
            continue
        t0 = ev[a][1]
        rows = [(e[0], round(1e3 * (e[1] - t0), 2), round(1e3 * (e[2] - e[1]), 2), e[3]) for e in ev[a + 1:b]]
        print(f"HOSTGAP rank {rank} TTFT pass ({ttag}, {1e3 * (ev[b][1] - t0):.1f} ms between the marks): "
              f"(call, start ms, dur ms, info) {rows}", flush=True)
    for rank, ev in res:
        a = next(i for i, e in enumerate(ev) if e[0] == f"mark:{last_tag}:start")
        b = next(i for i, e in enumerate(ev) if e[0] == f"mark:{last_tag}:end")
        win = ev[a + 1:b]
        ex = [e for e in win if e[0] == "execute_model"]
        dec = [e for e in ex if e[3] and e[3][0] == 0 and e[3][1] == e[3][2] and e[3][2] > 0]
        print(f"HOSTGAP rank {rank}: {len(ex)} execute_model calls in the pass, {len(dec)} decode steps", flush=True)
        if len(dec) < 4:
            continue
        dec = dec[2:-1]  # steady state
        starts = [e[1] for e in dec]
        iv = [b2 - a2 for a2, b2 in zip(starts, starts[1:])]
        def med(x):
            return 1e3 * stt.median(x) if x else float("nan")
        rows = {"step interval (execute_model start to start)": iv, "execute_model": [e[2] - e[1] for e in dec]}
        t_lo, t_hi = dec[0][1], dec[-1][2]
        for nm in ("_prepare_model_input", "_run_forward_adapter", "sample_tokens", "async_get_output"):
            d = [e[2] - e[1] for e in win if e[0] == nm and t_lo <= e[1] <= t_hi]
            n_steps = len(dec)
            rows[f"{nm} (x{len(d)} in {n_steps} steps)"] = d
        for k, v in rows.items():
            print(f"  {k:58s} median {med(v):7.3f} ms  p90 {1e3 * sorted(v)[int(0.9 * (len(v) - 1))] if v else float('nan'):7.3f} ms", flush=True)
        dump = os.environ.get("QWEN35_DEBUG_HOSTGAP_DUMP")
        gcs = [e for e in win if e[0] == "gc"]
        steps = []
        for s0, s1 in zip(dec, dec[1:]):
            prep = [e[2] - e[1] for e in win if e[0] == "_prepare_model_input" and s0[1] <= e[1] < s0[2]]
            gc_ms = sum(min(e[2], s1[1]) - max(e[1], s0[1]) for e in gcs if e[2] > s0[1] and e[1] < s1[1])
            steps.append(dict(interval=s1[1] - s0[1], exec=s0[2] - s0[1], prep=prep[0] if prep else None,
                              new_blocks=s0[3][3], finished=s0[3][4], gc=gc_ms))
        if dump:
            with open(f"{dump}.rank{rank}.json", "w") as fh:
                json.dump(steps, fh)
        if steps:
            iv = sorted(x["interval"] for x in steps)
            thr = iv[int(0.8 * (len(iv) - 1))]
            slow = [x for x in steps if x["interval"] >= thr]
            fast = [x for x in steps if x["interval"] < thr]
            def avg(xs, k):
                v = [x[k] for x in xs if x[k] is not None]
                return sum(v) / len(v) if v else float("nan")
            print(f"  slow steps (interval >= p80 {1e3 * thr:.2f} ms): {len(slow)} of {len(steps)}; mean interval "
                  f"{1e3 * avg(slow, 'interval'):.2f} vs {1e3 * avg(fast, 'interval'):.2f} ms; exec {1e3 * avg(slow, 'exec'):.2f} vs "
                  f"{1e3 * avg(fast, 'exec'):.2f}; prep {1e3 * avg(slow, 'prep'):.2f} vs {1e3 * avg(fast, 'prep'):.2f}; requests "
                  f"with a new KV block {avg(slow, 'new_blocks'):.1f} vs {avg(fast, 'new_blocks'):.1f}; finished "
                  f"{avg(slow, 'finished'):.1f} vs {avg(fast, 'finished'):.1f}; GC ms {1e3 * avg(slow, 'gc'):.2f} vs "
                  f"{1e3 * avg(fast, 'gc'):.2f}", flush=True)
            print(f"  per-step (interval ms, new-block requests, GC ms): "
                  f"{[(round(1e3 * x['interval'], 1), x['new_blocks'], round(1e3 * x['gc'], 1)) for x in steps]}", flush=True)
        # host time per step outside the wrapped calls (worker side)
        busy = []
        for s0, s1 in zip(dec, dec[1:]):
            inside = sum(e[2] - e[1] for e in win if e[0] in ("execute_model", "sample_tokens", "async_get_output") and s0[1] <= e[1] < s1[1])
            busy.append((s1[1] - s0[1]) - inside)
        print(f"  {'worker time outside execute_model / sample_tokens / get_output':58s} median {med(busy):7.3f} ms", flush=True)


def run_batched(llm, args, sp, sp1, prompt_list):
    """Batched throughput: submit `--concurrency` prompts in one generate().

    Uniform wall-clock method (works at any batch size): a max_tokens=1 pass
    measures batch TTFT (prefill of all seqs + 1 token); a full pass measures
    E2E; TPOT and aggregate throughput are derived. Averaged over --iters.
    """
    conc = args.concurrency
    conc_prompts = [prompt_list[i % len(prompt_list)] for i in range(conc)]

    print(f"\n=== Perf warmup (discarded), batch={conc} ===", flush=True)
    _ = llm.generate(conc_prompts, sp, use_tqdm=False)
    print("=== Warmup done ===", flush=True)

    ttfts, tpots, e2es, aggs = [], [], [], []
    _hg_install(llm)
    for it in range(args.iters):
        _hg_mark(llm, f"ttft{it}:start")
        t0 = time.perf_counter()
        _ = llm.generate(conc_prompts, sp1, use_tqdm=False)     # batch TTFT (max_tokens=1)
        ttft = time.perf_counter() - t0
        _hg_mark(llm, f"ttft{it}:end")

        _hg_mark(llm, f"full{it}:start")
        t1 = time.perf_counter()
        outs = llm.generate(conc_prompts, sp, use_tqdm=False)   # full pass -> E2E
        e2e = time.perf_counter() - t1
        _hg_mark(llm, f"full{it}:end")

        total_out = sum(len(o.outputs[0].token_ids) for o in outs)
        n_out_max = max(len(o.outputs[0].token_ids) for o in outs)
        tpot = (e2e - ttft) / (n_out_max - 1) if n_out_max > 1 else float("nan")
        agg_tps = total_out / e2e if e2e > 0 else float("nan")
        decode_tps = conc / tpot if (tpot == tpot and tpot > 0) else float("nan")
        print(
            f"  iter{it} batch={conc}: TTFT={ttft*1000:.1f} ms | TPOT={tpot*1000:.1f} ms/tok "
            f"| E2E={e2e*1000:.1f} ms | agg throughput={agg_tps:.1f} tok/s "
            f"(decode {decode_tps:.1f} tok/s over {conc} seqs, {total_out} tok total)",
            flush=True,
        )
        # Decode-only TPOT from RequestOutput.metrics, next to the wall-clock TPOT above (which also absorbs any
        # prefill-time difference between the full pass and the max_tokens=1 pass): per request (last - first token)
        # / (n - 1), mean and p50, and the last-prefilled request's, whose decode runs after every prefill.
        per = []
        for o in outs:
            m = _metrics_ttft_tpot(o, len(o.outputs[0].token_ids))
            if m is not None and m[1] is not None:
                per.append((o.metrics.first_token_time, m[1]))
        if per:
            dts = sorted(t for _, t in per)
            print(f"  iter{it} decode-only TPOT (RequestOutput.metrics, {len(per)} reqs): "
                  f"mean={sum(dts) / len(dts) * 1000:.2f} p50={dts[len(dts) // 2] * 1000:.2f} "
                  f"last-prefilled={max(per)[1] * 1000:.2f} ms/tok", flush=True)
        else:
            print(f"  iter{it} decode-only TPOT: n/a (no RequestOutput.metrics)", flush=True)
        ttfts.append(ttft); tpots.append(tpot); e2es.append(e2e); aggs.append(agg_tps)
    try:
        _hg_report(llm, f"full{args.iters - 1}")
    except Exception as e:  # noqa: BLE001  (DEBUG report only; never lose the run's timing lines)
        print(f"HOSTGAP report failed: {e!r}", flush=True)

    if args.dump_tokens:
        rows = [
            {"idx": i, "prompt": o.prompt, "prompt_token_ids": list(o.prompt_token_ids),
             "token_ids": list(o.outputs[0].token_ids)}
            for i, o in enumerate(outs)
        ]
        with open(args.dump_tokens, "w") as f:
            json.dump({"max_tokens": args.max_tokens, "batch": conc, "rows": rows}, f)
        print(f"  wrote {len(rows)} rows of output token ids to {args.dump_tokens}", flush=True)

    valid_tpot = [t for t in tpots if t == t]  # drop NaN
    print(f"\n=== NEURON PERF SUMMARY (wallclock, batched) — batch={conc}, "
          f"{args.iters} iters, max_tokens={args.max_tokens} ===", flush=True)
    print(f"  mean TTFT (batch prefill) = {st.mean(ttfts)*1000:.1f} ms", flush=True)
    if valid_tpot:
        print(f"  mean TPOT = {st.mean(valid_tpot)*1000:.1f} ms/tok -> "
              f"{conc/st.mean(valid_tpot):.1f} tok/s decode (batch)", flush=True)
    print(f"  mean E2E  = {st.mean(e2es)*1000:.1f} ms", flush=True)
    print(f"  mean aggregate throughput = {st.mean(aggs):.1f} tok/s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-checkpoint", type=str, default="Qwen/Qwen3.5-397B-A17B")
    parser.add_argument("--num-layers", type=int, default=None,
                        help="Override num_hidden_layers (for faster compilation during bring-up)")
    parser.add_argument("--max-tokens", type=int, default=64, help="Output tokens per request")
    parser.add_argument("--iters", type=int, default=3, help="Measured iterations over the prompt set")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Batch size: submit this many prompts in one generate() (decode batch). "
                             "1 = per-request latency mode; >1 = batched throughput mode "
                             "(requires max_num_seqs>=concurrency and the matching num_seqs bucket).")
    parser.add_argument("--tp", type=int, default=64,
                        help="Tensor-parallel and expert-parallel degree. 64 at LNC-2 on trn2.48xlarge; 128 at "
                             "LNC-1 (set NEURON_LOGICAL_NC_CONFIG=1).")
    parser.add_argument("--num-prompts", type=int, default=None,
                        help="How many built-in prompts to use, cycled to fill --concurrency (default: all).")
    parser.add_argument("--ignore-eos", action="store_true",
                        help="Generate --max-tokens tokens for every prompt (no early stop at EOS), so the decode "
                             "batch stays full for every step.")
    parser.add_argument("--prompts-file", type=str, default=None,
                        help="JSON list of prompts to use instead of the built-in prompts (cycled to fill "
                             "--concurrency).")
    parser.add_argument("--dump-tokens", type=str, default=None,
                        help="Write the output token ids of the last batched pass to this JSON file.")
    parser.add_argument("--prefill-batch", type=int, default=1,
                        help="Prompts prefilled together in one step (batched prefill). Must divide "
                             "--concurrency. The default 1 prefills one sequence at a time.")
    parser.add_argument("--sampling-dp", type=int, default=None,
                        help="Sampling data-parallel degree (on_device_sampling_config.sampling_dp_degree). With N > 1, an "
                             "all-to-all gives each rank batch/N rows over N vocab shards, so the top-k gather "
                             "spans TP/N ranks. 1 keeps the all-rank gather. Default: TP at TP 128 (LNC-1) when "
                             "the decode batch is a multiple of TP, else 1.")
    parser.add_argument("--prefill-tpad-buckets", type=str, default=None,
                        help="Comma list of prefill T_pad buckets (e.g. 32,64); each compiles a prefill graph of "
                             "prefill_batch * T_pad tokens, and a step takes the smallest that holds its longest "
                             "prompt. Overrides --prefill-tpad for the buckets (max_num_batched_tokens = the largest).")
    parser.add_argument("--prefill-tpad", type=int, default=256,
                        help="Per-row prefill length T_pad. Every prompt must fit in T_pad. The prefill "
                             "bucket is prefill_batch * T_pad. The default 256 equals max_model_len.")
    parser.add_argument("--num-seqs-bucket", type=int, default=None,
                        help="Decode batch bucket (num_seqs_buckets=[N], max_num_seqs=N), at least --concurrency; "
                             "the decode batch is padded to it. Default: --concurrency. The LNC-1 decode layer "
                             "kernels need at least 2 rows per attention row group (8 at 4 groups), so a padded "
                             "bucket of 8 runs them for 1-4 requests.")
    parser.add_argument("--max-model-len", type=int, default=256,
                        help="max_model_len (prompt + output tokens). The default 256 fits the short prompt sets; "
                             "production-length prompts need a larger one (and --prefill-tpad up to it).")
    parser.add_argument("--all-greedy", action="store_true",
                        help="Compile the on-device sampler for greedy decoding only (on_device_sampling_config "
                             "all_greedy: a distributed argmax, no top-k / top-p). Every request here is greedy.")
    parser.add_argument("--max-logprobs", type=int, default=0,
                        help="neuron_config.max_logprobs. The default 0 compiles the graphs without the full-logits "
                             "gather (the requests here ask for no logprobs); N > 0 or -1 keeps it.")
    args = parser.parse_args()
    if args.num_seqs_bucket is None:
        args.num_seqs_bucket = args.concurrency
    if args.num_seqs_bucket < args.concurrency:
        raise ValueError(f"--num-seqs-bucket ({args.num_seqs_bucket}) must be >= --concurrency ({args.concurrency}).")
    if args.prefill_batch < 1 or args.concurrency % args.prefill_batch:
        raise ValueError(f"--prefill-batch ({args.prefill_batch}) must be >= 1 and divide "
                         f"--concurrency ({args.concurrency}).")
    if not 0 < args.prefill_tpad <= args.max_model_len:
        raise ValueError(f"--prefill-tpad ({args.prefill_tpad}) must be in 1..{args.max_model_len} (max_model_len).")

    llm = build_llm(args)
    sp = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, top_p=1.0, ignore_eos=args.ignore_eos)
    sp1 = SamplingParams(max_tokens=1, temperature=0.0, top_p=1.0)

    # Prompts to run (chosen via --num-prompts from the built-ins); cycled to fill
    # --concurrency in batched mode.
    base_prompts = PROMPTS
    if args.prompts_file:
        with open(args.prompts_file) as f:
            base_prompts = json.load(f)
    prompt_list = (
        base_prompts if args.num_prompts is None
        else [base_prompts[i % len(base_prompts)] for i in range(args.num_prompts)]
    )

    # Batched throughput mode (--concurrency > 1).
    if args.concurrency > 1:
        run_batched(llm, args, sp, sp1, prompt_list)
        return

    # ---- per-request (batch 1) latency mode ----
    # ---- Warmup (compile / first-run; discarded) ----
    print("\n=== Perf warmup (discarded) ===", flush=True)
    _ = llm.generate(prompt_list, sp)
    print("=== Warmup done ===", flush=True)

    rows = []
    metric_src = None
    for it in range(args.iters):
        for idx, p in enumerate(prompt_list):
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
