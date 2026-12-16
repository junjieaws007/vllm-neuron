"""Teacher-forced top-1 agreement of a running server against an HF reference.

For each corpus sequence and each scored position k, the server gets the token ids ids[:k] (/v1/completions,
max_tokens 1, greedy) and its token is compared with the HF top-1 prediction for the same prefix. A difference is a
near-tie when the HF top-1/top-2 logprob margin is at most --tie (default 0.375).

Corpus and reference format (lists of {"name", "ids", "positions"} and {"name", "pred": {k: id}, "margin": {k: m}}):
make them on CPU with HF BF16 (one forward per sequence; the prediction for ids[:k] is the logits row k - 1).

Usage: python tf_text_server.py --corpus tf_corpus.json --hf tf_hf.json [--port 8000] [--conc 32] [--out res.json]
"""
import argparse
import concurrent.futures as cf
import json
import urllib.request


def next_token(port: int, model: str, ids: list[int]) -> int:
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0, "return_token_ids": True}
    req = urllib.request.Request(f"http://localhost:{port}/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    return int(out["choices"][0]["token_ids"][0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="Qwen/Qwen3.5-122B-A10B")
    ap.add_argument("--conc", type=int, default=32)
    ap.add_argument("--tie", type=float, default=0.375)
    ap.add_argument("--out")
    a = ap.parse_args()
    corpus = json.load(open(a.corpus))
    ref = {r["name"]: r for r in json.load(open(a.hf))}
    tot = agree = ties = 0
    res = []
    with cf.ThreadPoolExecutor(a.conc) as ex:
        for c in corpus:
            h = ref[c["name"]]
            ks = [str(k) for k in c["positions"]]
            preds = list(ex.map(lambda k: next_token(a.port, a.model, c["ids"][: int(k)]), ks))
            miss = [(int(k), round(h["margin"][k], 3)) for k, p in zip(ks, preds) if p != h["pred"][k]]
            n = len(ks) - len(miss)
            near = sum(m <= a.tie for _, m in miss)
            print(f"{c['name']:8s} {n}/{len(ks)} = {n / len(ks):.4f}  near-ties {near}/{len(miss)}  "
                  f"mismatches (pos, HF margin): {miss[:10]}", flush=True)
            tot += len(ks)
            agree += n
            ties += near
            res.append({"name": c["name"], "pred": dict(zip(ks, preds))})
    print(f"TOTAL top-1 agreement {agree}/{tot} = {agree / tot:.4f}; differences {tot - agree}, "
          f"near-ties {ties} (HF margin <= {a.tie})")
    if a.out:
        json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
