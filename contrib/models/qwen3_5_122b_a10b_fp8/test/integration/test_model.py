# SPDX-License-Identifier: Apache-2.0
"""Accuracy test for the Qwen3.5-122B-A10B scene-1 contrib model on a running server.

Start a replica first (``scripts/serve_fp8dr4x.sh 0``). The test sends teacher-forced prefixes of a text corpus to the
server (``/v1/completions``, one greedy token each) and compares each token with the HF BF16 top-1 prediction for the
same prefix. A difference at a position where the HF top-1/top-2 logprob margin is at most 0.375 is a near-tie, which
bf16 rounding can flip. The test asserts that the agreement is at least 0.95 and that at most 1 % of the positions
differ outside the near-ties.

Inputs (``scripts/tf_text_server.py`` describes the format):
    QWEN35_TF_CORPUS   corpus JSON (token ids and scored positions)
    QWEN35_TF_REF      HF BF16 reference JSON (top-1 id and margin per position)
    QWEN35_PORT        server port (8000)

    pytest contrib/models/qwen3_5_122b_a10b_fp8/test/integration/test_model.py -v -s
"""

import concurrent.futures as cf
import importlib.util
import json
import os
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
_spec = importlib.util.spec_from_file_location("tf_text_server", _SCRIPTS / "tf_text_server.py")
tf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tf)

CORPUS = os.environ.get("QWEN35_TF_CORPUS")
REF = os.environ.get("QWEN35_TF_REF")
PORT = int(os.environ.get("QWEN35_PORT", "8000"))
MODEL = os.environ.get("QWEN35_SERVED_MODEL", "Qwen/Qwen3.5-122B-A10B")
TIE = 0.375


@pytest.mark.skipif(not (CORPUS and REF), reason="set QWEN35_TF_CORPUS and QWEN35_TF_REF")
def test_teacher_forced_top1():
    corpus = json.load(open(CORPUS))
    ref = {r["name"]: r for r in json.load(open(REF))}
    total = agree = far = 0
    with cf.ThreadPoolExecutor(32) as ex:
        for c in corpus:
            h = ref[c["name"]]
            ks = [str(k) for k in c["positions"]]
            preds = list(ex.map(lambda k: tf.next_token(PORT, MODEL, c["ids"][: int(k)]), ks))
            miss = [k for k, p in zip(ks, preds) if p != h["pred"][k]]
            total += len(ks)
            agree += len(ks) - len(miss)
            far += sum(h["margin"][k] > TIE for k in miss)
    print(f"top-1 agreement {agree}/{total} = {agree / total:.4f}; differences outside near-ties {far}")
    assert agree / total >= 0.95
    assert far <= 0.01 * total
