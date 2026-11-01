# SPDX-License-Identifier: Apache-2.0
"""Batched prefill (max_prefills_per_batch > 1) takes the smallest compiled num_batched_tokens bucket whose T_pad
(bucket // max_prefills_per_batch) holds the step's longest prefill row, else the largest bucket: with buckets
[4096, 8192] at 128 prefills per step, short prompts (<= 32 tokens) run at T_pad 32 instead of 64; one bucket keeps
the previous behavior.

Run:
    pytest test/vllm_neuron/vllm/core/test_batched_prefill_bucket.py -v
"""
import types

import pytest

from vllm_neuron.vllm.core.scheduler import NeuronScheduler


def _sched(buckets, B):
    return types.SimpleNamespace(num_batched_tokens_buckets=list(buckets), max_prefills_per_batch=B)


@pytest.mark.parametrize("longest, want", [(1, 4096), (17, 4096), (32, 4096), (33, 8192), (64, 8192), (65, 8192)])
def test_smallest_fitting_bucket(longest, want):
    assert NeuronScheduler._batched_prefill_bucket(_sched([4096, 8192], 128), longest) == want


def test_one_bucket_unchanged():
    for longest in (1, 2048, 5000):
        assert NeuronScheduler._batched_prefill_bucket(_sched([16384], 8), longest) == 16384


def test_buckets_not_divisible_by_B_skipped():
    assert NeuronScheduler._batched_prefill_bucket(_sched([1000, 4096, 8192], 128), 5) == 4096
