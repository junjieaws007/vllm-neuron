# SPDX-License-Identifier: Apache-2.0
"""Run the vision encoder before the wait for the previous step (scene 1, QWEN35_EARLY_ENCODER=1).

During a prefill burst every step changes the batch, so NeuronModelRunner.execute_model first materializes the
previous step's sampled tokens (it blocks until that LM execution ends) and only then packs the vision inputs, copies
them to the device and starts the encoder: ~26 ms of host work per video while the device idles. The encoder inputs
depend only on this step's scheduler output and the encoder cache, not on the previous step's tokens, so this patch
runs _execute_mm_encoder at the start of execute_model:
  - the free list of this step is applied first (idempotent: the later _update_states free finds nothing);
  - new requests are looked up in their NewRequestData (self.requests holds them only after _update_states);
  - the encoder output is in the cache, so the regular _execute_mm_encoder call later finds every item cached.
The device runs executions in submission order, so the previous LM step reads freed encoder blocks before this
encoder overwrites them, and this encoder writes before the next LM step reads them. Host code only (no graph change).
"""
import collections
from types import SimpleNamespace

from vllm_neuron.vllm.worker import neuron_model_runner as nmr

_R = nmr.NeuronModelRunner
_ORIG_EXECUTE = _R.execute_model
try:
    from vllm.profiler.utils import record_function_or_nullcontext as _rf
except Exception:  # noqa: BLE001
    _rf = getattr(nmr, "record_function_or_nullcontext")


def _eligible(self, so) -> bool:
    return bool(
        so.scheduled_encoder_inputs
        and self.encoder_neuron_config is not None
        and self.use_async_scheduling
        and self.async_execution_buffer
        and not getattr(self, "mm_encoder_only", False)
        and not (hasattr(self, "_is_ec_consumer") and self._is_ec_consumer())
    )


def execute_model(self, scheduler_output, kv_caches=None):
    if _eligible(self, scheduler_output):
        with _rf("early_encoder: execute_mm_encoder"):
            evicted = 0
            for mm_hash in scheduler_output.free_encoder_mm_hashes:
                evicted += self.encoder_cache.free(mm_hash)
            if evicted:
                nmr.DEVICE_ENCODER_CACHE_EVICTIONS.inc(evicted)
            new = {r.req_id: SimpleNamespace(mm_features=r.mm_features) for r in scheduler_output.scheduled_new_reqs}
            saved = self.requests
            self.requests = collections.ChainMap(saved, new)
            try:
                self._execute_mm_encoder(scheduler_output)
            finally:
                self.requests = saved
    return _ORIG_EXECUTE(self, scheduler_output, kv_caches)


_R.execute_model = execute_model
