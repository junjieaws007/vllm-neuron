# SPDX-License-Identifier: Apache-2.0
"""Garbage-collector policy of the worker processes (``VLLM_NEURON_WORKER_GC_POLICY``, off by default).

A decode step starts on the device only when the last of the 128 ranks has submitted it. A full collection on ONE
rank (S24 B4: 520-740 ms, on a different rank each time) makes the other 127 ranks wait, so every such pause is a
slow step for the whole node. (Qwen3.5-397B trn2, 2026-11-12: a 929.6 ms gen-2 collection on rank 127 inside a prefill
step stalled all 128 ranks; PerfPrime vllm-neuron-one-worker-gen2-gc-stalls-all-ranks-trn2.) Upstream vLLM's GPU worker
freezes its heap after the warm-up (vllm.utils.gc_utils.freeze_gc_heap); the Neuron worker did not. This module sets the
policy in the workers, after the warm-up (ported from the GLM-5.2 branch, 2c99fac537):

- ``freeze``: collect once and ``gc.freeze()`` the warm heap (also ``VLLM_NEURON_WORKER_GC_FREEZE=1``). A later
  collection walks only the objects created while serving.
- ``raise``: ``freeze``, then thresholds ``(VLLM_NEURON_WORKER_GC_THRESHOLD, 50, 1000)`` (default 100000): rare
  full collections.
- ``threshold``: the thresholds of ``raise`` only, without its collect and ``gc.freeze()`` (the warm heap stays in the
  collected generations). It separates the cost of the freeze from the effect of the thresholds (trn2 d2-363: ``freeze``
  alone removed the long pauses but cost TPOT +3.4 / +4.6 ms).
- ``disable``: ``freeze``, then ``gc.disable()``. Reference counting still frees acyclic objects; cycles stay.
- ``sync:<N>``: ``disable``, and every N worker steps every rank runs ``gc.collect()`` and ``gc.freeze()`` at the
  same step index (one execute_model call is one step on every rank). One step pays the collection for all ranks,
  after the step is submitted, so it overlaps the device work of that step.

``VLLM_NEURON_WORKER_GC_LOG_S=<s>`` logs one line per rank every s seconds: RSS, the GC counts and collections, the
frozen objects, and the GC pauses (count and longest) since the last line.

The module needs only the standard library.
"""

from __future__ import annotations

import gc
import logging
import os
import time

logger = logging.getLogger(__name__)

POLICY_ENV = "VLLM_NEURON_WORKER_GC_POLICY"
THRESHOLD_ENV = "VLLM_NEURON_WORKER_GC_THRESHOLD"
LOG_ENV = "VLLM_NEURON_WORKER_GC_LOG_S"
#: The older switch name (GLM branches); ``1`` means ``freeze`` when the policy is unset.
FREEZE_ENV = "VLLM_NEURON_WORKER_GC_FREEZE"
DEFAULT_THRESHOLD = 100_000
MODES = ("freeze", "raise", "threshold", "disable", "sync")
#: A pause at least this long counts as long in the log line.
LONG_PAUSE_MS = 100.0


def parse_policy(text: str | None) -> tuple[str, int]:
    """Return ``(mode, every)``: mode "" (off) or one of `MODES`; every > 0 for ``sync``.

    Raises:
        ValueError: If the value is not a mode, or ``sync`` has no positive step count.

    Example:
        >>> parse_policy(""), parse_policy("raise"), parse_policy("sync:500")
        (('', 0), ('raise', 0), ('sync', 500))
    """
    value = (text or "").strip().lower()
    if value in ("", "0", "off"):
        return "", 0
    mode, _, arg = value.partition(":")
    if mode == "sync":
        try:
            every = int(arg)
        except ValueError:
            every = 0
        if every <= 0:
            raise ValueError(
                f"{POLICY_ENV}={text!r}: sync needs a step count, e.g. sync:500."
            )
        return "sync", every
    if mode in MODES and not arg:
        return mode, 0
    raise ValueError(
        f"{POLICY_ENV}={text!r} is not a policy. Use freeze, raise, threshold, disable or sync:<steps>, "
        "or leave it unset."
    )


def policy_from_env(environ=None) -> tuple[str, int]:
    """The policy of this process: `POLICY_ENV`, else ``freeze`` when `FREEZE_ENV` is on, else off.

    Example:
        >>> policy_from_env({FREEZE_ENV: "1"})
        ('freeze', 0)
    """
    environ = os.environ if environ is None else environ
    mode, every = parse_policy(environ.get(POLICY_ENV))
    if not mode and environ.get(FREEZE_ENV, "").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    ):
        return "freeze", 0
    return mode, every


def _threshold(environ) -> int:
    try:
        value = int(environ.get(THRESHOLD_ENV, "") or DEFAULT_THRESHOLD)
    except ValueError:
        return DEFAULT_THRESHOLD
    return value if value > 0 else DEFAULT_THRESHOLD


def _rss_mb() -> float:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (OSError, ValueError, IndexError):
        return -1.0


class WorkerGc:
    """The policy of one worker process. `after_warmup` once, then `on_step` after each execute_model call.

    Args:
        rank: The worker's rank (for the log lines).
        environ: The environment to read (tests).
    """

    def __init__(self, rank: int = 0, environ=None) -> None:
        environ = os.environ if environ is None else environ
        self.rank = rank
        self.mode, self.every = policy_from_env(environ)
        self.threshold = _threshold(environ)
        try:
            self.log_s = float(environ.get(LOG_ENV, "") or 0)
        except ValueError:
            self.log_s = 0.0
        self.steps = 0
        self.sync_collects = 0
        self.sync_ms_max = 0.0
        self._t_log = time.monotonic()
        self._pauses: list[float] = []
        self._t_start: float | None = None
        self._applied = False

    @property
    def active(self) -> bool:
        """Whether this process applies a policy or logs."""
        return bool(self.mode) or self.log_s > 0

    def after_warmup(self) -> None:
        """Apply the policy (once). Call it at the end of the warm-up."""
        if self._applied:
            return
        self._applied = True
        if self.mode:
            self._apply_policy()
        # The pause log starts after the warm-up's own collect + freeze: a one-time cost, not a serving pause (it showed
        # as a >= 50 ms pause on every rank, trn2 d2-363).
        if self.log_s > 0 and self._on_gc not in gc.callbacks:
            gc.callbacks.append(self._on_gc)

    def _apply_policy(self) -> None:
        if self.mode != "threshold":
            gc.collect()
            gc.freeze()
            # The start check of the freeze (the GLM branches' line).
            logger.info(
                "Neuron: worker GC heap frozen (%d objects permanent)",
                gc.get_freeze_count(),
            )
        if self.mode in ("raise", "threshold"):
            gc.set_threshold(self.threshold, 50, 1000)
        elif self.mode in ("disable", "sync"):
            gc.disable()
        logger.info(
            "Neuron: worker GC policy %s%s on rank %d (enabled=%s, thresholds=%s, %d objects frozen)",
            self.mode,
            f":{self.every}" if self.mode == "sync" else "",
            self.rank,
            gc.isenabled(),
            gc.get_threshold(),
            gc.get_freeze_count(),
        )

    def on_step(self) -> None:
        """Count one worker step: run the synchronized collection on its step, and the log line on its time."""
        self.steps += 1
        if self.mode == "sync" and self.steps % self.every == 0:
            t0 = time.perf_counter()
            gc.collect()
            gc.freeze()
            ms = (time.perf_counter() - t0) * 1000
            self.sync_collects += 1
            self.sync_ms_max = max(self.sync_ms_max, ms)
        if self.log_s > 0 and time.monotonic() - self._t_log >= self.log_s:
            self._log()

    def _on_gc(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._t_start = time.perf_counter()
        elif phase == "stop" and self._t_start is not None:
            self._pauses.append((time.perf_counter() - self._t_start) * 1000)
            self._t_start = None

    def _log(self) -> None:
        self._t_log = time.monotonic()
        pauses, self._pauses = self._pauses, []
        stats = gc.get_stats()
        logger.info(
            "Neuron: worker GC rank %d step %d: rss %.0f MiB, counts %s, collections %s, frozen %d, enabled %s; "
            "pauses %d (>= %.0f ms: %d, max %.1f ms); sync collects %d (max %.1f ms)",
            self.rank,
            self.steps,
            _rss_mb(),
            gc.get_count(),
            [s.get("collections", 0) for s in stats],
            gc.get_freeze_count(),
            gc.isenabled(),
            len(pauses),
            LONG_PAUSE_MS,
            sum(p >= LONG_PAUSE_MS for p in pauses),
            max(pauses, default=0.0),
            self.sync_collects,
            self.sync_ms_max,
        )


_WORKER_GC: WorkerGc | None = None


def get(rank: int = 0) -> WorkerGc:
    """The process's `WorkerGc`, built on first use.

    Example:
        >>> get(0).active  # doctest: +SKIP
        False
    """
    global _WORKER_GC
    if _WORKER_GC is None:
        _WORKER_GC = WorkerGc(rank)
    return _WORKER_GC
