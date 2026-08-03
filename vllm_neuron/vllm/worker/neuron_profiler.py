# SPDX-License-Identifier: Apache-2.0
"""
NeuronProfiler - Neuron runtime profiling via vLLM's profiler interface.

Hooks into vLLM's /start_profile and /stop_profile endpoints to toggle
Neuron runtime (NRT) profiling on and off at runtime.

Usage:
    Start the server with:
        vllm serve <model> \
          --profiler-config '{"profiler": "cuda"}' \
          --additional-config '{"neuron_profiler": {"output_dir": "/tmp/nrt_profile"}}'

    Then toggle at runtime:
        curl -X POST http://localhost:8000/start_profile
        curl -X POST http://localhost:8000/stop_profile

    Traces (NTFF files) will be saved to the configured output directory.
"""

import os
from typing import Any, Callable

import torch
from vllm.config import ProfilerConfig
from vllm.profiler.wrapper import WorkerProfiler

from vllm_neuron import envs
import libtorch_neuronx_lite.envs as libtorch_envs

import logging

logger = logging.getLogger(__name__)

_DEFAULT_ACTIVITIES = ["device_profile", "system_profile"]


class NeuronProfilerConfig:
    """Parsed neuron_profiler configuration from --additional-config."""

    def __init__(self, config_dict: dict[str, Any] | None = None) -> None:
        config_dict = config_dict or {}
        self.activities: list[str] = config_dict.get("activities", _DEFAULT_ACTIVITIES)
        self.neuron_cores: list[int] | None = config_dict.get("neuron_cores", None)
        self.output_dir: str = config_dict.get(
            "output_dir", os.path.join(".", "neuron_profiles")
        )
        self.sys_trace_max_events_per_nc: int | None = config_dict.get(
            "sys_trace_max_events_per_nc", None
        )


class NeuronProfiler(WorkerProfiler):
    """Wraps NRT inspect APIs via torch.classes.neuron.Runtime bindings.

    On the Neuron platform, the ``"cuda"`` profiler kind is reinterpreted
    to use Neuron profiling instead of CUDA profiler APIs.

    Args:
        profiler_config: vLLM profiler configuration.
        neuron_profiler_config: Parsed Neuron-specific profiling configuration.
    """

    def __init__(
        self,
        profiler_config: ProfilerConfig,
        neuron_profiler_config: NeuronProfilerConfig,
    ) -> None:
        if envs.VLLM_NEURON_CPU_MODE:
            raise RuntimeError("Neuron profiling is not available in CPU mode.")
        super().__init__(profiler_config)
        self._neuron_profiler_config = neuron_profiler_config
        self._profiling = False

    def _start(self) -> None:
        # NRT inspect APIs copy NEFFs from the cache to the profiler output
        # to make the NEFFs available to Neuron explorer.
        neff_cache_dir = libtorch_envs.get_neff_cache_dir(
            backend=envs.get_compile_backend_name()
        )

        runtime = torch.classes.neuron.Runtime()
        # neuron_cores is not passed here — per-rank gating in NeuronWorker
        # ensures only the configured ranks invoke profiling. Each worker
        # has a single visible NeuronCore, so we profile all visible cores
        # (i.e., the one core this worker owns).
        runtime.start_profiling(
            self._neuron_profiler_config.output_dir,
            self._neuron_profiler_config.activities,
            None,
            self._neuron_profiler_config.sys_trace_max_events_per_nc,
            neff_cache_dir,
        )
        logger.info(
            "Neuron profiling started. Output dir: %s",
            self._neuron_profiler_config.output_dir,
        )
        self._profiling = True

    def _stop(self) -> None:
        if not self._profiling:
            return
        os.makedirs(self._neuron_profiler_config.output_dir, exist_ok=True)

        runtime = torch.classes.neuron.Runtime()
        runtime.stop_profiling()
        logger.info(
            "Neuron profiling stopped. Traces saved to: %s",
            self._neuron_profiler_config.output_dir,
        )
        self._profiling = False


class CompositeProfiler(WorkerProfiler):
    """Run several ``WorkerProfiler``s together under one start/stop/step.

    Used to profile the Neuron device (``NeuronProfiler``, NRT inspect) and the
    CPU-side torch profiler (``TorchProfilerWrapper``) simultaneously from a
    single ``/start_profile`` -> ``/stop_profile`` toggle.

    Each child keeps its own delay / max-iteration / schedule behaviour; this
    wrapper only fans out the public calls the worker makes. ``stop``/``shutdown``
    run in reverse order so the outer (device) profiler stops last.
    """

    def __init__(
        self,
        profiler_config: ProfilerConfig,
        profilers: list[WorkerProfiler],
    ) -> None:
        super().__init__(profiler_config)
        self._profilers = list(profilers)

    # Unused: we override the public methods below so each child runs through
    # its own public API (and thus its own delay/schedule logic). The abstract
    # hooks must still be defined to satisfy WorkerProfiler(ABC).
    def _start(self) -> None:  # pragma: no cover
        pass

    def _stop(self) -> None:  # pragma: no cover
        pass

    def start(self) -> None:
        for p in self._profilers:
            p.start()

    def step(self) -> None:
        for p in self._profilers:
            p.step()

    def stop(self) -> None:
        # Forward order: the device (NRT) profiler stops and finalizes its
        # per-run output directory BEFORE the torch profiler's on_trace_ready
        # writes trace.json into that same directory.
        for p in self._profilers:
            p.stop()

    def shutdown(self) -> None:
        for p in self._profilers:
            p.shutdown()


def make_neuron_run_trace_handler(nrt_output_dir: str) -> Callable:
    """Return a torch-profiler ``on_trace_ready`` that writes the chrome trace
    as ``trace.json`` inside the NRT per-run directory.

    The NRT inspect runtime writes device/system artifacts to
    ``<nrt_output_dir>/i-<instance>_pid_<pid>/<timestamp>/``. This handler
    locates that directory (same worker process, so same pid) and exports the
    torch CPU (Kineto) trace there as ``trace.json`` so the framework trace sits
    beside the device ``.ntff`` -- matching the documented Neuron profile layout.

    Requires the Neuron profiler to have stopped first (see CompositeProfiler.stop).
    """
    import glob

    def _handler(prof: Any) -> None:
        pid = os.getpid()
        runs = sorted(
            (
                p
                for p in glob.glob(os.path.join(nrt_output_dir, f"*_pid_{pid}", "*"))
                if os.path.isdir(p)
            ),
            key=os.path.getmtime,
        )
        target_dir = runs[-1] if runs else nrt_output_dir
        os.makedirs(target_dir, exist_ok=True)
        out = os.path.join(target_dir, "trace.json")
        prof.export_chrome_trace(out)
        logger.info("Torch framework trace written to: %s", out)

    return _handler
