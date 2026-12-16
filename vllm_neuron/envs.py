# SPDX-License-Identifier: Apache-2.0
"""
vLLM Neuron Environment Variables Configuration

This module provides centralized environment variable management for vLLM Neuron

All environment variables are:
- Lazily evaluated when accessed
- Type-safe with proper validation
- Prefixed with VLLM_NEURON_ for namespace isolation
"""

import functools
import glob
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Optional

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    # Core System Variables
    VLLM_NEURON_CPU_MODE: bool = False
    VLLM_NEURON_CPU_COMPILE: bool = False
    VLLM_NEURON_LOG_LEVEL: str = "INFO"
    VLLM_NEURON_DEBUG_MODE: bool = False
    # Experimental: allow MoE / expert parallelism with data_parallel_size > 1
    # on the V2 runner. Single-phase traffic only: mixed prefill/decode phases
    # across the EP-spanning DP group raise at runtime (no cross-rank phase
    # coordination). The production posture is disaggregated inference, whose
    # decode fleet is phase-homogeneous by construction -- this gate is how a
    # DI decode fleet (or a single-phase test) opts in.
    VLLM_NEURON_ALLOW_V2_WIDE_EP: bool = False
    VLLM_NEURON_BARRIER_TIMEOUT: int = 3600
    VLLM_NEURON_DISABLE_PARALLEL_TRACE: bool = False
    # Select a guard filter for torch.compile. See
    # get_precompile_guard_filter_fn(). "" keeps every guard.
    VLLM_NEURON_PRECOMPILE_GUARD_FILTER: str = ""
    # Number of spawn worker processes for the EPD Router's HF preprocessing pool.
    VLLM_NEURON_EPD_PREPROC_WORKERS: int = 8
    VLLM_NEURON_EPD_PREPROC_WORKER_THREADS: int = 4
    VLLM_NEURON_EPD_SHM_BUFFER_BYTES: int = 8 * 1024 * 1024 * 1024
    # TODO: Remove VLLM_NEURON_SWITCH_CC and derive topology from instance type.
    VLLM_NEURON_SWITCH_CC: bool = False
    VLLM_NEURON_MIN_KV_BUDGET_GIB: float = 1.0
    VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION: float = 0.30
    VLLM_NEURON_RESERVED_HEADROOM_GIB: float | None = None
    VLLM_NEURON_WORKER_TERMINATION_TIMEOUT: int = 5
    VLLM_NEURON_NIXL_PROGRESS_THREAD_DELAY_US: int = 0
    # Build the NIXL agent with reader-writer thread sync. On by default; 0 keeps NIXL's NONE.
    VLLM_NEURON_NIXL_THREAD_SYNC_RW: bool = True
    VLLM_NEURON_BATCH_QUEUE_DEPTH: int = 0
    # Bound the vLLM shm_broadcast reader spin. On by default, because an unbounded
    # spin holds one core per reader. Set it to 0 to keep upstream's timing.
    VLLM_NEURON_SHM_READER_SPIN_PATCH: bool = True
    # sys.setswitchinterval for a worker process. 0 keeps CPython's default.
    VLLM_NEURON_GIL_SWITCH_INTERVAL_S: float = 0.0
    # Offset added to the MPExecutor collective and root-comm base ports.
    # `make test` sets a different offset per concurrent build-time pass so the
    # passes do not collide on a rendezvous port. Default 0 keeps the production
    # ports.
    VLLM_NEURON_MPEXECUTOR_PORT_OFFSET: int = 0
    VLLM_NEURON_DISABLE_NKI_KERNELS: bool = False
    # Give each internal-DP API worker its own SO_REUSEPORT listener so the kernel
    # spreads client connections evenly. ON by default; set "0" for the shared socket.
    VLLM_NEURON_API_SERVER_REUSEPORT: bool = True
    # The fused GPT-OSS tail has ONE flag, and it defaults ON. Its entry in
    # environment_variables below carries the default and the parsing.
    VLLM_NEURON_GPT_OSS_TAIL_KERNEL: bool = True
    # GPT-OSS decode giga-kernel fusions. Each one is OFF by default, because each
    # one removes a host computation and needs its own accuracy gate.
    VLLM_NEURON_MEGA_FUSE_EMBED: bool = False
    VLLM_NEURON_MEGA_FUSE_EMBED_HIDDEN: bool = False
    VLLM_NEURON_MEGA_FUSE_ROPE: bool = False
    VLLM_NEURON_QWEN3_INTREE_MLP: bool = True
    VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC: bool = True
    VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC_DENSE: bool = False
    VLLM_NEURON_BACKEND_QWEN35_MOE_CTE_HYBRID: bool = True
    VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR: bool = True
    VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_KERNEL: bool = True
    VLLM_NEURON_BACKEND_QWEN35_ATTN_ROW_GROUPS: bool = True
    VLLM_NEURON_BACKEND_QWEN35_BF16_MOE_BLOCK: bool = True
    VLLM_NEURON_BACKEND_QWEN35_ASYNC_REORDER: bool = False
    VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV: bool = False
    VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV_UNPINNED: bool = False
    VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS: bool = False
    VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_V3: bool = False
    VLLM_NEURON_BACKEND_QWEN35_DN_LAYER_KERNEL: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_ATTN_LAYER_KERNEL: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_GK_STACKS: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_GK: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_GK_SP: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_MIN_T: int | None = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_AR_BF16: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_NORM_KERNEL: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_BF16_MM: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_SP: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP_MIN_ROWS: int = 2048
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_SHARED_DP: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE_ANY_T: bool = False
    VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_C64: bool = False
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_ROWS: bool = False
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT: bool = False
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT_MAX_TPAD: int = 1024
    VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE: bool = False
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT: bool = False
    VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT_Q: bool = False
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUP_RS: bool = False
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN: bool = False
    VLLM_NEURON_BACKEND_QWEN35_DN_HANDOFF_AG: bool = False
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_MIN_ROWS: int = 8192
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_HANDOFF_AFTER_AG: bool = False
    VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK: bool = False
    VLLM_NEURON_BACKEND_QWEN35_MOE_STATIC_PER_EXPERT: bool = True
    VLLM_NEURON_BACKEND_QWEN35_LAYER_PARAMS_SHARE_GK_STACKS: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF: bool = False
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_CHUNKS: int = 0
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_ROWS: int = 0
    VLLM_NEURON_BACKEND_QWEN35_LOG_PARAM_BYTES: bool = False
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_MIN_TPAD: int = 2048
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_KERNEL: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_ATTN_KVDP: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_GK_ROUTER_AFTER_MIX: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_STATE_LOCALS: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE: bool | None = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT: bool = False
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_PRE_AG: bool = False
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK: int = 256
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MAP: Optional[str] = None
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_ROWS: int = 8192
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_TPAD: int = 1024
    VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK_MIN_TPAD: int = 1024
    VLLM_NEURON_BACKEND_QWEN35_EXPERT_PERM_MAP: Optional[str] = None
    VLLM_NEURON_BACKEND_QWEN35_MROPE_DUMP_DIR: Optional[str] = None
    VLLM_NEURON_BACKEND_KV_ADMIT_BY_REQUEST_LEN: bool = False
    VLLM_NEURON_BACKEND_QWEN35_FP8_MOE_TKG: bool = True
    VLLM_NEURON_BACKEND_EMPTY_CACHE_AFTER_WARMUP: bool = True
    VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_MH: bool = True
    VLLM_NEURON_BACKEND_QWEN35_MOE_STREAM_DECODE: bool = True
    VLLM_NEURON_BACKEND_QWEN35_DECODE_KVDP: bool = False
    VLLM_NEURON_BACKEND_QWEN35_DECODE_AR_BF16: bool = True
    VLLM_NEURON_BACKEND_QWEN35_BF16_STACK: Optional[bool] = None
    VLLM_NEURON_BACKEND_QWEN35_VISION_FP32: bool = True
    VLLM_NEURON_BACKEND_QWEN35_LM_HEAD_FP32: bool = True
    VLLM_NEURON_BACKEND_QWEN35_VISION_DUMP_DIR: Optional[str] = None
    VLLM_NEURON_BACKEND_SKIP_GUARD_EVAL_AFTER_WARMUP: bool = False
    VLLM_NEURON_BACKEND_ASYNC_SKIP_NEW_REQ_REPREP: bool = False
    # LNC1 a2a-fused sequence-parallel decode boundaries. ON by default; set "0"
    # to disable sequence-parallel decode entirely (kill switch): the a2a
    # composers are the only sequence-parallel decode path, so a refused shape
    # or a disabled flag keeps the all-reduce path.
    VLLM_NEURON_QWEN3_SP_A2A: bool = True
    # Gather the fused sampling tail's rows with ONE all_gather over the 128-rank lm_head TP
    # group, in place of all_gather[TP] followed by all_gather[lm_head_dp].
    VLLM_NEURON_TAIL_FLAT_ROW_GATHER: bool = False
    VLLM_NEURON_ATTN_MASK_TORCH: bool = False
    VLLM_NEURON_ATTN_PV_SWAP: bool = False
    # Run the whole EAGLE3 draft step of a GPT-OSS decode server as one fused NKI kernel.
    # OFF by default. The torch draft is the reference.
    VLLM_NEURON_DRAFT_GIGA_KERNEL: bool = False
    # Host RAM (tmpfs) directory for staged LoRA adapter files. All TP workers on
    # a host share one copy. The default is /dev/shm/vllm_neuron_lora_cache_<uid>.
    # An empty string reads adapter files in place.
    VLLM_NEURON_LORA_LOCAL_CACHE_DIR: str = "/dev/shm/vllm_neuron_lora_cache_<uid>"
    # Maximum number of staged LoRA adapter files to keep in that directory.
    VLLM_NEURON_LORA_LOCAL_CACHE_MAX: int = 64
    # Maximum total size of the staged LoRA adapter files, in GB. The files are
    # in host RAM and count against the memory limit of the container.
    VLLM_NEURON_LORA_LOCAL_CACHE_MAX_GB: float = 16.0
    VLLM_NEURON_SKIP_PREFILL_WARMUP: bool = False
    VLLM_NEURON_SKIP_DECODE_WARMUP: bool = False
    VLLM_NEURON_PROFILE_WARMUP_DECODE: bool = False
    VLLM_NEURON_SKIP_PREFILL_DECODE_WARMUP: bool = False
    VLLM_NEURON_SKIP_ENCODER_WARMUP: bool = False
    # Force the STATIC FP8 (non-MX) attention path on TRN3 even when STATIC_MX
    # kernels are available. Used by the llama3 factory as an escape hatch.
    VLLM_NEURON_FORCE_STATIC_FP8: bool = False
    # Snapshot Capture Variables
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_ENABLE: bool = False
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_AT_CALL: Optional[str] = None
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_TOKEN: Optional[str] = None
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_REQUEST: Optional[str] = None
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_MAX_CAPTURES: str = "4"
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_RANKS: Optional[str] = None
    VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_FORMAT: str = "pt"
    VLLM_NEURON_EFA_INSTANCE_FAMILY: str = ""
    # Compile-Artifact Manifest Variables
    # Directory where per-engine compile-artifact ledgers and manifests are
    # written. A path enables the feature; unset (None) or empty string ("")
    # disables it. There is no default location.
    VLLM_NEURON_MANIFEST_DIR: Optional[str] = None
    # GPT-OSS giga-kernel decode DMA-order schedule
    VLLM_NEURON_MEGA_DMA_ORDER_DERIVE: bool = False
    VLLM_NEURON_MEGA_DMA_ORDER_CONSTRAINTS_FILE: Optional[str] = None
    VLLM_NEURON_MEGA_SBUF_ALLOC: bool = True
    # "c512" or "c1024" on every process of a decode server with that GK variant, else unset.
    VLLM_NEURON_MEGA_GIGA: Optional[str] = None


def maybe_convert_bool(value: str | None) -> bool | None:
    """
    Safely convert string to boolean using numeric conversion.

    Args:
        value: String value to convert ("0", "1") or None

    Returns:
        True if value is "1", False if value is "0", None if value is None

    Raises:
        ValueError: If value cannot be converted to int

    Examples:
        >>> maybe_convert_bool("1")
        True
        >>> maybe_convert_bool("0")
        False
        >>> maybe_convert_bool(None)
        None
        >>> maybe_convert_bool("invalid")  # Raises ValueError
    """
    if value is None:
        return None
    return bool(int(value))


def maybe_convert_int(value: str | None) -> int | None:
    """
    Safely convert string to integer.

    Args:
        value: String value to convert or None

    Returns:
        Integer value if conversion successful, None if value is None

    Raises:
        ValueError: If value cannot be converted to int

    Examples:
        >>> maybe_convert_int("600")
        600
        >>> maybe_convert_int("0")
        0
        >>> maybe_convert_int(None)
        None
        >>> maybe_convert_int("invalid")  # Raises ValueError
    """
    if value is None:
        return None
    return int(value)


def optional_perf_int(name: str) -> int:
    """Read an opt-in performance knob, and return 0 for anything unusable.

    These knobs turn off at 0 and are read while the platform registers, so a raise there takes
    the server down before it serves. An operator who exports the name empty, or with a typo,
    means "leave it alone". A malformed value warns, because it was an attempt to set something.

    Args:
        name: Environment variable name.

    Returns:
        The value, or 0 when unset, empty or not an integer.

    Examples:
        >>> optional_perf_int("VLLM_NEURON_NOT_SET_ANYWHERE")
        0
    """
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return 0
    try:
        return int(raw)
    except ValueError:
        logger.warning("%s=%r is not an integer, so it is ignored.", name, raw)
        return 0


def optional_perf_bool(name: str, default: bool) -> bool:
    """Read an on/off performance knob, and fall back to ``default`` for anything unusable.

    The boolean member of the :func:`optional_perf_int` family, and it exists for the same
    reason: these knobs are read while the platform registers, so a raise there takes the server
    down before it serves. That matters most for a knob that is on by default, because the
    variable is then the documented way to turn the behaviour off, and an operator reaching for
    it must not be able to stop the server with a spelling.

    Accepts 0/1, true/false, on/off and yes/no in any case.

    Args:
        name: Environment variable name.
        default: Value to use when unset, empty or unrecognised.

    Returns:
        The requested setting, or ``default``.

    Examples:
        >>> optional_perf_bool("VLLM_NEURON_NOT_SET_ANYWHERE", True)
        True
    """
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    logger.warning(
        "%s=%r is not a recognised on/off value, so %s is kept.", name, raw, default
    )
    return default


def optional_perf_float(name: str) -> float:
    """Read an opt-in performance knob that takes a fraction, and return 0.0 if unusable.

    The float counterpart of :func:`optional_perf_int`, with the same contract: 0.0 means leave
    the behaviour alone, and a malformed value warns rather than raising.

    Args:
        name: Environment variable name.

    Returns:
        The value, or 0.0 when unset, empty or not a number.

    Examples:
        >>> optional_perf_float("VLLM_NEURON_NOT_SET_ANYWHERE")
        0.0
    """
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return 0.0
    try:
        return float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number, so it is ignored.", name, raw)
        return 0.0


def maybe_convert_float(value: str | None) -> float | None:
    """Safely convert string to float."""
    if value is None:
        return None
    return float(value)


environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Core System Variables ==================
    # Enable CPU fallback mode instead of using Neuron accelerators
    "VLLM_NEURON_CPU_MODE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_CPU_MODE")) or False
    ),
    # Enable CPU graph capture and compilation
    "VLLM_NEURON_CPU_COMPILE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_CPU_COMPILE")) or False
    ),
    # Logging level for vLLM Neuron components
    "VLLM_NEURON_LOG_LEVEL": lambda: os.getenv("VLLM_NEURON_LOG_LEVEL", "INFO").upper(),
    # Enable debug mode for verbose output and additional diagnostics
    "VLLM_NEURON_DEBUG_MODE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_DEBUG_MODE")) or False
    ),
    "VLLM_NEURON_ALLOW_V2_WIDE_EP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_ALLOW_V2_WIDE_EP")) or False
    ),
    # Admit the packed-PV (P-stationary) MM2 attention path at d_head 128. Off by default.
    "VLLM_NEURON_ATTN_PV_SWAP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_ATTN_PV_SWAP")) or False
    ),
    # Run the EAGLE3 draft decode step as one fused NKI kernel: the fc fold, then each draft
    # pass with its embedding, input norms, attention, dense MLP and sampling tail. Off by
    # default. A host that can run NKI kernels and cannot import the kernel fails at model
    # construction. A step that the kernel gate refuses takes the torch draft.
    "VLLM_NEURON_DRAFT_GIGA_KERNEL": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_DRAFT_GIGA_KERNEL")) or False
    ),
    # Default: a per-user directory on /dev/shm.
    "VLLM_NEURON_LORA_LOCAL_CACHE_DIR": lambda: os.getenv(
        "VLLM_NEURON_LORA_LOCAL_CACHE_DIR",
        f"/dev/shm/vllm_neuron_lora_cache_{os.getuid()}",
    ),
    "VLLM_NEURON_LORA_LOCAL_CACHE_MAX": lambda: int(
        os.getenv("VLLM_NEURON_LORA_LOCAL_CACHE_MAX", "64")
    ),
    "VLLM_NEURON_LORA_LOCAL_CACHE_MAX_GB": lambda: float(
        os.getenv("VLLM_NEURON_LORA_LOCAL_CACHE_MAX_GB", "16")
    ),
    # Guard filter for torch.compile: "", "off", "portable" or "skip_all"
    "VLLM_NEURON_PRECOMPILE_GUARD_FILTER": lambda: (
        os.getenv("VLLM_NEURON_PRECOMPILE_GUARD_FILTER", "").strip().lower()
    ),
    # tp_barrier timeout in seconds (raise for long serial warmups)
    "VLLM_NEURON_BARRIER_TIMEOUT": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_BARRIER_TIMEOUT")) or 3600
    ),
    # Offset for the MPExecutor collective and root-comm base ports. `make test`
    # sets a different offset per concurrent build-time pass to prevent a
    # rendezvous-port collision between the passes.
    "VLLM_NEURON_MPEXECUTOR_PORT_OFFSET": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_MPEXECUTOR_PORT_OFFSET")) or 0
    ),
    # Number of spawn worker processes for EPD Router HF preprocessing
    "VLLM_NEURON_EPD_PREPROC_WORKERS": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_EPD_PREPROC_WORKERS"))
        if os.getenv("VLLM_NEURON_EPD_PREPROC_WORKERS") is not None
        else 8
    ),
    "VLLM_NEURON_EPD_PREPROC_WORKER_THREADS": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_EPD_PREPROC_WORKER_THREADS")) or 4
    ),
    # Per-worker shm ring size (bytes) for the Router->VE shm pixel handoff.
    "VLLM_NEURON_EPD_SHM_BUFFER_BYTES": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_EPD_SHM_BUFFER_BYTES"))
        or 8 * 1024 * 1024 * 1024
    ),
    # When True, disable the parallel-trace fork pool entirely and run
    # graph extraction sequentially in the parent process.
    "VLLM_NEURON_DISABLE_PARALLEL_TRACE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_DISABLE_PARALLEL_TRACE")) or False
    ),
    # Minimum KV budget (GiB) guardrail
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": lambda: (
        maybe_convert_float(os.getenv("VLLM_NEURON_MIN_KV_BUDGET_GIB"))
        if os.getenv("VLLM_NEURON_MIN_KV_BUDGET_GIB") is not None
        else 1.0
    ),
    # Default KV cap for the memory-utilization budget.
    "VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION": lambda: (
        maybe_convert_float(os.getenv("VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION"))
        if os.getenv("VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION") is not None
        else 0.30
    ),
    # An explicit reserve enables headroom sizing for this worker.
    "VLLM_NEURON_RESERVED_HEADROOM_GIB": lambda: (
        maybe_convert_float(os.getenv("VLLM_NEURON_RESERVED_HEADROOM_GIB"))
        if os.getenv("VLLM_NEURON_RESERVED_HEADROOM_GIB") is not None
        else None
    ),
    # Local cache directory for model checkpoints
    "VLLM_NEURON_CHECKPOINT_CACHE": lambda: os.getenv(
        "NXDI_CHECKPOINT_CACHE", "/tmp/vllm_neuron-checkpoints"
    ),
    # Golden cache directory (disk tier)
    "VLLM_NEURON_GOLDEN_CACHE_DIR": lambda: os.path.expandvars(
        os.getenv("VLLM_NEURON_GOLDEN_CACHE_DIR", "/tmp/vllm_neuron-goldens-$USER")
    ),
    # Golden cache S3 URI (secondary tier, empty = disabled)
    "VLLM_NEURON_S3_GOLDENS_URI": lambda: os.getenv("VLLM_NEURON_S3_GOLDENS_URI", ""),
    # TODO: Remove VLLM_NEURON_SWITCH_CC and derive topology from instance type.
    # When True, uses contiguous groups for 8x8 topology instead of custom TRN2 mesh.
    "VLLM_NEURON_SWITCH_CC": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_SWITCH_CC")) or False
    ),
    # Timeout in seconds for worker termination (SIGTERM→SIGKILL).
    # Default is 5s (upstream vLLM uses 4s for workers, 5s for API servers).
    # Increase when system profiling is enabled (NEURON_RT_INSPECT_ENABLE=1),
    # as the Neuron runtime needs time to flush profiling data after SIGTERM.
    "VLLM_NEURON_WORKER_TERMINATION_TIMEOUT": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_WORKER_TERMINATION_TIMEOUT")) or 5
    ),
    # Sleep between two sweeps of the NIXL libfabric progress thread, in microseconds.
    # 0 keeps NIXL's own default, which never sleeps and holds a core per rank. Opt-in only:
    # it reaches into NIXL's bindings, so a performance run sets it, not a service.
    "VLLM_NEURON_NIXL_PROGRESS_THREAD_DELAY_US": lambda: optional_perf_int(
        "VLLM_NEURON_NIXL_PROGRESS_THREAD_DELAY_US"
    ),
    # Build the NIXL agent with NIXL_THREAD_SYNC_RW in place of NIXL's NONE. On by default,
    # because NONE leaves the agent's remote-agent map unlocked while two threads use it: the
    # handshake thread loads a new remote (loadRemoteMD) as the main thread posts a read
    # (postXferReq, which releases the GIL). A lookup during a rehash then fails with
    # NIXL_ERR_NOT_FOUND or segfaults the worker, as in the GPT-OSS 120B DI throughput run.
    # Set it to 0 to keep NIXL's own default.
    "VLLM_NEURON_NIXL_THREAD_SYNC_RW": lambda: optional_perf_bool(
        "VLLM_NEURON_NIXL_THREAD_SYNC_RW", True
    ),
    # Number of batches the async engine keeps in flight. 0 keeps the upstream depth, which is
    # the only depth every configuration can serve: the runner holds one step of sampled tokens,
    # and upstream's 2 leaves exactly one step outstanding. A deeper queue hides more host time,
    # but it makes the runner read a stale step. Opt-in, per configuration, once measured.
    "VLLM_NEURON_BATCH_QUEUE_DEPTH": lambda: optional_perf_int(
        "VLLM_NEURON_BATCH_QUEUE_DEPTH"
    ),
    # Bound the shm_broadcast reader spin. On by default, unlike the two knobs above, because
    # upstream's one-second spin window is never reached at a millisecond step, so every reader
    # holds a core it is not using. Measured worth on the GPT-OSS 120B decode reference config:
    # 2.3x the request throughput and a third of the p99. Non-raising on purpose: this variable
    # is the documented way to turn a default-on behaviour off, so a misspelling must not take
    # the server down before it serves.
    "VLLM_NEURON_SHM_READER_SPIN_PATCH": lambda: optional_perf_bool(
        "VLLM_NEURON_SHM_READER_SPIN_PATCH", True
    ),
    # sys.setswitchinterval for a worker process, in seconds. 0 keeps CPython's own default.
    # Opt-in, like the two knobs above: the setting is global to the interpreter, so it changes
    # thread scheduling for every model the worker ever serves, not only the one it was measured
    # on. Measured worth on the GPT-OSS 120B decode reference config: nothing. 5 legs at 0.0001 s
    # and 5 legs at CPython's 0.005 s both read p50 4.64 ms, so a service pays no price for
    # leaving it alone.
    "VLLM_NEURON_GIL_SWITCH_INTERVAL_S": lambda: optional_perf_float(
        "VLLM_NEURON_GIL_SWITCH_INTERVAL_S"
    ),
    # Disable NKI kernels — forces can_run_kernel() to return False
    "VLLM_NEURON_DISABLE_NKI_KERNELS": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_DISABLE_NKI_KERNELS")) or False
    ),
    # Fuse the GPT-OSS decode tail into NKI kernels (norm + lm_head + top-k +
    # sampler). ON by default; set the variable to 0 to take the torch tail back.
    # `is not False` rather than `or True`: maybe_convert_bool returns None when the
    # variable is unset, and `False or True` is True, so `or` cannot express default-on
    # and would make "=0" impossible to honour. Grep "[gpt_oss_tail]" for the per-trace
    # decision and, on a fallback, the reason.
    "VLLM_NEURON_GPT_OSS_TAIL_KERNEL": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_GPT_OSS_TAIL_KERNEL")) is not False
    ),
    # Build the token embedding inside the GPT-OSS decode giga-kernel, which keeps the hidden
    # state out of HBM. Needs embedding_dp_size == 1, which the model asserts.
    "VLLM_NEURON_MEGA_FUSE_EMBED": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_MEGA_FUSE_EMBED")) or False
    ),
    # Shard the fused embedding by the HIDDEN dim, not the vocab dim, so each rank holds
    # [vocab, H/tp_size] and the kernel does one hidden-dim all_gather. Needs the fused embedding.
    "VLLM_NEURON_MEGA_FUSE_EMBED_HIDDEN": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_MEGA_FUSE_EMBED_HIDDEN")) or False
    ),
    # Compute the RoPE cos/sin tables inside the GPT-OSS decode giga-kernel, from
    # pos_ids and inv_freq. The host then does not run the rotary embedding.
    "VLLM_NEURON_MEGA_FUSE_ROPE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_MEGA_FUSE_ROPE")) or False
    ),
    # Use the in-tree Qwen3-32B MXFP8 decode MLP kernel. On by default; set to 0
    # to fall back to the shared nkilib kernel. Unset means on, so default to
    # True unless the value is explicitly false.
    # Qwen3.5 MoE decode: use the dynamic all-expert TKG kernel for sparse routing
    # (tokens x top_k <= experts, for example batch-1 decode). It skips the local
    # experts that no token routes to. Set 0 to use the static all-expert kernel.
    "VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC")) is not False
    ),
    # Qwen3.5 MoE prefill: run moe_cte as shard_on_i_hybrid, which computes only the
    # blocks that hold routed tokens (static loop over the expected count, then a
    # dynamic loop up to sum(conditions)). shard_on_block computes every worst-case
    # block. Set 0 to use shard_on_block.
    "VLLM_NEURON_BACKEND_QWEN35_MOE_CTE_HYBRID": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_MOE_CTE_HYBRID")) is not False
    ),
    # Qwen3.5 MoE decode: add the routed and gated shared-expert partials and all-reduce them
    # once in fp32, instead of a bf16 routed all-reduce plus an fp32 shared-expert all-reduce.
    # Prefill keeps the two all-reduces unless VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL is set. On by default;
    # set "0" to use the two all-reduces.
    "VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR")) is not False
    ),
    # Qwen3.5 GatedDeltaNet decode: run the conv update, the gates, the l2norm, the recurrent
    # step and the gated norm as one NKI kernel (deltanet_decode.py). On by default; set "0" to
    # use the XLA path. The projections, the state gather and scatter, and out_proj stay in
    # torch. A shape that the kernel does not support, or a run where NKI kernels cannot run,
    # uses the XLA path.
    "VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_KERNEL": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_KERNEL")) is not False
    ),
    # Qwen3.5 decode attention at LNC-1 with attention replicas (TP > the 32 heads): each replica
    # group loads the real weights and runs the attention for its own slice of the rows. On by
    # default. Set 0 to keep zero-weight replicas that compute all rows.
    "VLLM_NEURON_BACKEND_QWEN35_ATTN_ROW_GROUPS": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_ATTN_ROW_GROUPS")) is not False
    ),
    # Qwen3.5 bf16 decode MoE at LNC-1 as one NKI kernel (bf16_moe_block.py): the routed experts and the gated
    # shared expert, with the weights streamed in the order of the matmuls. On by default (LNC-1 decode with
    # expert parallelism only). Set 0 to use the separate router and MoE TKG kernels.
    "VLLM_NEURON_BACKEND_QWEN35_BF16_MOE_BLOCK": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_BF16_MOE_BLOCK")) is not False
    ),
    # Qwen3.5 MoE decode: also use the dynamic all-expert path at dense routing
    # (tokens x top_k > experts). It skips the local experts that get no token, which
    # helps when many rows route to the same experts. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC_DENSE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_MOE_TKG_DYNAMIC_DENSE")) is True
    ),
    # Qwen3.5 MoE: opt in to the in-graph async reorder, so a decode step where a request stops keeps async
    # scheduling (the forward assembles the input_ids from the previous step's device future). Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_ASYNC_REORDER": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_ASYNC_REORDER")) is True
    ),
    # Qwen3.5 at TP128 LNC-1 with attention row groups: row-group-local KV. A request stays in the row group of its decode
    # row (row // 32, pinned by the runner for the request's lifetime), and a rank writes the K/V of its own group's
    # requests only. With ROW_GROUP_KV_POOLS the blocks also come from the group's pool. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV")) is True
    ),
    # With ROW_GROUP_LOCAL_KV but no row pinning in the scheduler (model_bf16.row_group_pinning_active): the caller states
    # that no request ever leaves its decode row (e.g. ignore_eos runs, where no request finishes early and the batch
    # never condenses). Otherwise the model refuses ROW_GROUP_LOCAL_KV at startup. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_KVDP_LOCAL_KV": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_KVDP_LOCAL_KV")) is True
    ),
    "VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV_UNPINNED": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_LOCAL_KV_UNPINNED")) is True
    ),
    # With ROW_GROUP_LOCAL_KV: per-group KV block pools (vllm/core/row_group_kv_pools.py). The scheduler takes each
    # request's blocks from its row group's quarter of the pool, the runner hands the model group-local block ids, and
    # each rank allocates a quarter of the blocks (the scheduler gets 4x the blocks for the same per-core KV memory).
    # Needs prefix caching off. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_ROW_GROUP_KV_POOLS")) is True
    ),
    # Qwen3.5 GatedDeltaNet decode at LNC-1: gather the batch's states from the slot caches and write them back
    # in-kernel (deltanet_decode_kernel_v3) instead of XLA index_select / index_copy_. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_V3": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_V3")) is True
    ),
    # Qwen3.5 decode at LNC-1: run each DeltaNet decoder layer as one NKI kernel (dn_layer_kernel.py). Unset (None):
    # on for the bf16 checkpoint, off for MXFP4 W4A4. Set 1 or 0 to force it on or off for both.
    "VLLM_NEURON_BACKEND_QWEN35_DN_LAYER_KERNEL": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_DN_LAYER_KERNEL")
    ),
    # Qwen3.5 decode at LNC-1: run each full-attention decoder layer with the row groups as one NKI kernel
    # (attn_layer_kernel.py). Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4. Set 1 or 0 to force it
    # on or off for both.
    "VLLM_NEURON_BACKEND_QWEN35_ATTN_LAYER_KERNEL": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_ATTN_LAYER_KERNEL")
    ),
    # Qwen3.5 decode at LNC-1: feed the decode layer kernels from [L, ...] weight stacks (one graph input per weight
    # kind). Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4. Set 1 or 0 to force it on or off for both.
    "VLLM_NEURON_BACKEND_QWEN35_GK_STACKS": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_GK_STACKS")
    ),
    # Qwen3.5 decode layer kernels (MXFP4 and bf16): run the mixer and MoE all-reduces in bf16 (the partials rounded to
    # bf16, half the bytes) instead of fp32. The sums round in bf16, so outputs change.
    # Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4 (model_bf16.bf16_switch); 1 or 0 forces it.
    "VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_LAYER_AR_BF16")
    ),
    # Qwen3.5 decode at LNC1 with the GK stacks (MXFP4 or bf16): run all decoder layers of a decode step as one kernel (the
    # decode giga kernel, qwen3_5_moe/qwen35_gk.py) instead of one layer kernel per layer.
    # Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4 (model_bf16.bf16_switch); 1 or 0 forces it.
    "VLLM_NEURON_BACKEND_QWEN35_GK": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_GK")
    ),
    # With VLLM_NEURON_BACKEND_QWEN35_GK, at a decode batch of one row per TP rank: keep the residual stream sequence
    # parallel in the giga kernel (one row per rank; reduce-scatter + all-gather instead of the all-reduces, the norms
    # and the MoE input QDQ on the row). Outputs change at the rounding level.
    # Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4 (model_bf16.bf16_switch); 1 or 0 forces it.
    "VLLM_NEURON_BACKEND_QWEN35_GK_SP": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_GK_SP")
    ),
    # Qwen3.5 DeltaNet prefill rows of more than 128 tokens: the chunked gated delta rule as one NKI kernel
    # (gdn_prefill_kernel.py, chunk 128) instead of the torch path (chunk 64, unrolled solve). Equal up to fp32
    # association. Short-row batches keep the torch path (one kernel chunk body per row).
    # Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4 (model_bf16.bf16_switch); 1 or 0 forces it.
    "VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_KERNEL")
    ),
    # With the GDN prefill kernel: the shortest prefill row length T (tokens per sequence, padded) that takes the kernel
    # (chunk 128; shorter rows pad to one chunk). Unset (None): 64 for the bf16 checkpoint, 129 for MXFP4 W4A4 (rows of
    # 128 or fewer tokens take the torch path); see model_bf16.gdn_prefill_min_t.
    "VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_MIN_T": lambda: (
        int(os.environ["VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_MIN_T"])
        if os.getenv("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_MIN_T") else None
    ),
    # Qwen3.5 prefill (more than 128 tokens): run the DeltaNet mixer and shared-expert all-reduces in bf16 (the fp32
    # partials rounded to bf16, half the bytes; the bf16 routed-expert all-reduce is bf16 already). The sums round in
    # bf16, so outputs change.
    # Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4 (model_bf16.bf16_switch); 1 or 0 forces it.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_AR_BF16": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_AR_BF16")
    ),
    # Qwen3.5 prefill (more than 128 tokens): the decoder layers' input norm and the MoE's post-attention norm as an NKI
    # kernel (prefill_norm_kernel.py) instead of XLA ops (at most one bf16 ulp apart).
    # Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4 (model_bf16.bf16_switch); 1 or 0 forces it.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_NORM_KERNEL": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_NORM_KERNEL")
    ),
    # Qwen3.5 prefill (more than 128 tokens): the DeltaNet out_proj and the shared expert as HF's bf16 matmuls (the
    # shared expert gate folded into gate_up) instead of fp32 matmuls. Outputs change at bf16 rounding.
    # Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4 (model_bf16.bf16_switch); 1 or 0 forces it.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_BF16_MM": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_BF16_MM")
    ),
    # Qwen3.5 MoE prefill (at least 4096 tokens, a multiple of the TP size): each TP rank routes its own T/TP rows and
    # the affinities are all-gathered, instead of every rank routing all T rows.
    # Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4 (model_bf16.bf16_switch); 1 or 0 forces it.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_SP": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_SP")
    ),
    # Qwen3.5 prefill: also use the fused routed + gated shared MoE all-reduce (one all-reduce instead of two per layer;
    # VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR covers decode-size batches only).
    # Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4 (model_bf16.bf16_switch); 1 or 0 forces it.
    "VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL")
    ),
    # Qwen3.5 batched prefill with attention row groups (TP > 32 at LNC1: G = TP / 32 replicas of each head): replica
    # group g runs the flash attention, output gate and o_proj only for its 1 / G of the prefill sequences and puts them
    # in its rows of the all-reduce / reduce-scatter input (zeros elsewhere), instead of every replica computing all
    # sequences and G - 1 of them being masked out. The KV cache writes are unchanged. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT")) is True
    ),
    # Qwen3.5 DeltaNet recurrent-state cache transposed: each slot holds S^T [num_v_heads, head_v_dim, head_k_dim]
    # (k innermost) instead of HF's [num_v_heads, head_k_dim, head_v_dim]. A deliberate deviation from the HF layout
    # for a measured Neuron reason: the decode kernel (rows on partitions, S_n in the free dimension) sums over k for
    # S^T k and S^T q, and a Vector-engine reduce over a strided k runs at half rate (13.8 vs 7.0 us per pass on trn3),
    # while with k innermost every pass of the recurrence is contiguous; the decode kernel also folds the exp(g) decay
    # into its first product and the state update (same fp32 roundings). Prefill writes the final state transposed and
    # every decode path reads it so: the values are unchanged. Unset: on for the bf16 checkpoint where decode reads S^T
    # natively, i.e. the DeltaNet decode layer kernel at LNC 1 with one key and one value head per rank
    # (model_bf16.dn_state_vk_switch; trn2 60L b128 decode TPOT -0.60 ms, tokens identical); off elsewhere (LNC 2: the
    # v1 / v2 / per-op decode transposes the state every step, +16 ms per step on Qwen3.6-35B TP32) and for MXFP4 W4A4;
    # "0" / "1" force it for both.
    "VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_DN_STATE_VK")
    ),
    # With PREFILL_ATTN_SPLIT: q's RMSNorm and rope on the row group's rows only (the split attention reads no other q).
    # Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT_Q": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT_Q")) is True
    ),
    # With VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_SPLIT in a sequence-parallel prefill: each row group reduce-scatters its
    # attention output over its own attn_tp_size consecutive ranks instead of the zero-padded world reduce-scatter
    # (step 0 of the L1 prefill row groups). Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUP_RS": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUP_RS")) is True
    ),
    # With PREFILL_DN_PROLOGUE: also run the prologue kernel for prefill lengths that are not a multiple of 128 (b128S's 64-token
    # sequences, with GDN_PREFILL_MIN_T <= T), where the conv, gates and l2norm otherwise run in XLA. Off by default.
    # The GDN prefill kernel (and the prologue kernel) with HF's chunk size 64 instead of 128 (torch_chunk_gated_delta_rule's
    # default; a different fp32 grouping of the same math). At b128S's 64-token sequences a 128 chunk is half padding. Off by default.
    # Qwen3.5 DeltaNet prefill: the conv state (the last kernel_size - 1 real positions per sequence) as a gather of whole
    # token rows of the token-major in_proj output instead of an element gather on its channel-major view (GpSimd indirect
    # DMAs: ~1.25 ms per DeltaNet layer at b128S on trn2). The same elements. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_ROWS": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_ROWS")) is True
    ),
    # Qwen3.5 DeltaNet prefill: each conv state position as a max over the token rows of the token-major in_proj output with
    # every row but the selected one masked to -inf, instead of a gather (the row gather above still costs ~1.24 ms of GpSimd
    # indirect DMAs per DeltaNet layer at b128S on trn2: 1128 descriptors for 32 x 3 rows). The same values bit for bit;
    # takes precedence over ..._PREFILL_CONV_STATE_ROWS. Only for sequences padded to fewer than
    # ..._PREFILL_CONV_STATE_SELECT_MAX_TPAD tokens (default 1024): it holds B x T x conv_dim per state position, which at
    # 60L b128 x ~1.5k (T 2048) left too little HBM for the decode graph on trn2. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT")) is True
    ),
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT_MAX_TPAD": lambda: int(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_STATE_SELECT_MAX_TPAD", "1024")
    ),
    "VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_C64": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_C64")) is True
    ),
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE_ANY_T": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE_ANY_T")) is True
    ),
    # Row-group prefill for the DeltaNet layers: a second DeltaNet weight copy sharded over each attn_tp_size-rank row
    # group (+0.31 GiB per rank at TP128); sequence-parallel batched prefills of at least ..._ROW_GROUPS_MIN_ROWS rows whose
    # sequences split evenly over the groups all-gather / reduce-scatter the mixer over the group instead of the world.
    # The final states go to the TP128 decode caches through dn_state_handoff. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN")) is True
    ),
    # Qwen3.5 chunked prefill (128K plan step 2): a prefill chunk of a sequence that already has tokens (a continued
    # chunk) starts its DeltaNet conv and recurrent states from the sequence's state caches. The runner passes
    # state_has_prior per sequence (num_computed_tokens > 0) in the DeltaNet metadata; the TP-world DeltaNet seeds the
    # torch path, the GDN prefill kernel and its prologue from the caches where it is set (zeros elsewhere, so a reused
    # slot's stale state can't leak). Prefill steps then use the TP-world DeltaNet, not the row groups. Off by default:
    # today's prefill graphs are unchanged.
    "VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_DN_PRIOR_STATE")) is True
    ),
    # With PREFILL_ROW_GROUPS_DN: start each DeltaNet layer's row-group state handoff (dn_state_handoff) after that layer's
    # MoE all-gather instead of right after its mixer, so the exchange can overlap the expert compute window. The cache
    # writes stay in the same layer and get the same bytes. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_HANDOFF_AFTER_AG": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_HANDOFF_AFTER_AG")) is True
    ),
    # The GDN prefill kernel (the torch-prologue path, chunk_gated_delta_rule_nki, and the DN prologue kernel path,
    # chunk_gated_delta_rule_nki_from_proj) with several short sequences per chunk: for
    # sequences of at most half a chunk (b128S's 32- and 64-token buckets) from zero states, the (batch, head) chains are packed
    # C / S to a chunk (S = the sequence length rounded up to a power of two, >= 16) with block-diagonal masks, instead of
    # each padded to a whole chunk (75% padding at T 32). Each segment's math and fp32 order are unchanged; from a zero state
    # the kernel skips w, P, G and the scan. 1-core trn3: 64 one-chunk chains 759 us vs the same rows as 16 full chunks
    # 198 us. Off by default.
    # The FP8 prefill MoE (shard_on_i_hybrid): num_static_block is at least the number of local experts (capped at the
    # blocks that the routed rows can fill). A static block costs ~0.12 ms and a device-loop block ~0.17 ms (trn2 LNC 2,
    # 3072 rows: 2.61 -> 2.19 ms a layer). Off: ceil(T * top_k / ep / block) static blocks.
    "VLLM_NEURON_BACKEND_QWEN35_MOE_STATIC_PER_EXPERT": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_MOE_STATIC_PER_EXPERT")) is not False
    ),
    "VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_GDN_PREFILL_PACK")) is True
    ),
    # With the GK stacks (VLLM_NEURON_BACKEND_QWEN35_GK_STACKS and the layer kernels): after the load, the per-layer
    # parameters that prefill reads become views of the decode GK stacks for every stacked key with the same shape and
    # dtype (on bf16 the non-expert weights; the routed experts are not stacked there), so each rank holds one copy:
    # -0.53 GiB per core on trn2 at 60L. Same bytes, so tokens do not change. Unset: on for the bf16 checkpoint.
    "VLLM_NEURON_BACKEND_QWEN35_LAYER_PARAMS_SHARE_GK_STACKS": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_LAYER_PARAMS_SHARE_GK_STACKS")
    ),
    # With PREFILL_ROW_GROUPS_DN: the row-group prefill writes each DeltaNet layer's TP32 final states into per-layer stage
    # buffers (linear_attn_rg.dn_stage_rec / dn_stage_conv, at the sequence's group-local stage index, dn_stage_idx in the
    # DeltaNet metadata) instead of handing them off in the prefill graph; the runner runs one separate handoff graph
    # (Qwen3_5MoeModel.deferred_dn_handoff: the in-prefill handoff's pack / exchange / unpack, the same bytes) before the
    # first step that is not a row-group prefill. Moves the exchange off the prefill step (TTFT) into the first decode
    # step. +~190 MiB per rank of stage buffers at 128 sequences. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF")) is True
    ),
    # With PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF: the deferred handoff runs the DeltaNet layers in this many exchanges of
    # consecutive layers (sizes differ by at most one; 1 = all layers in one exchange). 0 (default) or at least the
    # number of DeltaNet layers: one exchange per layer. Fewer exchanges mean fewer, larger all_to_alls and a larger live
    # set (all 45 layers: ~600 MB at 128 sequences, which failed to load on trn2). The caches get the same bytes.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_CHUNKS": lambda: int(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_CHUNKS", "0")
    ),
    # With PREFILL_ROW_GROUPS_DN_DEFER_HANDOFF: stage rows per row group (0, the default: every state slot, ceil(slots
    # / 4); larger values are capped there). Fewer rows hold less HBM (~4.3 MB per DeltaNet layer per rank at 32 rows,
    # 194 MB for 45 layers, which did not fit next to trn2's 60L b128 x ~1.5k KV), at the cost of a handoff whenever a
    # group's rows fill up mid-prefill. A row-group step with more sequences per group than this keeps the in-prefill
    # handoff.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_ROWS": lambda: int(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_DN_DEFER_ROWS", "0")
    ),
    # Qwen3.5 load_weights logs ranks 0 and TP / 2's parameter and buffer bytes by name group (layer index folded, shared
    # storages once): the HBM accounting of the weights. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_LOG_PARAM_BYTES": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_LOG_PARAM_BYTES")) is True
    ),
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_MIN_ROWS": lambda: int(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROW_GROUPS_MIN_ROWS", "8192")
    ),
    # dn_state_handoff's two all_to_alls as all_gather + a slice by the rank tensor (NF.all_to_all's trn2 path: trn2's
    # collective engine lacks the Mesh algorithm cross-device all_to_all needs). On trn2 the NKI all_to_all inside the
    # 8 x 2048-token prefill graph delivered whole sub-blocks of other ranks' sends (exact standalone). Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_DN_HANDOFF_AG": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_DN_HANDOFF_AG")) is True
    ),
    # With VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_KERNEL: only sequences of at least this many (padded) tokens take
    # the kernel; shorter ones keep NF.flash_attention's torch path.
    # trn3 60L b128 TTFT with the kernel: T_pad 64 612 -> 1096 ms, T_pad 512 2119 -> 2163 ms; it pays from 2048 (b128L).
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_MIN_TPAD": lambda: int(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_MIN_TPAD", "2048")
    ),
    # Qwen3.5 prefill attention (head_dim 256) as the nkilib attention_cte kernel (head_dim <= 512) instead of
    # NF.flash_attention's torch fallback (its kernel path caps head_dim at 128), for sequences of at least
    # ..._PREFILL_ATTN_D256_MIN_TPAD tokens. Unset: on for the bf16 checkpoint (model_bf16.bf16_switch; trn2 60L b32 x ~1.5k
    # prefill lever, B300 bf16 paired score +0.05 +- 0.18 pp, neutral), off for MXFP4 W4A4; "0" / "1" force it for both.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_KERNEL": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ATTN_D256_KERNEL")
    ),
    # Qwen3.5 giga-kernel decode attention with KV data parallelism inside each row group: the ranks of a group that
    # share a kv head exchange their q heads (all_to_all), each runs the attention of its slice of the group's rows with
    # all those q heads, and the outputs go back (nkilib attention_block_tkg KVDP). The same math per (row, q head) with
    # 1 / 16 of the prior K/V loads and K transposes per rank. Decode only, and only for decode buckets with a context of
    # at least model_bf16.KVDP_MIN_CTX tokens (at short context the two all_to_alls cost more than they save) and whose
    # row groups hold a multiple of the kv replicas (16) rows. Unset: on for the bf16 checkpoint (model_bf16.bf16_switch;
    # trn2 60L b64 x ~1.5k decode TPOT -3.8 ms, tokens identical), off for MXFP4 W4A4; "0" / "1" force it for both.
    "VLLM_NEURON_BACKEND_QWEN35_ATTN_KVDP": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_ATTN_KVDP")
    ),
    # Qwen3.5 bf16 giga kernel (sequence-parallel residual), decode: load the router weight [H, E] into SBUF only after the
    # mixer partial is in HBM. Without it the 4 MiB load starts when its SBUF frees up and shares the DMA engines with
    # the write of that partial, so the mixer reduce-scatter starts ~10 us later per layer. Same values. Unset: on for
    # the bf16 checkpoint when the installed nkilib router_topk takes the weight in SBUF
    # (model_bf16.gk_router_after_mix; trn2 60L b128 short TPOT -0.35 ms, tokens identical), else off; "0" / "1" force
    # it (1 needs that nkilib).
    "VLLM_NEURON_BACKEND_QWEN35_GK_ROUTER_AFTER_MIX": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_GK_ROUTER_AFTER_MIX")
    ),
    # Qwen3.5 DeltaNet prefill in a compiled graph with bound state caches: keep the conv / recurrent states as locals
    # instead of writing the module attributes (each attribute written in the graph is a fresh NEFF output allocated on
    # every prefill call, 2 per DeltaNet layer; decode reads the caches). Unset: on for the bf16 checkpoint
    # (model_bf16.bf16_switch; trn2 60L b128 short TTFT -23 ms, tokens identical at b1 / b32 / b128), off for MXFP4
    # W4A4; "0" / "1" force it for both.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_STATE_LOCALS": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_STATE_LOCALS")
    ),
    # Qwen3.5 DeltaNet prefill with the GDN prefill kernel: the causal conv, SiLU, padding mask, q/k l2norm, gates and
    # the kernel's input layout as one NKI kernel on the in_proj output (gdn_prefill_prologue_kernel) instead of ~550 us
    # of XLA ops per layer at 8192 rows on trn3. One key and one value head per rank, T a multiple of 128; l2norm in
    # fp32 with one bf16 rounding (FLA's l2norm). Unset: on for the bf16 checkpoint of Qwen3.5-397B-A17B's shape only
    # (model_bf16.dn_prologue_switch; trn2 CPU and B300 teacher-forced scores neutral), off otherwise (other bf16 models
    # on this file, MXFP4 W4A4); "0" / "1" force it for all.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_DN_PROLOGUE")
    ),
    # Qwen3.5 sequence-parallel prefill MoE with router-SP: route this rank's normed rows before the MoE all-gather (the
    # rows that router-SP selects from the gathered tensor), and issue the affinity all-gather first, so the block mapping
    # can run during the MoE all-gather. The values do not change. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_PRE_AG": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_ROUTER_PRE_AG")) is True
    ),
    # Qwen3.5 prefill MoE: rows per block of the blockwise expert kernel (moe_cte). On trn2 the bf16 kernel reloads the
    # expert weights for every block, so 512-row blocks cost 110 us per 256 rows instead of 143, which shortens the rank
    # with the most routed rows (the other ranks wait for it in the MoE reduce-scatter). Default 256.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK": lambda: (
        maybe_convert_int(os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK")) or 256
    ),
    # Qwen3.5 bf16 prefill MoE: a static expert placement with redundant experts (eplb_static.py) for the blockwise prefill
    # kernel: a map file (a path, or a file name under vllm_neuron/model/qwen3_5_moe/eplb_maps/). In a layer the map
    # covers, each EP rank keeps its contiguous experts as its first slots and adds the map's replica slots (one weight
    # tensor; decode uses the contiguous prefix), and takes its share of each replicated expert's tokens. Unset (default): off.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MAP": lambda: os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MAP") or None,
    # With VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MAP: only prefill steps of at least this many rows use the map.
    # Static EPLB only for sequences padded to at least this many tokens (b128 x ~1.5k pays; b128S's 64-token step does not).
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_TPAD": lambda: int(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_TPAD", "1024")
    ),
    # VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK only for sequences padded to at least this many tokens (else 256 rows).
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK_MIN_TPAD": lambda: int(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_MOE_BLOCK_MIN_TPAD", "1024")
    ),
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_ROWS": lambda: int(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_EPLB_MIN_ROWS", "8192")
    ),
    # Qwen3.5 bf16 MoE: a static permutation of the experts over the EP ranks (eplb_static.load_perm_map: a path, or a
    # file name under vllm_neuron/model/qwen3_5_moe/eplb_maps/), in the layers the map covers (none of them a static EPLB
    # layer). Applied at load time to the router's expert columns and the expert weights alike, so routing is unchanged
    # and decode runs as before; in prefill, it spreads the hot experts over the ranks (the slowest rank's MoE sets the
    # step: the other ranks wait for it in the MoE reduce-scatter). Unset (default): the contiguous placement.
    "VLLM_NEURON_BACKEND_QWEN35_EXPERT_PERM_MAP": lambda: os.getenv("VLLM_NEURON_BACKEND_QWEN35_EXPERT_PERM_MAP") or None,
    # Qwen3.5 debug: a directory. get_mrope_input_positions writes each prompt's token ids and M-RoPE positions to a
    # JSON file there, for a comparison against the HF processor. Unset: no dump.
    "VLLM_NEURON_BACKEND_QWEN35_MROPE_DUMP_DIR": lambda: os.getenv("VLLM_NEURON_BACKEND_QWEN35_MROPE_DUMP_DIR") or None,
    # KV admission by request length (default off). A running request holds the KV of its own prompt plus max_tokens
    # (at most max_model_len). The next request counts as max_model_len. Off: each request counts as max_model_len.
    # Qwen3.5 per-channel FP8 experts: decode MoE in nkilib moe_block_tkg FP8 row quantization (default on). 0: the XLA
    # dequantization path (_routed_decode_fp8).
    # Qwen3.5 DeltaNet decode with one key head and several value heads per rank in deltanet_decode_kernel_mh (default
    # on). 0: the XLA path.
    "VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_MH": lambda: os.getenv(
        "VLLM_NEURON_BACKEND_QWEN35_DELTANET_DECODE_MH", "1") == "1",
    # Qwen3.5 FP8 per-channel experts at EP, LNC 2, decode: moe_stream_decode_kernel (every local expert streamed in a
    # fixed order on static DMA descriptors, up to 256 rows a call) instead of nkilib moe_block_tkg. trn2 one rank of
    # 122B EP16: 0.785 -> 0.353 ms a layer at 64 rows, 2.00 -> 0.67 ms at 256 rows. Default on; set 0 to disable.
    "VLLM_NEURON_BACKEND_QWEN35_MOE_STREAM_DECODE": lambda: os.getenv(
        "VLLM_NEURON_BACKEND_QWEN35_MOE_STREAM_DECODE", "1") == "1",
    # Qwen3.5 decode attention with KV data parallelism (attn_kvdp.py): the ranks that share a KV head each attend for
    # 1 / num_kv_replicas of the rows with all query heads of the head (in-kernel all-to-all). Default off.
    "VLLM_NEURON_BACKEND_QWEN35_DECODE_KVDP": lambda: os.getenv(
        "VLLM_NEURON_BACKEND_QWEN35_DECODE_KVDP", "0") == "1",
    # Qwen3.5 decode (the DeltaNet mh path, the streaming MoE path and the attention o_proj): all-reduce the layer
    # partials in bf16 (half the bytes) instead of fp32. The sums round in bf16, as LAYER_AR_BF16 of the layer kernels.
    # Default on; set 0 for fp32 all-reduces.
    "VLLM_NEURON_BACKEND_QWEN35_DECODE_AR_BF16": lambda: os.getenv(
        "VLLM_NEURON_BACKEND_QWEN35_DECODE_AR_BF16", "1") == "1",
    # Release the free NeuronCachingAllocator blocks after the warm-up (default on). 0: keep them.
    "VLLM_NEURON_BACKEND_EMPTY_CACHE_AFTER_WARMUP": lambda: os.getenv(
        "VLLM_NEURON_BACKEND_EMPTY_CACHE_AFTER_WARMUP", "0") == "1",
    "VLLM_NEURON_BACKEND_QWEN35_FP8_MOE_TKG": lambda: os.getenv("VLLM_NEURON_BACKEND_QWEN35_FP8_MOE_TKG", "1") == "1",
    "VLLM_NEURON_BACKEND_KV_ADMIT_BY_REQUEST_LEN": lambda: os.getenv(
        "VLLM_NEURON_BACKEND_KV_ADMIT_BY_REQUEST_LEN", "0") == "1",
    # Qwen3.5 bf16 stack default: 0 turns off every unset bf16 switch (bf16_switch), so the model runs the torch
    # path. Use it with a toolchain that rejects the stack's LNC-1 kernels at LNC 2. Unset: the bf16 checkpoint
    # default (on). An explicit per-switch value still wins.
    "VLLM_NEURON_BACKEND_QWEN35_BF16_STACK": lambda: maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_BF16_STACK")),
    # Qwen3.5 MoE multimodal: run the vision tower in fp32 (bf16 checkpoint weights cast to fp32, torch attention).
    # On by default: the bf16 tower is ~as far from HF fp32 as HF bf16 (cosine 0.9988 on a 972-token image).
    "VLLM_NEURON_BACKEND_QWEN35_VISION_FP32": lambda: maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_VISION_FP32")) is not False,
    # Qwen3.5 MoE: compute the LM head in fp32 (fp32 hidden rows x the bf16 weight cast to fp32 -> fp32 logits). The
    # bf16 logits have a 0.125 step at |logit| 16..32, which makes ties in the greedy argmax. On by default.
    "VLLM_NEURON_BACKEND_QWEN35_LM_HEAD_FP32": lambda: maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_LM_HEAD_FP32")) is not False,
    # Qwen3.5 debug: a directory. TP rank 0 writes the merged vision embeddings of each image (read back from the
    # encoder cache) and the image grid to a .pt file there, for a comparison against the HF vision tower. Unset: no dump.
    "VLLM_NEURON_BACKEND_QWEN35_VISION_DUMP_DIR": lambda: os.getenv("VLLM_NEURON_BACKEND_QWEN35_VISION_DUMP_DIR") or None,
    # Qwen3.5 DeltaNet prefill: the causal depthwise conv1d (kernel 4) as shifted multiply-adds in fp32 on the token-major
    # rows (_causal_conv1d_shift) instead of nn.functional.conv1d on the channel-major transpose, which XLA lowers to
    # ~600 us per layer at 8192 rows on trn3. Same sums up to fp32 association. Off by default.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_CONV_SHIFT")) is True
    ),
    # Qwen3.5 sequence-parallel prefill (with VLLM_NEURON_BACKEND_QWEN35_MOE_FUSED_AR_PREFILL): between the layers each
    # TP rank holds T / TP rows of the residual stream; the mixer and MoE all-reduces become reduce-scatters and the normed
    # rows are all-gathered, so the residual adds and norms run on T / TP rows. Prefills of at least
    # VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP_MIN_ROWS rows (default 2048; a multiple of the TP size).
    # Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4 (model_bf16.bf16_switch); 1 or 0 forces it.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP")
    ),
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP_MIN_ROWS": lambda: int(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP_MIN_ROWS", "2048")
    ),
    # Qwen3.5 sequence-parallel prefill (VLLM_NEURON_BACKEND_QWEN35_PREFILL_SP): the shared expert runs on each TP rank's
    # own T / TP rows with a full (unsharded) copy of its weights, before the normed rows are all-gathered, and is added
    # after the MoE reduce-scatter (HF's routed + shared in bf16), instead of every rank running all T rows over its
    # 1 / TP of the intermediate. Costs the full shared-expert weights on every rank (24 MiB per layer).
    # Unset (None): on for the bf16 checkpoint, off for MXFP4 W4A4 (model_bf16.bf16_switch); 1 or 0 forces it.
    "VLLM_NEURON_BACKEND_QWEN35_PREFILL_SHARED_DP": lambda: maybe_convert_bool(
        os.getenv("VLLM_NEURON_BACKEND_QWEN35_PREFILL_SHARED_DP")
    ),
    # Skip dynamo guard evaluation on model forwards once the worker's warm-up has compiled every graph
    # (torch.compiler.set_stance(..., skip_guard_eval_unsafe=True)): only the guards that tell the compiled graphs
    # apart still run. Off by default: a shape that no warm-up compiled would not fail, it would run a wrong graph.
    "VLLM_NEURON_BACKEND_SKIP_GUARD_EVAL_AFTER_WARMUP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_SKIP_GUARD_EVAL_AFTER_WARMUP")) is True
    ),
    # Async scheduling: on a step whose requests are all new (prompts only, e.g. a batched prefill), skip the
    # materialize + re-prep that a declined device-future swap triggers. The inputs come from the prompts, so nothing
    # async-sampled can be stale. Off by default.
    "VLLM_NEURON_BACKEND_ASYNC_SKIP_NEW_REQ_REPREP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_BACKEND_ASYNC_SKIP_NEW_REQ_REPREP")) is True
    ),
    "VLLM_NEURON_QWEN3_INTREE_MLP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_QWEN3_INTREE_MLP")) is not False
    ),
    "VLLM_NEURON_QWEN3_SP_A2A": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_QWEN3_SP_A2A")) is not False
    ),
    # Read in every API worker at startup, so an unusual spelling must not raise.
    "VLLM_NEURON_API_SERVER_REUSEPORT": lambda: optional_perf_bool(
        "VLLM_NEURON_API_SERVER_REUSEPORT", True
    ),
    # Gather the fused sampling tail's rows with ONE all_gather over the 128-rank lm_head TP group,
    # in place of all_gather[TP=8] in the giga-kernel followed by all_gather[lm_head_dp=16].
    "VLLM_NEURON_TAIL_FLAT_ROW_GATHER": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_TAIL_FLAT_ROW_GATHER")) or False
    ),
    # Build the decode attention mask in torch, because gen_mask_tkg_hbm gives NaN
    # logits on the packed-FP8 QK-swap path (NKI-1460). Off by default.
    "VLLM_NEURON_ATTN_MASK_TORCH": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_ATTN_MASK_TORCH")) or False
    ),
    # Skip prefill warmup/compilation without requiring kv-transfer-config.
    # Useful for decode-only profiling workflows.
    "VLLM_NEURON_SKIP_PREFILL_WARMUP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_SKIP_PREFILL_WARMUP")) or False
    ),
    # Skip both prefill and decode (language-model) warmup without requiring a
    # transfer config. Used by EPD vision-only (VE) pools, which have no
    # language model (mirrors the prefill/decode levers).
    "VLLM_NEURON_SKIP_PREFILL_DECODE_WARMUP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_SKIP_PREFILL_DECODE_WARMUP")) or False
    ),
    # Skip encoder warmup without requiring a transfer config. Used by
    # EPD language-only (PD) pools, which have no encoder.
    "VLLM_NEURON_SKIP_ENCODER_WARMUP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_SKIP_ENCODER_WARMUP")) or False
    ),
    # Skip decode warmup/compilation without requiring kv-transfer-config.
    # Useful for prefill-only profiling workflows.
    "VLLM_NEURON_SKIP_DECODE_WARMUP": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_SKIP_DECODE_WARMUP")) or False
    ),
    # Wrap decode warmup in an NRT profile capture. Warmup drives the decode
    # NEFF on-device with synthetic inputs, so this reliably records the decode
    # kernel's execution into the neuron_profiler output_dir (a /start_profile
    # window around `vllm bench serve` can miss it and produce an empty NTFF).
    # Requires --profiler-config '{"profiler":"cuda"}' + additional-config
    # neuron_profiler.output_dir.
    "VLLM_NEURON_PROFILE_WARMUP_DECODE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_PROFILE_WARMUP_DECODE")) or False
    ),
    # Force the STATIC FP8 (non-MX) attention path on TRN3 even when STATIC_MX
    # kernels are available (llama3 factory escape hatch).
    "VLLM_NEURON_FORCE_STATIC_FP8": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_FORCE_STATIC_FP8")) or False
    ),
    # ================== Snapshot Capture Variables ==================
    # Master switch for NRT-boundary input snapshot capture; off by default.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_ENABLE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_ENABLE"))
        or False
    ),
    # Comma-separated 0-based call indices to capture (-1 = all); unset selects
    # the first post-warmup call.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_AT_CALL": lambda: os.getenv(
        "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_AT_CALL", None
    ),
    # Comma-separated generated-token indices to capture (decode only); the
    # forward whose inputs *produce* the token is captured. Unset disables it.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_TOKEN": lambda: os.getenv(
        "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_TOKEN", None
    ),
    # Comma-separated request_ids to capture; fires on any forward whose batch
    # contains the request. Matched against the caller's base id, ignoring the
    # unique suffix vLLM appends. Unset disables it.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_REQUEST": lambda: os.getenv(
        "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_CAPTURE_REQUEST", None
    ),
    # Hard cap on captured calls per process, so a broad rule cannot fill disk
    # or stall the engine. Defaults to 4; a non-positive or malformed override
    # falls back to that default.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_MAX_CAPTURES": lambda: os.getenv(
        "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_MAX_CAPTURES", "4"
    ),
    # Comma-separated tp_rank set to capture; unset captures all ranks (each
    # worker writes its own global-rank directory). Filtered on tp_rank, so
    # with DP>1 a value selects that tp position in every DP group.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_RANKS": lambda: os.getenv(
        "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_RANKS", None
    ),
    # On-disk artifact format the serialize op writes for each tensor{i}:
    # "pt" (pickled, any dtype) or "npy" (raw element bytes, value-preserving;
    # bf16/fp8 stored as |V2/|V1). "npy" pulls in a numpy read dependency on
    # replay. Defaults "pt". Validated against the write_tensors op's accepted
    # formats, so an unsupported value fails at startup.
    "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_FORMAT": lambda: os.getenv(
        "VLLM_NEURON_RUNTIME_INPUT_SNAPSHOT_FORMAT", "pt"
    ),
    # Explicit instance-family override. When set, get_instance_family()
    # returns this verbatim instead of resolving from the sysfs product_name
    # (which defaults any trn3* to trn3pds and any trn2* to trn2).
    "VLLM_NEURON_EFA_INSTANCE_FAMILY": lambda: os.getenv(
        "VLLM_NEURON_EFA_INSTANCE_FAMILY", ""
    ),
    # Directory where per-engine compile-artifact ledgers and manifests are
    # written. Returns the raw configured value: a path enables the feature,
    # while None (unset) or "" (empty) disables it.
    "VLLM_NEURON_MANIFEST_DIR": lambda: os.getenv("VLLM_NEURON_MANIFEST_DIR"),
    # Emit the compiler's OWN DMA order for the GPT-OSS giga-kernel decode graph, as a
    # constraint JSON, instead of applying one.
    "VLLM_NEURON_MEGA_DMA_ORDER_DERIVE": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_MEGA_DMA_ORDER_DERIVE")) or False
    ),
    # Path of a DMA-order constraint JSON to apply to that graph. Unset or "" applies none.
    "VLLM_NEURON_MEGA_DMA_ORDER_CONSTRAINTS_FILE": lambda: os.getenv(
        "VLLM_NEURON_MEGA_DMA_ORDER_CONSTRAINTS_FILE"
    ),
    # Pair the DMA-order constraint file with the BIR SBUF allocator, so the pass reads the
    # file's own ``sbuf_alloc_limit``. ON by default; set the variable to 0 to turn it off.
    "VLLM_NEURON_MEGA_SBUF_ALLOC": lambda: (
        maybe_convert_bool(os.getenv("VLLM_NEURON_MEGA_SBUF_ALLOC")) is not False
    ),
    # Marker of a c512 or c1024 giga-kernel decode server: the variant on every process of that
    # server, else unset. vllm_neuron/__init__.py reads it before the first kernel import, and
    # MegaDecodeRunner raises when it does not agree with neuron_config.gk_variant.
    "VLLM_NEURON_MEGA_GIGA": lambda: os.getenv("VLLM_NEURON_MEGA_GIGA"),
}


def _force_attn_tkg_no_swap() -> None:
    """nkilib's attention_tkg QK-swap MM1 path (packed FP8 KV) has a
    vector-DGE out-of-bounds defect that swap-on/off testing has not fully
    cleared. Kept off unconditionally rather than gated by a vllm_neuron
    flag, so no CI manifest/config has to opt in.

    nkilib's attention_tkg reads NKILIB_EXPERIMENTAL_ATTN_TKG_NO_SWAP as a
    module-level constant the moment attention_tkg_utils is first imported,
    before any vLLM CLI arg or NeuronConfig is parsed. That import happens
    while vllm_neuron/model/registry.py loads the model modules (which import
    attention_decode -> attention_tkg_utils), so setting the flag from any
    model's own code, or from anywhere reachable only after the registry
    loads, is always too late. This module is imported at the top of
    vllm_neuron/__init__.py, before vllm_neuron.model.registry is ever
    touched, so this is the earliest point in this package where the write is
    guaranteed to land before that import chain.

    setdefault keeps an explicit value from the environment for every engine
    except one. The GPT-OSS decode giga-kernel is correct only on the kernel's
    default QK-swap path, so NeuronPlatform.check_and_update_config always sets
    the variable to "0" for that engine before its worker processes start. An
    explicit "1" from the environment does not reach the giga-kernel decode.
    """
    os.environ.setdefault("NKILIB_EXPERIMENTAL_ATTN_TKG_NO_SWAP", "1")


_force_attn_tkg_no_swap()


def set_unsafe_fp8fncast_for_target() -> None:
    """Set ``UNSAFE_FP8FNCAST=1`` on Trn2, before the process traces a kernel.

    Trn2 has only the legacy FP8 type. Without ``UNSAFE_FP8FNCAST``, NKI cannot
    compile a kernel that has a ``torch.float8_e4m3fn`` operand on Trn2. Trn3
    uses the OCP FP8 type natively, and on Trn3 the variable puts legacy FP8 in
    the graph. So set the variable on Trn2 only.

    ``vllm_neuron/__init__.py`` calls this function at package import, so each
    process that imports vLLM Neuron gets the value before its first kernel
    trace. The NKI bridge reads the variable at each call. Child processes, for
    example trace forks and compiler subprocesses, inherit the value. Without FP8 tensors, the variable has no effect, so the function
    does not check for FP8. Lite applies the same rule to the compiler flag
    ``--experimental-unsafe-fp8e4m3fn-as-fp8e4m3``.

    The function does not change a value that the user sets. It does nothing
    if the host has no Neuron device and no ``NEURON_PLATFORM_TARGET_OVERRIDE``,
    if Lite is not installed, or if Lite cannot detect the platform.

    Example:
        >>> from vllm_neuron import envs
        >>> envs.set_unsafe_fp8fncast_for_target()  # doctest: +SKIP
    """
    if "UNSAFE_FP8FNCAST" in os.environ:
        return
    if "NEURON_PLATFORM_TARGET_OVERRIDE" not in os.environ and not glob.glob(
        "/dev/neuron*"
    ):
        # Without a device or an override, the platform probe only logs runtime errors.
        return
    try:
        # Lite reads NEURON_PLATFORM_TARGET_OVERRIDE first, then asks the runtime.
        from libtorch_neuronx_lite.utils.utils import get_platform_target
    except ImportError:
        # Without Lite, this process traces no NKI kernel.
        return
    try:
        target = get_platform_target()
    except Exception:
        # Keep the environment if the platform is not known. The except clause is
        # broad because a probe failure must not stop the caller.
        return
    if target.startswith("trn2"):
        os.environ["UNSAFE_FP8FNCAST"] = "1"
        logger.info(
            "vLLM Neuron set UNSAFE_FP8FNCAST=1 for %s. This target has only the "
            "legacy FP8 type.",
            target,
        )


def set_nki_cache_urls_default() -> None:
    """Set the Lite default NKI cache URLs at package import.

    Each process resolves an NKI kernel path ``{nki_cache}/...`` from its own
    ``NKI_COMPILE_CACHE_URL``, so the compiler process and the tracing process must
    get the same value. A value that the user sets is kept.
    """
    try:
        from libtorch_neuronx_lite.envs import default_nki_cache_urls
    except ImportError:
        return
    default_nki_cache_urls()


def __getattr__(name: str) -> Any:
    """
    Gets environment variables lazily.

    Falls through to libtorch_neuronx_lite.envs for NEURON_LIBTORCH_* names
    so callers can access libtorch env vars via this module.

    Args:
        name: Name of the environment variable to retrieve

    Returns:
        Value of the environment variable (type depends on variable)

    Raises:
        AttributeError: If environment variable name is not defined

    Examples:
        >>> import vllm_neuron.envs as envs
        >>> cpu_mode = envs.VLLM_NEURON_CPU_MODE  # Returns bool
        >>> log_level = envs.VLLM_NEURON_LOG_LEVEL  # Returns str
        >>> envs.VLLM_NEURON_NONEXISTENT  # Raises AttributeError
    """
    if name in environment_variables:
        return environment_variables[name]()
    if name.startswith("NEURON_LIBTORCH_"):
        import libtorch_neuronx_lite.envs as libtorch_envs

        return getattr(libtorch_envs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """
    Return list of available environment variables.

    Returns:
        List of all defined environment variable names

    Examples:
        >>> import vllm_neuron.envs as envs
        >>> variables = dir(envs)
        >>> 'VLLM_NEURON_CPU_MODE' in variables
        True
    """
    return list(environment_variables.keys())


def is_set(name: str) -> bool:
    """
    Check if an environment variable is explicitly set.

    Args:
        name: Name of the environment variable to check

    Returns:
        True if environment variable is explicitly set, False otherwise

    Raises:
        AttributeError: If environment variable name is not defined

    Examples:
        >>> import os
        >>> import vllm_neuron.envs as envs
        >>> os.environ['VLLM_NEURON_CPU_MODE'] = '1'
        >>> envs.is_set('VLLM_NEURON_CPU_MODE')
        True
        >>> envs.is_set('VLLM_NEURON_LOG_LEVEL')  # Not set, uses default
        False
        >>> envs.is_set('VLLM_NEURON_NONEXISTENT')  # Raises AttributeError
    """
    if name in environment_variables:
        return name in os.environ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@functools.lru_cache
def _valid_backend_values() -> tuple[str, ...]:
    """Return the route names that VLLM_NEURON_BACKEND accepts.

    The names come from `vllm_neuron.backend.NeuronBackend`, which is the one
    definition of the routes. A second copy of the names here can drift from
    that enum, so this function reads the enum instead.

    The import is local, because the `vllm_neuron` package imports this module.
    A module-level import makes an import cycle.

    Returns:
        The accepted values of VLLM_NEURON_BACKEND, in lower case.

    Examples:
        >>> import vllm_neuron.envs as envs
        >>> envs._valid_backend_values()
        ('vllm_neuron', 'neuron_native')
    """
    from vllm_neuron.backend import NeuronBackend

    return tuple(member.value.lower() for member in NeuronBackend)


# Short names that also select a route. `ci/dispatch.py` accepts the same 2
# aliases in `canonical_backend`, and `ci/buildspec/pre-build.sh` rewrites
# `neuron_native` to `neuron` for the image tag. That build alias reaches the
# container, because `Dockerfile.plugin` copies it into VLLM_NEURON_BACKEND. So
# this module must accept `neuron`, or a native image warns and takes the other
# route. Keep this map equal to `_BACKEND_ALIASES` in `ci/dispatch.py`.
_BACKEND_ALIASES = {"neuron": "neuron_native", "nxdi": "vllm_neuron"}


def _canonical_backend(value: str) -> str:
    """Return the route that a VLLM_NEURON_BACKEND value names.

    An alias maps to its route. Any other value passes through, so the caller
    still sees an invalid value and can warn about it.

    Args:
        value: The value of VLLM_NEURON_BACKEND, in lower case.

    Returns:
        The route name, or the value itself when the value is not an alias.

    Examples:
        >>> import vllm_neuron.envs as envs
        >>> envs._canonical_backend("neuron")
        'neuron_native'
        >>> envs._canonical_backend("nxdi")
        'vllm_neuron'
        >>> envs._canonical_backend("neuron_native")
        'neuron_native'
        >>> envs._canonical_backend("neuron_libtorch")
        'neuron_libtorch'
    """
    return _BACKEND_ALIASES.get(value, value)


@functools.lru_cache
def _warn_invalid_backend(value: str) -> None:
    """Write one warning for an invalid VLLM_NEURON_BACKEND value.

    `functools.lru_cache` holds the values that already got a warning, so each
    distinct value gets one warning only. This matters because some callers run
    `is_native_backend()` for each step, and one of them is a per-test fixture.
    A warning on every call floods the log.

    A test that asserts on the warning must call
    `envs._warn_invalid_backend.cache_clear()` first.

    Args:
        value: The invalid value of VLLM_NEURON_BACKEND, in lower case.

    Examples:
        >>> import vllm_neuron.envs as envs
        >>> envs._warn_invalid_backend.cache_clear()
        >>> envs._warn_invalid_backend("neuron_libtorch")
    """
    logger.warning(
        "VLLM_NEURON_BACKEND='%s' is not a valid route. The native route runs "
        "now. Set VLLM_NEURON_BACKEND to one of %s, or to an alias of %s. To "
        "use the default native route, remove the variable.",
        value,
        ", ".join(repr(name) for name in _valid_backend_values()),
        ", ".join(repr(name) for name in sorted(_BACKEND_ALIASES)),
    )


def is_native_backend() -> bool:
    """Return True for the native route.

    The native route is the default. Only VLLM_NEURON_BACKEND=vllm_neuron and
    its alias `nxdi` select the XLA route, which is on the deprecation path.

    This function accepts the 2 aliases of `_BACKEND_ALIASES`, so `neuron`
    selects the native route. A native image carries `VLLM_NEURON_BACKEND=neuron`
    in its own environment, because the build normalizes the route name for the
    image tag. Without the alias that image warns and then takes the XLA route.

    This function writes a warning for a value that is not a route and not an
    alias, because a silent fallback hides the mistake. One example is a
    `torch.compile` backend name such as `neuron_libtorch`. An unknown value
    gets the default route. `vllm_neuron.backend.get_backend()` rejects such a
    value, but the plugin entry point does not call that function, so this
    check is the only one that runs.

    Returns:
        True for the native route. False for the XLA route.

    Examples:
        >>> import os
        >>> import vllm_neuron.envs as envs
        >>> os.environ['VLLM_NEURON_BACKEND'] = 'neuron_native'
        >>> envs.is_native_backend()
        True
        >>> os.environ['VLLM_NEURON_BACKEND'] = 'vllm_neuron'
        >>> envs.is_native_backend()
        False
        >>> os.environ['VLLM_NEURON_BACKEND'] = 'neuron'
        >>> envs.is_native_backend()
        True
        >>> del os.environ['VLLM_NEURON_BACKEND']
        >>> envs.is_native_backend()
        True
    """
    value = os.getenv("VLLM_NEURON_BACKEND", "").lower()
    if not value:
        return True
    route = _canonical_backend(value)
    if route not in _valid_backend_values():
        _warn_invalid_backend(value)
        return True
    return route == "neuron_native"


def get_compile_backend_name() -> str:
    """Return the torch.compile backend name.

    The native route registers lite's backend on demand and returns its name.
    That name is intentionally not "neuron": "neuron" stays reserved for the
    torch_neuronx package so a separate install keeps upstream semantics.
    The XLA route uses "neuron_libtorch", registered at lite import.
    """
    if is_native_backend() and not environment_variables["VLLM_NEURON_CPU_MODE"]():
        from libtorch_neuronx_lite.compile.native_backend import register

        # register() is idempotent: repeated calls return the same name
        # without re-registering, so calling it from this getter is safe.
        return register()
    return "neuron_libtorch"


# The guard filter that each VLLM_NEURON_PRECOMPILE_GUARD_FILTER value selects.
# The value maps to a torch.compiler function name.
_GUARD_FILTERS: dict[str, str] = {
    "portable": "keep_portable_guards_unsafe",
    "skip_all": "skip_all_guards_unsafe",
}


def get_precompile_guard_filter_fn() -> Optional[Callable]:
    """Return the torch.compile guard filter. Return None to keep every guard.

    VLLM_NEURON_PRECOMPILE_GUARD_FILTER selects the filter. "off" or "" keeps
    every guard. "portable" keeps the tensor-metadata, dynamic-shape and
    global-context guards. "skip_all" drops every guard. A filter makes the
    warm start faster, because torch pickles fewer guards.

    A filter that drops the shape guards is NOT safe. Dynamo selects a compiled
    entry by running that entry's guards, so an empty guard set matches every
    call and the first installed entry answers all of them: a 256-token prefill
    then executes the 128-token graph. Warmup running every shape bucket
    populates the entries; it does not make dispatch choose among them. Prefer
    "portable", which keeps the tensor-metadata and dynamic-shape guards.

    Examples:
        >>> if (fn := get_precompile_guard_filter_fn()) is not None:
        ...     compile_options = {"guard_filter_fn": fn}
    """
    value = environment_variables["VLLM_NEURON_PRECOMPILE_GUARD_FILTER"]()
    if value in ("", "off"):
        return None

    name = _GUARD_FILTERS.get(value)
    if name is None:
        logger.warning(
            "VLLM_NEURON_PRECOMPILE_GUARD_FILTER='%s' is not a valid filter. "
            "Every guard is kept. Set the variable to 'off', or to one of %s.",
            value,
            sorted(_GUARD_FILTERS),
        )
        return None

    import torch

    filter_fn = getattr(torch.compiler, name, None)
    if filter_fn is None:
        logger.warning(
            "torch.compiler.%s is not available in torch %s. Every guard is "
            "kept. Upgrade torch, or set "
            "VLLM_NEURON_PRECOMPILE_GUARD_FILTER=off.",
            name,
            torch.__version__,
        )
        return None

    logger.info("torch.compile drops guards with torch.compiler.%s", name)
    return filter_fn


def get_dist_backend() -> str:
    """Return the world process group's backend, which is Gloo on every route.

    Neuron model-parallel groups do not come from here; they hardcode Gloo in
    neuron_parallel_state.py. Collectives are traced into the NEFF rather than
    dispatched at runtime, so no route needs a "neuron" process group -- and
    asking for one would initialize the Neuron runtime, which a driverless
    compile host does not have.
    """
    return "gloo"


def get_kv_headroom_env() -> str | None:
    """Return the explicit headroom variable for either backend.

    An unset reserve keeps the memory-utilization and fractional-cap policy.
    Native, XLA, and CPU use the same variable. Zero enables headroom sizing.

    Returns:
        The active variable name, or None for fractional-cap sizing.

    Examples:
        >>> get_kv_headroom_env()  # doctest: +SKIP
        'VLLM_NEURON_RESERVED_HEADROOM_GIB'
    """
    module = sys.modules[__name__]
    if module.VLLM_NEURON_RESERVED_HEADROOM_GIB is not None:
        return "VLLM_NEURON_RESERVED_HEADROOM_GIB"
    return None


def get_neuron_compile_cache_dir() -> str:
    """Return the local compile cache directory derived from VLLM_CACHE_ROOT.

    If ``VLLM_CACHE_ROOT`` is explicitly set by the user, returns
    ``$VLLM_CACHE_ROOT/neuron/compile_cache`` unconditionally — the user's
    explicit choice is always respected.

    If ``VLLM_CACHE_ROOT`` is not set (default ``~/.cache/vllm``), probes
    the home directory filesystem type.  On multi-node clusters,the home directory
    can be NFS-mounted, which is incompatible with FileLock semantics.  In that case
    the function falls back to ``/tmp/vllm_neuron_wdir_$USER/neuron/compile_cache`` and logs a warning.

    Returns:
        str: Absolute path to the local Neuron compile cache directory.

    Examples:
        >>> import os
        >>> os.environ["VLLM_CACHE_ROOT"] = "/tmp/my_cache"
        >>> get_neuron_compile_cache_dir()
        '/tmp/my_cache/neuron/compile_cache'
    """
    # Cache by VLLM_CACHE_ROOT so the FS probe + NFS-fallback warning only
    # runs once per cache root per process.
    return _resolve_neuron_cache_subdir(
        os.environ.get("VLLM_CACHE_ROOT"), "neuron/compile_cache"
    )


@functools.lru_cache
def _resolve_neuron_cache_subdir(cache_root_override: Optional[str], leaf: str) -> str:
    """Resolve ``<cache_root>/<leaf>``, honoring VLLM_CACHE_ROOT with an NFS fallback.

    An explicit ``VLLM_CACHE_ROOT`` is honored unconditionally. Otherwise the
    default home location is used, with a ``/tmp`` fallback when home is on a
    remote filesystem (NFS or Lustre), which is incompatible with FileLock. The
    result is cached per (override, leaf), so the FS probe runs once each.
    """
    if cache_root_override is not None:
        return os.path.join(cache_root_override, leaf)

    # Probe ~ (guaranteed to exist), not ~/.cache/vllm (may not exist yet).
    if _path_is_remote_filesystem(os.path.expanduser("~")):
        fallback = os.path.join(os.path.expandvars("/tmp/vllm_neuron_wdir_$USER"), leaf)
        logger.warning(
            "Default cache path ~/.cache/vllm/%s is on a remote filesystem "
            "(NFS or Lustre). Falling back to %s.",
            leaf,
            fallback,
        )
        return fallback

    return os.path.join(os.path.expanduser("~/.cache/vllm"), leaf)


def _path_is_remote_filesystem(path: str) -> bool:
    """Return True if *path* is on a remote filesystem (NFS or Lustre).

    Args:
        path: An existing filesystem path to check.

    Returns:
        bool: True if the filesystem is NFS (any variant) or Lustre
        (including FSx for Lustre), False otherwise.
    """
    result = subprocess.check_output(
        ["stat", "-f", "-c", "%T", path],
        stderr=subprocess.STDOUT,
        text=True,
    )
    fs_type = result.strip().lower()
    return fs_type.startswith("nfs") or fs_type == "lustre"


def get_neuron_snapshot_dir() -> str:
    """Return the snapshot bundle root, derived like the compile cache dir.

    Snapshots reference the HLO/NEFF that live under the compile cache, so they
    resolve off the same ``VLLM_CACHE_ROOT`` base and inherit the same NFS/Lustre
    fallback. The two trees sit side by side (``neuron/compile_cache`` and
    ``neuron/snapshots``) under one root.

    Examples:
        >>> import os
        >>> os.environ["VLLM_CACHE_ROOT"] = "/tmp/my_cache"
        >>> get_neuron_snapshot_dir()
        '/tmp/my_cache/neuron/snapshots'
    """
    return _resolve_neuron_cache_subdir(
        os.environ.get("VLLM_CACHE_ROOT"), "neuron/snapshots"
    )


def get_neuron_torch_compile_cache_dir() -> str:
    """Return the TorchInductor cache root under ``VLLM_CACHE_ROOT``.

    The TorchInductor cache holds the FX-level artifacts of ``torch.compile``.
    It sits beside ``neuron/compile_cache`` and ``neuron/snapshots`` under one
    ``VLLM_CACHE_ROOT``. This function returns the shared root only. The caller
    adds the per-configuration and per-rank sub-path. See
    ``vllm_neuron/vllm/inductor_cache.py``.

    Returns:
        str: Absolute path to the TorchInductor cache root.

    Examples:
        >>> import os
        >>> os.environ["VLLM_CACHE_ROOT"] = "/tmp/my_cache"
        >>> get_neuron_torch_compile_cache_dir()
        '/tmp/my_cache/neuron/torch_compile'
    """
    return _resolve_neuron_cache_subdir(
        os.environ.get("VLLM_CACHE_ROOT"), "neuron/torch_compile"
    )
