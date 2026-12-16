# SPDX-License-Identifier: Apache-2.0
"""LM head logits in fp32 from bf16 operands with one NKI kernel (Qwen3_5MoeForCausalLM.lm_head_logits).

VLLM_NEURON_BACKEND_QWEN35_LM_HEAD_FP32 computes this rank's vocab shard as hidden.float() @ weight.float().t(), so that
the greedy argmax does not see the 0.125 step of bf16 logits. The graph then converts the [V, H] bf16 weight to fp32 and
transposes it at every step (on trn2 LNC2, 15520 x 3072: 381 MB read and 381 MB written on each core, 7.3 ms of a
114 ms 256-row decode step), and runs an fp32 matmul.

The weight holds bf16 values. The fp32 hidden rows are split into three bf16 terms, h = h1 + h2 + h3 (h1 = bf16(h),
h2 = bf16(h - h1), h3 = bf16(h - h1 - h2)): the three 8-bit significands hold the 24-bit fp32 significand. Each
bf16 x bf16 product is exact in fp32. The PE accumulates the products of the three terms in fp32 PSUM, and the kernel
keeps the sums in fp32 (no bf16 rounding of the logits). The result equals the fp32 matmul up to the order of the
fp32 sums (and the underflow of very small h3 terms). bf16 hidden rows use one term. The kernel makes the split in
SBUF: in the graph the compiler folds h - fp32(bf16(h)) to zero. The kernel reads a [H, V] copy of the weight that load_weights makes
one time (95 MB a rank in bf16), so no step transposes the weight.

The wrappers live outside model_bf16.py (its line count stays the same). VLLM_NEURON_BACKEND_QWEN35_LM_HEAD_KERNEL
(default on) selects the kernel; it is read here and not in envs.py, because an envs.py edit moves traced lines.
"""

import logging
import os

import nki.isa as nisa
import nki.language as nl
import torch

from vllm_neuron import envs
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

from .model_bf16 import Qwen3_5MoeForCausalLM

_P = 128
_NO = 512  # output columns of one PSUM bank (fp32)
_MAX_ROWS = 256

logger = logging.getLogger(__name__)
_ORIG_LOAD_WEIGHTS = Qwen3_5MoeForCausalLM.load_weights
_ORIG_LM_HEAD_LOGITS = Qwen3_5MoeForCausalLM.lm_head_logits


def lm_head_fp32_kernel(h, wt):
    """logits[r, v] = sum_k h[r, k] wt[k, v] with fp32 sums and fp32 output.

    Args:
        h: [R, K] hidden rows, fp32 (split into three bf16 terms in SBUF) or bf16 (one term). R <= 256, K a multiple
            of 128.
        wt: [K, V] bf16 transposed LM head shard.
    Returns:
        [R, V] fp32 logits. LNC2: each program computes one half of the vocab columns.
    """
    R, K = h.shape
    NT = 3 if h.dtype == nl.float32 else 1
    V = wt.shape[1]
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    KT = K // _P
    assert K % _P == 0 and R <= _MAX_ROWS, (R, K)
    vper = (V + NC - 1) // NC
    v_lo = pid * vper
    v_hi = min(V, v_lo + vper)
    ROW_TILES = [(r0, min(_P, R - r0)) for r0 in range(0, R, _P)]
    out = nl.ndarray((R, V), dtype=nl.float32, buffer=nl.shared_hbm)

    ident = nl.ndarray((_P, _P), dtype=nl.bfloat16, buffer=nl.sbuf)
    io_p = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(io_p, [[0, 1]], offset=0, channel_multiplier=1)
    io_f = nl.ndarray((_P, _P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(io_f, [[1, _P]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=ident, data=io_f, op0=nl.equal, operand0=io_p)

    # bf16 terms of the rows (h = h1 + h2 + h3 for fp32 rows), each as h^T in the K layout:
    # hT[t][:, s R + r] = term t of h[r, s 128 : (s + 1) 128] (PE transposes, exact for bf16)
    hT = [nl.ndarray((_P, KT * R), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(NT)]
    for r0, rt in ROW_TILES:
        terms = []
        if NT == 1:
            hb = nl.ndarray((rt, K), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=hb, src=h[r0:r0 + rt, :])
            terms.append(hb)
        else:
            rem = nl.ndarray((rt, K), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=rem, src=h[r0:r0 + rt, :])
            for t in range(NT):
                hb = nl.ndarray((rt, K), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=hb, src=rem, engine=nisa.engine.vector)
                terms.append(hb)
                if t < NT - 1:
                    back = nl.ndarray((rt, K), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=back, src=hb, engine=nisa.engine.vector)
                    nxt = nl.ndarray((rt, K), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=nxt, data1=rem, data2=back, op=nl.subtract, engine=nisa.engine.vector)
                    rem = nxt
        for t in range(NT):
            for s in range(KT):
                pt = nl.ndarray((_P, rt), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(pt, terms[t][:, s * _P:(s + 1) * _P], ident[0:rt, 0:rt])
                nisa.tensor_copy(dst=hT[t][:, s * R + r0:s * R + r0 + rt], src=pt)

    for v0 in range(v_lo, v_hi, _NO):
        nv = min(_NO, v_hi - v0)
        ps = [nl.ndarray((rt, nv), dtype=nl.float32, buffer=nl.psum) for _, rt in ROW_TILES]
        for s in range(KT):
            w = nl.ndarray((_P, nv), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=w, src=wt[s * _P:(s + 1) * _P, v0:v0 + nv])
            for ri, (r0, rt) in enumerate(ROW_TILES):
                for t in range(NT):
                    nisa.nc_matmul(ps[ri], hT[t][:, s * R + r0:s * R + r0 + rt], w)
        for ri, (r0, rt) in enumerate(ROW_TILES):
            o = nl.ndarray((rt, nv), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o, src=ps[ri], engine=nisa.engine.scalar if ri % 2 else nisa.engine.vector)
            nisa.dma_copy(dst=out[r0:r0 + rt, v0:v0 + nv], src=o)
    return out


def _kernel_on() -> bool:
    return os.environ.get("VLLM_NEURON_BACKEND_QWEN35_LM_HEAD_KERNEL", "1") != "0"


def _load_weights(self, *args, **kwargs):
    """The original load_weights, then a [H, V] bf16 copy of the LM head shard for lm_head_fp32_kernel."""
    result = _ORIG_LOAD_WEIGHTS(self, *args, **kwargs)
    lm = getattr(self, "lm_head", None)
    if (_kernel_on() and lm is not None and getattr(lm, "weight_layout", None) == "out_in" and lm.bias is None
            and lm.weight.dtype == torch.bfloat16 and lm.weight.shape[1] % _P == 0):
        w = lm.weight.detach()
        wt = w.cpu().t().contiguous().to(w.device)  # transpose on the CPU: one time, at load
        self.register_buffer("lm_head_wt", wt, persistent=False)
        logger.info("[lm_head] fp32 logits kernel on: [H, V] = %s bf16 weight copy", tuple(wt.shape))
    return result


def _lm_head_logits(self, hidden: torch.Tensor) -> torch.Tensor:
    wt = getattr(self, "lm_head_wt", None)
    use = (wt is not None and _kernel_on() and can_run_kernel(hidden)
           and envs.VLLM_NEURON_BACKEND_QWEN35_LM_HEAD_FP32 and self.on_device_sampling_config is not None
           and hidden.dtype in (torch.float32, torch.bfloat16) and hidden.dim() == 2
           and hidden.shape[0] <= _MAX_ROWS and hidden.shape[1] == wt.shape[0])
    if not use:
        return _ORIG_LM_HEAD_LOGITS(self, hidden)
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    return wrap_nki(lm_head_fp32_kernel)[get_logical_nc_config()](hidden.contiguous(), wt)


Qwen3_5MoeForCausalLM.load_weights = _load_weights
Qwen3_5MoeForCausalLM.lm_head_logits = _lm_head_logits
