"""Expert FFN compute strategies: numpy reference vs C kernel.

Both consume the *raw* expert blob and a hidden vector, returning the expert's
SwiGLU output. Keeping this separate from the pager means the same source bytes
can be fed to an FPGA/DRAM-die PUD backend later without touching the forward pass.
"""
from __future__ import annotations

import numpy as np

from .. import kernels
from ..config import ModelConfig
from ..store.codec import decode_expert, expert_views


def _silu(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), -60.0, 60.0)
    return x / (1.0 + np.exp(-x))


def _swiglu_arrays(w1, w3, w2, x) -> np.ndarray:
    gate = w1 @ x
    up = w3 @ x
    return (w2 @ (_silu(gate) * up)).astype(np.float32)


class NumpyCompute:
    name = "numpy"

    def swiglu(self, cfg: ModelConfig, blob: bytes, x: np.ndarray) -> np.ndarray:
        fields = decode_expert(cfg, blob)
        return _swiglu_arrays(fields["w1"], fields["w3"], fields["w2"], x)


class KernelCompute:
    """Runs the C kernels when the dtype/layout allow it, numpy otherwise."""

    name = "kernel"

    def __init__(self, allow_fallback: bool = True):
        self.allow_fallback = bool(allow_fallback)
        self.used_kernel = 0
        self.used_fallback = 0
        self._numpy = NumpyCompute()

    def _kernel_eligible(self, cfg: ModelConfig) -> bool:
        if not kernels.available():
            return False
        if cfg.expert_dtype == "mxfp4":
            # C indexes scales per row; cols must be whole groups.
            return (cfg.hidden_size % kernels.GROUP_SIZE == 0
                    and cfg.moe_intermediate_size % kernels.GROUP_SIZE == 0)
        return cfg.expert_dtype == "fp32"

    def swiglu(self, cfg: ModelConfig, blob: bytes, x: np.ndarray) -> np.ndarray:
        if self._kernel_eligible(cfg):
            views = expert_views(cfg, blob)
            hidden = cfg.hidden_size
            inter = cfg.moe_intermediate_size
            if cfg.expert_dtype == "mxfp4":
                w1 = (views["w1"]["packed"], views["w1"]["scales"])
                w3 = (views["w3"]["packed"], views["w3"]["scales"])
                w2 = (views["w2"]["packed"], views["w2"]["scales"])
                out = kernels.swiglu_mxfp4(w1, w3, w2, x, hidden, inter)
            else:
                out = kernels.swiglu_fp32(
                    views["w1"]["weight"], views["w3"]["weight"],
                    views["w2"]["weight"], x, hidden, inter,
                )
            self.used_kernel += 1
            return out
        if not self.allow_fallback:
            raise RuntimeError(
                "C kernel unavailable for expert_dtype=%r (hidden=%d, inter=%d)"
                % (cfg.expert_dtype, cfg.hidden_size, cfg.moe_intermediate_size)
            )
        self.used_fallback += 1
        return self._numpy.swiglu(cfg, blob, x)


_DEFAULT = None


def default_compute():
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = NumpyCompute()
    return _DEFAULT


def choose_compute(cfg: ModelConfig, mode: str = "auto"):
    """mode: auto | c | numpy. 'c' fails loudly if the kernel cannot be used."""
    if mode == "numpy":
        return NumpyCompute()
    if mode not in ("auto", "c"):
        raise ValueError("unknown compute mode: %r" % (mode,))
    if mode == "c":
        compute = KernelCompute(allow_fallback=False)
        if not compute._kernel_eligible(cfg):
            raise RuntimeError(
                "requested --kernel c but the C kernel cannot serve "
                "expert_dtype=%r hidden=%d inter=%d; build it with "
                "scripts/build_kernels.sh or use --kernel numpy"
                % (cfg.expert_dtype, cfg.hidden_size, cfg.moe_intermediate_size)
            )
        return compute
    compute = KernelCompute(allow_fallback=True)
    if compute._kernel_eligible(cfg):
        return compute
    return NumpyCompute()
