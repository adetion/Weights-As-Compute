"""PUD-MODEL compute backend: same expert math, plus the analytical cost.

This plugs into the existing `ExpertSource`/compute seam, so a paged run can be
re-costed under the PUD interface model without touching the forward pass.

By default it is numerically identical to `NumpyCompute`: the weights still
cross the host interface in this software prototype, so the model output is
exact. The opt-in analog model (noise_sigma_rel > 0 or adc_bits < 32) perturbs
each GEMV to show sensitivity; those are illustrative model outputs, not
calibrated against any DRAM die.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import ModelConfig
from ..forward.compute import NumpyCompute, _silu
from ..store.codec import decode_expert
from .model import PudParams, expert_cost, gemv_cost

EXACT = "exact_reference"
ANALOG = "analog_error_model"


class PudModelCompute:
    """Cost accumulator that can also emulate first-order analog error.

    Each `swiglu` call charges three GEMVs (w1, w3, w2) against the PUD model
    and, unless disabled, adds readout noise / quantization before SwiGLU.
    """

    name = "pud_model"

    def __init__(self, params: Optional[PudParams] = None,
                 analog: Optional[bool] = None):
        self.params = params or PudParams()
        self.params.validate()
        if not (1 <= self.params.adc_bits <= 32):
            raise ValueError("analog ADC model needs 1 <= adc_bits <= 32")
        self.analog = (self.params.noise_sigma_rel > 0 or self.params.adc_bits < 32) \
            if analog is None else bool(analog)
        self.numerics = ANALOG if self.analog else EXACT
        self._rng = np.random.RandomState(int(self.params.seed))
        self.calls = 0
        self.gemv_calls = 0
        self.macs = 0
        self.interface_bytes = 0
        self.latency_ns = 0.0
        self.cycles = 0
        self.energy_pj = 0.0

    # -- analog error model -------------------------------------------------

    def _quantize(self, y: np.ndarray) -> np.ndarray:
        levels = 1 << int(self.params.adc_bits)
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak == 0.0:
            return y
        step = 2.0 * peak / levels
        return (np.round(y / step) * step).astype(np.float32)

    def _gemv(self, w: np.ndarray, x: np.ndarray) -> np.ndarray:
        y = w @ x
        if not self.analog:
            return y
        if self.params.noise_sigma_rel > 0:
            # First-order readout noise: proportional to the row/vector scale.
            sigma = (self.params.noise_sigma_rel
                     * np.linalg.norm(w, axis=1)
                     * float(np.linalg.norm(x)))
            y = y + (self._rng.standard_normal(y.shape) * sigma).astype(np.float32)
        if self.params.adc_bits < 32:
            y = self._quantize(y)
        return y.astype(np.float32)

    # -- compute seam -------------------------------------------------------

    def swiglu(self, cfg: ModelConfig, blob: bytes, x: np.ndarray) -> np.ndarray:
        hidden = int(cfg.hidden_size)
        inter = int(cfg.moe_intermediate_size)
        fields = decode_expert(cfg, blob)
        gate = self._gemv(fields["w1"], x)
        up = self._gemv(fields["w3"], x)
        out = self._gemv(fields["w2"], (_silu(gate) * up).astype(np.float32))

        self.calls += 1
        self.gemv_calls += 3
        self._charge(gemv_cost(self.params, inter, hidden))
        self._charge(gemv_cost(self.params, inter, hidden))
        self._charge(gemv_cost(self.params, hidden, inter))
        return out.astype(np.float32)

    def _charge(self, cost) -> None:
        self.macs += cost.macs
        self.interface_bytes += cost.interface_bytes
        self.latency_ns += cost.latency_ns
        self.cycles += cost.cycles
        self.energy_pj += cost.energy_pj

    def expert_interface_bytes(self, cfg: ModelConfig) -> int:
        return expert_cost(self.params, cfg.hidden_size,
                           cfg.moe_intermediate_size)["total"]["interface_bytes"]

    def stats(self) -> dict:
        return {
            "params": self.params.to_dict(),
            "numerics": self.numerics,
            "calls": self.calls,
            "gemv_calls": self.gemv_calls,
            "macs": self.macs,
            "interface_bytes": self.interface_bytes,
            "latency_ns": round(self.latency_ns, 6),
            "cycles": self.cycles,
            "energy_pj": round(self.energy_pj, 6),
        }


__all__ = ["PudModelCompute", "NumpyCompute", "EXACT", "ANALOG"]
