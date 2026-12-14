"""Analytical cost model for a PUD-class processing-using-DRAM GEMV.

STATUS: MODEL ONLY. Every number below is produced by the closed-form
arithmetic from PudParams. It is not silicon, not a datasheet, and does not
claim to reproduce any specific DRAM part. What is falsifiable is the
arithmetic: given these parameters, this is the interface traffic, activation
latency, and lower-bound energy. Sweep the parameters to see sensitivity.

Core assumption: weights stay inside the DRAM die and are consumed by
sense-amp MAC hardware; only the activation vector crosses the host interface
in, and the result crosses out. The die-side arithmetic is a black box (see
docs/PUD_SPEC.md); this model charges it via mac_lanes, t_mac_ns, and e_mac_pj.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import ceil
from typing import Dict

from ..config import ModelConfig


@dataclass(frozen=True)
class PudParams:
    """Study configuration. Values are assumptions, not vendor data."""

    banks: int = 32
    rows_parallel: int = 8          # output rows accumulated per activation group
    mac_lanes: int = 64             # weight columns accumulated per MAC step
    t_rcd_ns: float = 45.0          # row activation latency
    t_mac_ns: float = 1.0           # one MAC step over mac_lanes columns
    t_rp_ns: float = 45.0           # precharge latency
    clock_ghz: float = 1.6
    bytes_in: int = 2               # bf16 activation element
    bytes_out: int = 4              # fp32 result element
    e_byte_pj: float = 20.0         # interface energy per byte (assumption)
    e_mac_pj: float = 0.0           # sense-amp MAC energy; 0 = unknown lower bound
    adc_bits: int = 32              # 32 = readout quantization disabled
    noise_sigma_rel: float = 0.0    # 0 = analog noise model disabled
    seed: int = 0

    def validate(self) -> None:
        for name in ("banks", "rows_parallel", "mac_lanes", "bytes_in", "bytes_out"):
            if int(getattr(self, name)) <= 0:
                raise ValueError("%s must be positive" % name)
        for name in ("t_rcd_ns", "t_mac_ns", "t_rp_ns", "clock_ghz"):
            if float(getattr(self, name)) <= 0:
                raise ValueError("%s must be positive" % name)
        if not (0 <= self.adc_bits <= 32):
            raise ValueError("adc_bits must be in [0, 32]")
        if self.noise_sigma_rel < 0:
            raise ValueError("noise_sigma_rel must be >= 0")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PudParams":
        allowed = set(asdict(cls()).keys())
        params = cls(**{k: v for k, v in data.items() if k in allowed})
        params.validate()
        return params

    def replaced(self, **overrides) -> "PudParams":
        params = replace(self, **overrides)
        params.validate()
        return params


@dataclass(frozen=True)
class GemvCost:
    rows: int
    cols: int
    groups: int
    mac_steps: int
    latency_ns: float
    cycles: int
    interface_bytes: int
    macs: int
    energy_pj: float

    def to_dict(self) -> dict:
        return asdict(self)


def gemv_cost(params: PudParams, rows: int, cols: int) -> GemvCost:
    params.validate()
    rows, cols = int(rows), int(cols)
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")
    mac_steps = ceil(cols / params.mac_lanes)
    rows_per_group = params.rows_parallel * params.banks
    groups = ceil(rows / rows_per_group)
    latency_ns = groups * (params.t_rcd_ns + mac_steps * params.t_mac_ns
                           + params.t_rp_ns)
    cycles = int(ceil(latency_ns * params.clock_ghz))
    interface_bytes = cols * params.bytes_in + rows * params.bytes_out
    macs = rows * cols
    energy_pj = interface_bytes * params.e_byte_pj + macs * params.e_mac_pj
    return GemvCost(rows=rows, cols=cols, groups=groups, mac_steps=mac_steps,
                    latency_ns=latency_ns, cycles=cycles,
                    interface_bytes=interface_bytes, macs=macs,
                    energy_pj=energy_pj)


def expert_cost(params: PudParams, hidden: int, inter: int) -> Dict[str, dict]:
    """Cost of one routed expert = w1(gate), w3(up), w2(down), summed sequentially."""
    fields = (("w1", inter, hidden), ("w3", inter, hidden), ("w2", hidden, inter))
    per: Dict[str, dict] = {}
    total = {"interface_bytes": 0, "latency_ns": 0.0, "cycles": 0,
             "macs": 0, "energy_pj": 0.0}
    for name, rows, cols in fields:
        cost = gemv_cost(params, rows, cols)
        per[name] = cost.to_dict()
        total["interface_bytes"] += cost.interface_bytes
        total["latency_ns"] += cost.latency_ns
        total["cycles"] += cost.cycles
        total["macs"] += cost.macs
        total["energy_pj"] += cost.energy_pj
    total["latency_ns"] = round(total["latency_ns"], 6)
    total["energy_pj"] = round(total["energy_pj"], 6)
    return {"per_gemv": per, "total": total}


def projection(cfg: ModelConfig, params: PudParams, tokens: int = 1) -> dict:
    """Per-token routed-expert projection vs the current paged weight traffic."""
    params.validate()
    per = expert_cost(params, cfg.hidden_size, cfg.moe_intermediate_size)
    routed = cfg.num_hidden_layers * cfg.num_experts_per_tok * tokens
    modeled_bytes = per["total"]["interface_bytes"] * routed
    baseline_bytes = cfg.expert_blob_bytes() * routed
    return {
        "params": params.to_dict(),
        "expert": per,
        "tokens": tokens,
        "routed_experts": routed,
        "modeled_interface_bytes": modeled_bytes,
        "baseline_expert_bytes": baseline_bytes,
        "interface_saving_x": baseline_bytes / max(1, modeled_bytes),
        "modeled_latency_ms": per["total"]["latency_ns"] * routed / 1e6,
        "modeled_energy_mj": per["total"]["energy_pj"] * routed / 1e9,
        "numerics": "analog_error_model" if (params.noise_sigma_rel > 0
                                             or params.adc_bits < 32) else "exact_reference",
    }
