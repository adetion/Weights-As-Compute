"""Offload/latency arithmetic for the three MoE dataflows (model-only).

The baseline and both fused dataflows execute the *same* GEMVs on the same
command engines, so their compute time is identical. Only the bytes crossing
the interface and the on-die digital work differ. This module prices those
two terms and answers the falsifiable question behind S2/S3: at what link
bandwidth and at what digital cost does lower interface traffic turn into
lower latency?

I/O and die-side compute are either serialized (conservative: the host waits
for each transfer) or overlapped (optimistic: the link runs while the engines
work). Both are reported; nothing here is a measurement.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable

from .fusion import traffic_report
from .model import PudParams, gemv_cost
from .rtl_ref import CycleTiming
from .shapes import ExpertTopology
from .sim import _request_cycles

DEVICE_KERNELS = ("page_style", "expert_fused", "layer_fused")


@dataclass(frozen=True)
class LinkModel:
    """Host<->DRAM interface bandwidth. 1 GB/s == 1 byte/ns."""

    gbps: float

    def __post_init__(self) -> None:
        if self.gbps <= 0:
            raise ValueError("gbps must be positive")

    @property
    def bytes_per_ns(self) -> float:
        return float(self.gbps)

    def io_ns(self, byte_count: int) -> float:
        if byte_count < 0:
            raise ValueError("byte count must be >= 0")
        return byte_count / self.bytes_per_ns


@dataclass(frozen=True)
class DigitalCosts:
    """On-die digital arithmetic added by fusion.

    DEFAULTS ARE ASSUMPTIONS, not silicon numbers. They are swept and
    break-even thresholds are reported so a reader can substitute their own.
    """

    e_pj_per_op: float = 1.0
    t_ns_per_op: float = 0.1

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = "ASSUMPTION"
        return d


def chain_cycles(topo: ExpertTopology, timing: CycleTiming,
                 banks: int) -> int:
    return sum(_request_cycles(rows, cols, timing, banks)["cycles"]
               for _, rows, cols in topo.gemvs)


def compute_ns(topo: ExpertTopology, timing: CycleTiming,
               clock_ghz: float) -> float:
    """Engine time for every chain. Identical for all three dataflows."""
    if clock_ghz <= 0:
        raise ValueError("clock_ghz must be positive")
    total_cycles = chain_cycles(topo, timing, timing.banks) * topo.total_chains
    return total_cycles / clock_ghz


def digital_ops(topo: ExpertTopology, dataflow: str) -> int:
    """Element-ops of the on-die digital logic a fused dataflow adds.

    expert-fused: SwiGLU per hidden element of every expert.
    layer-fused: that plus the `topk+shared`-way weighted merge per layer.
    The baseline has none (it does the nonlinearity on the host).
    """
    if dataflow not in DEVICE_KERNELS:
        raise ValueError("unknown dataflow: %r" % (dataflow,))
    if dataflow == "page_style":
        return 0
    merged = topo.hidden * topo.total_chains
    if dataflow == "expert_fused":
        return merged
    return merged + topo.hidden * topo.per_layer * topo.layers


def digital_ns(topo: ExpertTopology, digital: DigitalCosts,
               dataflow: str) -> float:
    return digital_ops(topo, dataflow) * digital.t_ns_per_op


def digital_pj(topo: ExpertTopology, digital: DigitalCosts,
               dataflow: str) -> float:
    return digital_ops(topo, dataflow) * digital.e_pj_per_op


def break_even(topo: ExpertTopology, params: PudParams, link: LinkModel,
               base_bytes: int, fused_bytes: int, dataflow: str) -> dict:
    """How expensive the added on-die digital work may be before fusion loses.

    The saved interface time is (base - fused) / bandwidth; dividing it by the
    digital op count gives the largest tolerable per-op latency. The energy
    analogue uses `params.e_byte_pj` for the saved interface energy.
    """
    saved_bytes = base_bytes - fused_bytes
    ops = digital_ops(topo, dataflow)
    saved_ns = saved_bytes / link.bytes_per_ns
    saved_pj = saved_bytes * params.e_byte_pj
    return {
        "saved_interface_bytes": saved_bytes,
        "saved_io_ns": saved_ns,
        "saved_interface_pj": saved_pj,
        "digital_ops": ops,
        "t_ns_per_op_max": saved_ns / ops if ops else None,
        "e_pj_per_op_max": saved_pj / ops if ops else None,
    }


def latency_report(topo: ExpertTopology, params: PudParams,
                   timing: CycleTiming, links: Iterable[LinkModel],
                   digital: DigitalCosts) -> dict:
    """Per-bandwidth serial/overlapped latency for all three dataflows."""
    topo.validate()
    params.validate()
    traffic = traffic_report(topo, params)
    compute = compute_ns(topo, timing, params.clock_ghz)
    bands = []
    for link in links:
        entry = {"gbps": link.gbps, "variants": {}}
        for dataflow in DEVICE_KERNELS:
            byte_count = traffic[dataflow]["total_bytes"]
            io = link.io_ns(byte_count)
            dig = digital_ns(topo, digital, dataflow)
            entry["variants"][dataflow] = {
                "interface_bytes": byte_count,
                "io_ns": io,
                "compute_ns": compute,
                "digital_ns": dig,
                "serial_ns": compute + io + dig,
                "overlapped_ns": max(compute, io) + dig,
            }
        base = entry["variants"]["page_style"]
        for dataflow in ("expert_fused", "layer_fused"):
            v = entry["variants"][dataflow]
            v["serial_reduction_x"] = base["serial_ns"] / v["serial_ns"]
            v["overlapped_reduction_x"] = (base["overlapped_ns"]
                                           / v["overlapped_ns"])
            v["break_even"] = break_even(
                topo, params, link, base["interface_bytes"],
                v["interface_bytes"], dataflow)
        bands.append(entry)
    return {
        "compute_ns": compute,
        "chain_cycles": chain_cycles(topo, timing, timing.banks),
        "chains": topo.total_chains,
        "digital_costs": digital.to_dict(),
        "bands": bands,
    }


__all__ = [
    "DEVICE_KERNELS", "LinkModel", "DigitalCosts", "chain_cycles",
    "compute_ns", "digital_ops", "digital_ns", "digital_pj", "break_even",
    "latency_report",
]
