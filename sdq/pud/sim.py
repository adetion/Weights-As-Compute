"""Event-level simulation of PUD command engines (model-only).

The analytical model prices one GEMV. This module schedules a stream of GEMV
requests across `units` independent command engines, each owning an equal
partition of the banks, and reports makespan, per-request timing, utilization,
interface traffic, and energy lower bounds.

Abstraction boundary: one engine broadcasts ACT/MAC/PRE to its bank partition,
exactly like rtl/pud_controller.sv. Concurrency comes only from having more
than one engine. The die-side sense-amp MAC is not modeled.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Iterable, List, Optional

from .model import PudParams, gemv_cost
from .rtl_ref import CycleTiming


@dataclass(frozen=True)
class GemvRequest:
    name: str
    rows: int
    cols: int


@dataclass(frozen=True)
class SimConfig:
    timing: CycleTiming = CycleTiming()
    units: int = 1


def expert_requests(hidden: int, inter: int, prefix: str = "") -> List[GemvRequest]:
    return [
        GemvRequest(prefix + "w1", int(inter), int(hidden)),
        GemvRequest(prefix + "w3", int(inter), int(hidden)),
        GemvRequest(prefix + "w2", int(hidden), int(inter)),
    ]


def _request_cycles(rows: int, cols: int, timing: CycleTiming, banks: int) -> dict:
    # Same arithmetic as rtl_ref.request_cycles, with an explicit bank count
    # because a multi-engine configuration splits the banks.
    mac_steps = ceil(cols / timing.mac_lanes)
    groups = ceil(rows / (timing.rows_parallel * banks))
    per_group = timing.t_rcd + mac_steps * timing.t_mac + timing.t_rp
    return {"groups": groups, "mac_steps": mac_steps,
            "per_group": per_group, "cycles": groups * per_group}


def simulate(requests: Iterable[GemvRequest], config: SimConfig = SimConfig(),
             params: Optional[PudParams] = None) -> dict:
    params = params or PudParams()
    timing = config.timing
    units = int(config.units)
    if units < 1:
        raise ValueError("units must be positive")
    if timing.banks % units != 0:
        raise ValueError("units must divide banks evenly (%d %% %d)"
                         % (timing.banks, units))
    if timing.mac_lanes < 1 or timing.rows_parallel < 1:
        raise ValueError("timing lanes/rows_parallel must be positive")
    banks = timing.banks // units

    requests = list(requests)
    free = [0] * units
    per_request = []
    total_macs = total_bytes = 0
    total_energy = 0.0
    for req in requests:
        if req.rows <= 0 or req.cols <= 0:
            raise ValueError("request %r needs positive rows/cols" % (req.name,))
        cyc = _request_cycles(req.rows, req.cols, timing, banks)
        unit = min(range(units), key=lambda i: (free[i], i))
        start = free[unit]
        finish = start + cyc["cycles"]
        free[unit] = finish
        cost = gemv_cost(params, req.rows, req.cols)
        total_macs += cost.macs
        total_bytes += cost.interface_bytes
        total_energy += cost.energy_pj
        per_request.append({
            "name": req.name, "rows": req.rows, "cols": req.cols,
            "unit": unit, "start_cycle": start, "finish_cycle": finish,
            "wait_cycles": start, "groups": cyc["groups"],
            "mac_steps": cyc["mac_steps"], "cycles": cyc["cycles"],
            "interface_bytes": cost.interface_bytes, "macs": cost.macs,
            "energy_pj": cost.energy_pj,
        })

    makespan = max(free) if requests else 0
    busy = sum(r["cycles"] for r in per_request)
    return {
        "units": units,
        "banks_per_unit": banks,
        "requests": len(per_request),
        "makespan_cycles": makespan,
        "busy_cycles": busy,
        "utilization": round(busy / (makespan * units), 6) if makespan else 0.0,
        "interface_bytes": total_bytes,
        "macs": total_macs,
        "energy_pj": round(total_energy, 6),
        "per_request": per_request,
    }


__all__ = ["GemvRequest", "SimConfig", "expert_requests", "simulate"]
