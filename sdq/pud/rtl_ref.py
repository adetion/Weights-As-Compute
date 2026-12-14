"""Cycle-accurate reference for the digital PUD command controller.

The SystemVerilog controller in rtl/pud_controller.sv is a *host-side* command
sequencer: it broadcasts ACT / MAC-step / PRE to simulated PUD banks. It does
not model the die-side sense-amp array; the MAC itself is a black box (see
docs/PUD_SPEC.md). This module mirrors its cycle arithmetic so the testbench
and the Python model can be cross-checked against one number.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil


@dataclass(frozen=True)
class CycleTiming:
    banks: int = 32
    rows_parallel: int = 8
    mac_lanes: int = 64
    t_rcd: int = 4          # ACT -> row-buffer ready
    t_mac: int = 1          # cycles per MAC step over mac_lanes columns
    t_rp: int = 4           # PRE -> next ACT

    def to_dict(self) -> dict:
        return asdict(self)


def request_cycles(rows: int, cols: int, timing: CycleTiming = CycleTiming()) -> dict:
    rows, cols = int(rows), int(cols)
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")
    for name in ("banks", "rows_parallel", "mac_lanes", "t_rcd", "t_mac", "t_rp"):
        if int(getattr(timing, name)) <= 0:
            raise ValueError("%s must be positive" % name)
    mac_steps = ceil(cols / timing.mac_lanes)
    rows_per_group = timing.rows_parallel * timing.banks
    groups = ceil(rows / rows_per_group)
    per_group = timing.t_rcd + mac_steps * timing.t_mac + timing.t_rp
    return {
        "groups": groups,
        "mac_steps": mac_steps,
        "per_group": per_group,
        "cycles": groups * per_group,
    }


__all__ = ["CycleTiming", "request_cycles"]
