"""Command-level DDR4 / PIM timing simulator (Stage 2).

STATUS: SIMULATED. Deterministic cycle counts under the parameters in
``configs/pud_dram.json``; not silicon, not a vendor datasheet, and not a
sense-amp circuit model. The simulator models one rank (channels are not
parallelized), per-bank state (closed / active / refreshing), ACT/PRE/MAC,
RD/WR/REF, tRCD/tRP/tRAS/tRRD/tFAW/tRFC/tRTP/tWR, optional shared command bus,
per-bank refresh, and a first-order ECC MAC overhead.

The die-side PIM arithmetic stays a black box: one MAC command consumes
``mac_steps`` sense-amp steps of ``t_mac`` cycles each. Weights are not moved
over the host interface.

Calibration microbenchmarks live in ``docs/calib_jedec.json`` and are executed
by ``sdq.pud.calib``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "pud_dram.json"


def ns_to_cycles(ns: float, tck_ns: float) -> int:
    """Round a JEDEC nanosecond bound up to whole controller cycles."""
    if ns < 0 or tck_ns <= 0:
        raise ValueError("ns must be >= 0 and tck_ns > 0")
    return int(ceil(ns / tck_ns - 1e-12))


@dataclass(frozen=True)
class DramTiming:
    """All timing bounds converted to controller cycles."""

    tck_ns: float = 0.625
    banks: int = 32
    rows_per_bank: int = 32768
    cols_per_row: int = 8192
    t_rcd: int = 24
    t_rp: int = 23
    t_ras: int = 52
    t_rrd_s: int = 7
    t_rrd_l: int = 10
    t_faw: int = 32
    t_refi: int = 12480
    t_rfc: int = 560
    t_wr: int = 24
    t_wtr_s: int = 4
    t_wtr_l: int = 12
    t_rtp: int = 12
    cl: int = 16
    cwl: int = 12
    burst_length: int = 8
    rows_parallel: int = 8
    mac_lanes: int = 64
    t_mac: int = 2
    shared_bus: bool = True
    cmd_cycles: int = 1
    refresh_enabled: bool = True
    per_bank_refresh: bool = True
    refresh_stagger: bool = True
    ecc_enabled: bool = False
    ecc_data_bits: int = 64
    ecc_code_bits: int = 8
    ecc_mac_overhead_cycles: int = 1
    ecc_mac_overhead_per_steps: int = 8

    def __post_init__(self) -> None:
        for name in ("banks", "rows_per_bank", "cols_per_row", "t_rcd", "t_rp",
                     "t_ras", "t_refi", "t_rfc", "rows_parallel", "mac_lanes",
                     "t_mac", "cmd_cycles", "burst_length"):
            if int(getattr(self, name)) <= 0:
                raise ValueError("%s must be positive" % name)
        if self.tck_ns <= 0:
            raise ValueError("tck_ns must be positive")
        if self.per_bank_refresh is False:
            raise ValueError("only per-bank refresh is modeled")
        if self.ecc_enabled and self.ecc_mac_overhead_per_steps <= 0:
            raise ValueError("ecc_mac_overhead_per_steps must be positive")

    @property
    def t_rc(self) -> int:
        return self.t_ras + self.t_rp

    @property
    def burst_cycles(self) -> int:
        # DDR burst: BL transfers at two per clock.
        return max(1, self.burst_length // 2)

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    def replaced(self, **overrides) -> "DramTiming":
        return replace(self, **overrides)


@dataclass(frozen=True)
class DramRequest:
    """One GEMV-shaped PIM request.

    ``mac_steps`` is the total per-group MAC step count; a bit-serial schedule
    passes ``planes * ceil(cols / mac_lanes)`` so both timing and sense-amp
    energy count each plane pass exactly once. ``planes`` is carried for
    reporting.
    """

    name: str
    rows: int
    cols: int
    mac_steps: Optional[int] = None
    planes: int = 1
    adc_bits: int = 32

    def steps(self, timing: DramTiming) -> int:
        steps = (self.mac_steps if self.mac_steps is not None
                 else ceil(self.cols / timing.mac_lanes))
        if steps <= 0:
            raise ValueError("request %r needs positive mac steps" % self.name)
        return int(steps)


class _Bank:
    __slots__ = ("bank_id", "state", "open_row", "activated_at", "ready_at",
                 "free_at", "next_refresh", "last_act", "last_rd", "last_wr")

    def __init__(self, bank_id: int, next_refresh: int) -> None:
        self.bank_id = bank_id
        self.state = "closed"          # closed | active | refreshing
        self.open_row: Optional[int] = None
        self.activated_at = -1
        self.ready_at = 0
        self.free_at = 0
        self.next_refresh = next_refresh
        self.last_act = -1
        self.last_rd = -1
        self.last_wr = -1


def load_dram_config(path: Optional[str] = None) -> dict:
    with open(path or DEFAULT_PATH, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if cfg.get("schema") != "pud_dram/v1":
        raise ValueError("unsupported pud_dram schema: %r" % (cfg.get("schema"),))
    return cfg


def dram_timing(cfg: dict) -> DramTiming:
    tck = float(cfg["tck_ns"])
    ns = cfg["timing_ns"]
    cyc = cfg["timing_cycles"]
    hier = cfg["hierarchy"]
    pim = cfg["pim"]
    bus = cfg["command_bus"]
    refresh = cfg["refresh"]
    ecc = cfg["ecc"]
    return DramTiming(
        tck_ns=tck,
        banks=int(hier["banks"]),
        rows_per_bank=int(hier["rows_per_bank"]),
        cols_per_row=int(hier["cols_per_row"]),
        t_rcd=ns_to_cycles(ns["t_rcd"], tck),
        t_rp=ns_to_cycles(ns["t_rp"], tck),
        t_ras=ns_to_cycles(ns["t_ras"], tck),
        t_rrd_s=ns_to_cycles(ns["t_rrd_s"], tck),
        t_rrd_l=ns_to_cycles(ns["t_rrd_l"], tck),
        t_faw=ns_to_cycles(ns["t_faw"], tck),
        t_refi=ns_to_cycles(ns["t_refi"], tck),
        t_rfc=ns_to_cycles(ns["t_rfc"], tck),
        t_wr=ns_to_cycles(ns["t_wr"], tck),
        t_wtr_s=ns_to_cycles(ns["t_wtr_s"], tck),
        t_wtr_l=ns_to_cycles(ns["t_wtr_l"], tck),
        t_rtp=ns_to_cycles(ns["t_rtp"], tck),
        cl=int(cyc["cl"]),
        cwl=int(cyc["cwl"]),
        burst_length=int(cyc["burst_length"]),
        rows_parallel=int(pim["rows_parallel"]),
        mac_lanes=int(pim["mac_lanes"]),
        t_mac=ns_to_cycles(float(pim["t_mac_ns"]), tck),
        shared_bus=bool(bus["shared"]),
        cmd_cycles=int(bus["cycles_per_command"]),
        refresh_enabled=bool(refresh["enabled"]),
        per_bank_refresh=bool(refresh["per_bank"]),
        refresh_stagger=bool(refresh["stagger"]),
        ecc_enabled=bool(ecc["enabled"]),
        ecc_data_bits=int(ecc["data_bits"]),
        ecc_code_bits=int(ecc["code_bits"]),
        ecc_mac_overhead_cycles=int(ecc["mac_overhead_cycles"]),
        ecc_mac_overhead_per_steps=int(ecc["mac_overhead_per_steps"]),
    )


class DramSimulator:
    """Deterministic command scheduler for one DDR4 rank."""

    def __init__(self, timing: DramTiming, *,
                 first_refresh_offsets: Optional[List[int]] = None) -> None:
        self.t = timing
        self.banks = []
        for b in range(timing.banks):
            if first_refresh_offsets is not None:
                due = int(first_refresh_offsets[b])
            elif timing.refresh_stagger:
                # Stagger bank refreshes across one tREFI interval.
                due = timing.t_refi - b * (timing.t_refi // timing.banks)
            else:
                due = timing.t_refi
            self.banks.append(_Bank(b, due))
        self.bus_free = 0
        self.act_times: List[int] = []
        self.counts = {"act": 0, "pre": 0, "mac_steps": 0, "mac_cycles": 0,
                       "rd": 0, "wr": 0, "ref": 0, "row_hit": 0,
                       "ecc_extra_cycles": 0, "bus_busy": 0,
                       "refresh_cycles": 0}
        self.finish = 0

    # -- primitives -----------------------------------------------------
    def _bus(self, t: int) -> int:
        if self.t.shared_bus:
            t = max(t, self.bus_free)
            self.bus_free = t + self.t.cmd_cycles
            self.counts["bus_busy"] += self.t.cmd_cycles
        return t

    def refresh_due(self, t: int) -> int:
        """Issue one REF for every due bank at a maintenance point.

        Banks refresh in parallel: only the command bus (one cycle per REF)
        and each bank's own tRFC bound apply. Re-anchoring the interval at
        ``t + tREFI`` bounds the backlog; the trace is maintained far more
        often than tREFI, so the cadence stays approximately fixed. This
        avoids replaying a long missed-refresh burst and the timing feedback
        that would create.
        """
        if not self.t.refresh_enabled:
            return t
        t = int(t)
        for bank in self.banks:
            if bank.state != "closed" or bank.next_refresh > t:
                continue
            issue = self._bus(max(t, bank.free_at))
            bank.free_at = issue + self.t.t_rfc
            bank.next_refresh = t + self.t.t_refi
            self.counts["ref"] += 1
            self.counts["refresh_cycles"] += self.t.t_rfc
            self.finish = max(self.finish, bank.free_at)
        return t

    def _refresh_if_due(self, bank: _Bank, t: int) -> int:
        if not self.t.refresh_enabled or bank.state != "closed":
            return t
        # Catch up if the trace jumped past more than one interval.
        guard = 0
        while t >= bank.next_refresh:
            issue = self._bus(max(t, bank.free_at))
            bank.free_at = issue + self.t.t_rfc
            bank.next_refresh += self.t.t_refi
            self.counts["ref"] += 1
            self.counts["refresh_cycles"] += self.t.t_rfc
            t = bank.free_at
            guard += 1
            if guard > 1000000:
                raise RuntimeError(
                    "refresh catch-up did not converge at bank %d "
                    "(t=%d, due=%d, t_refi=%d)"
                    % (bank.bank_id, t, bank.next_refresh, self.t.t_refi))
        return t

    def act(self, bank_id: int, row: int, earliest: int = 0) -> int:
        bank = self.banks[bank_id]
        t = max(int(earliest), bank.free_at)
        if bank.state == "active":
            if bank.open_row == int(row):
                self.counts["row_hit"] += 1
                return t
            raise ValueError("bank %d row %r is open; precharge first"
                             % (bank_id, bank.open_row))
        if bank.state == "refreshing":
            t = max(t, bank.free_at)
        t = self._refresh_if_due(bank, t)
        if self.act_times:
            t = max(t, self.act_times[-1] + self.t.t_rrd_s)
            if len(self.act_times) >= 4:
                t = max(t, self.act_times[-4] + self.t.t_faw)
        t = self._bus(t)
        bank.state = "active"
        bank.open_row = int(row)
        bank.activated_at = t
        bank.ready_at = t + self.t.t_rcd
        bank.free_at = t + self.t.t_rcd
        bank.last_act = t
        self.act_times.append(t)
        if len(self.act_times) > 4:
            del self.act_times[:-4]
        self.counts["act"] += 1
        self.finish = max(self.finish, bank.ready_at)
        return t

    def mac(self, bank_id: int, steps: int, earliest: int = 0) -> int:
        bank = self.banks[bank_id]
        if bank.state != "active":
            raise ValueError("bank %d must be active for MAC" % bank_id)
        steps = int(steps)
        if steps <= 0:
            raise ValueError("MAC steps must be positive")
        t = max(int(earliest), bank.free_at)
        duration = steps * self.t.t_mac
        extra = 0
        if self.t.ecc_enabled:
            per = self.t.ecc_mac_overhead_per_steps
            extra = ((steps + per - 1) // per) * self.t.ecc_mac_overhead_cycles
            duration += extra
            self.counts["ecc_extra_cycles"] += extra
        t = self._bus(t)
        bank.free_at = t + duration
        self.counts["mac_steps"] += steps
        self.counts["mac_cycles"] += steps * self.t.t_mac
        self.finish = max(self.finish, bank.free_at)
        return t

    def pre(self, bank_id: int, earliest: int = 0) -> int:
        bank = self.banks[bank_id]
        if bank.state != "active":
            raise ValueError("bank %d must be active for PRE" % bank_id)
        t = max(int(earliest), bank.free_at,
                bank.activated_at + self.t.t_ras)
        if bank.last_rd >= 0:
            t = max(t, bank.last_rd + self.t.t_rtp)
        if bank.last_wr >= 0:
            t = max(t, bank.last_wr + self.t.t_wr)
        t = self._bus(t)
        bank.free_at = t + self.t.t_rp
        bank.state = "closed"
        bank.open_row = None
        self.counts["pre"] += 1
        self.finish = max(self.finish, bank.free_at)
        return t

    def ref(self, bank_id: int, earliest: int = 0) -> int:
        bank = self.banks[bank_id]
        if bank.state != "closed":
            raise ValueError("bank %d must be closed for REF" % bank_id)
        t = self._bus(max(int(earliest), bank.free_at))
        bank.free_at = t + self.t.t_rfc
        bank.next_refresh = t + self.t.t_refi
        self.counts["ref"] += 1
        self.counts["refresh_cycles"] += self.t.t_rfc
        self.finish = max(self.finish, bank.free_at)
        return t

    def rd(self, bank_id: int, earliest: int = 0) -> int:
        bank = self.banks[bank_id]
        if bank.state != "active":
            raise ValueError("bank %d must be active for RD" % bank_id)
        t = self._bus(max(int(earliest), bank.free_at))
        bank.last_rd = t
        bank.free_at = max(bank.free_at, t + self.t.burst_cycles)
        self.counts["rd"] += 1
        self.finish = max(self.finish, t + self.t.cl + self.t.burst_cycles)
        return t

    def wr(self, bank_id: int, earliest: int = 0) -> int:
        bank = self.banks[bank_id]
        if bank.state != "active":
            raise ValueError("bank %d must be active for WR" % bank_id)
        t = self._bus(max(int(earliest), bank.free_at))
        bank.last_wr = t
        bank.free_at = max(bank.free_at, t + self.t.burst_cycles)
        self.counts["wr"] += 1
        self.finish = max(self.finish, t + self.t.cwl + self.t.burst_cycles)
        return t


def run_commands(commands: Sequence[Sequence], timing: DramTiming, *,
                 first_refresh_offsets: Optional[List[int]] = None) -> dict:
    """Execute an abstract command list (calibration microbenchmarks).

    Commands: ("act", bank, row), ("pre", bank), ("mac", bank, steps),
    ("rd", bank), ("wr", bank), ("ref", bank), ("wait", cycles).
    Each command is issued as early as legal; ``wait`` advances the cursor.
    """
    sim = DramSimulator(timing, first_refresh_offsets=first_refresh_offsets)
    cursor = 0
    trace = []
    for cmd in commands:
        kind = cmd[0]
        if kind == "wait":
            cursor += int(cmd[1])
            trace.append({"cmd": "wait", "issue": cursor})
            continue
        bank = int(cmd[1])
        if kind == "act":
            issue = sim.act(bank, int(cmd[2]), earliest=cursor)
        elif kind == "pre":
            issue = sim.pre(bank, earliest=cursor)
        elif kind == "mac":
            issue = sim.mac(bank, int(cmd[2]), earliest=cursor)
        elif kind == "ref":
            issue = sim.ref(bank, earliest=cursor)
        elif kind == "rd":
            issue = sim.rd(bank, earliest=cursor)
        elif kind == "wr":
            issue = sim.wr(bank, earliest=cursor)
        else:
            raise ValueError("unknown command %r" % (kind,))
        cursor = max(cursor, issue)
        trace.append({"cmd": kind, "bank": bank, "issue": issue})
    return {
        "finish_cycles": sim.finish,
        "counts": dict(sim.counts),
        "banks": [{"bank": b.bank_id, "free_at": b.free_at,
                   "next_refresh": b.next_refresh}
                  for b in sim.banks],
        "trace": trace,
        "timing": timing.to_dict(),
    }


def _schedule_request(sim: DramSimulator, timing: DramTiming, req: DramRequest,
                      bank_ids: Sequence[int], row_seed: int,
                      start: int) -> dict:
    steps = req.steps(timing)
    nb = len(bank_ids)
    groups = int(ceil(req.rows / (timing.rows_parallel * nb)))
    group_start = sim.refresh_due(int(start))
    for g in range(groups):
        group_start = sim.refresh_due(group_start)
        row = (row_seed * max(1, groups) + g) % timing.rows_per_bank
        act_issues = []
        for b in bank_ids:
            act_issues.append(sim.act(b, row, earliest=group_start))
        for b in bank_ids:
            sim.mac(b, steps, earliest=0)
        finishes = [sim.pre(b, earliest=0) + timing.t_rp for b in bank_ids]
        group_start = max(finishes)
    return {
        "name": req.name, "rows": int(req.rows), "cols": int(req.cols),
        "start_cycle": int(start), "finish_cycle": int(group_start),
        "wait_cycles": int(start), "groups": groups,
        "mac_steps": steps, "banks": nb,
        "mac_steps_total": steps * groups * nb,
        "planes": int(req.planes), "adc_bits": int(req.adc_bits),
    }


def run_requests(requests: Iterable[DramRequest], timing: DramTiming,
                 units: int = 1, policy: str = "fcfs") -> dict:
    """Schedule a request trace onto ``units`` bank partitions (FCFS)."""
    if policy != "fcfs":
        raise ValueError("only fcfs is implemented in dram.py")
    units = int(units)
    if units < 1 or timing.banks % units:
        raise ValueError("units must be positive and divide banks")
    requests = list(requests)
    sim = DramSimulator(timing)
    per_unit = timing.banks // units
    partitions = [list(range(u * per_unit, (u + 1) * per_unit))
                  for u in range(units)]
    unit_free = [0] * units
    per_request = []
    for idx, req in enumerate(requests):
        if req.rows <= 0 or req.cols <= 0:
            raise ValueError("request %r needs positive rows/cols" % req.name)
        unit = min(range(units), key=lambda u: (unit_free[u], u))
        info = _schedule_request(sim, timing, req, partitions[unit], idx,
                                 unit_free[unit])
        info["unit"] = unit
        unit_free[unit] = info["finish_cycle"]
        per_request.append(info)
    makespan = max(unit_free) if unit_free else 0
    busy = sum(r["finish_cycle"] - r["start_cycle"] for r in per_request)
    counts = dict(sim.counts)
    return {
        "policy": policy,
        "units": units,
        "banks_per_unit": per_unit,
        "requests": len(per_request),
        "makespan_cycles": int(makespan),
        "busy_cycles": int(busy),
        "sa_cycles": int(counts["mac_cycles"]),
        "utilization": round(busy / (makespan * units), 6) if makespan else 0.0,
        "counts": counts,
        "refresh_count": counts["ref"],
        "refresh_bank_busy_fraction": (
            round(counts["refresh_cycles"] / (makespan * timing.banks), 6)
            if makespan else 0.0),
        "ecc_overhead_fraction": (round(counts["ecc_extra_cycles"] / makespan, 6)
                                  if makespan else 0.0),
        "per_request": per_request,
    }


__all__ = ["DEFAULT_PATH", "DramRequest", "DramTiming", "DramSimulator",
           "load_dram_config", "dram_timing", "run_commands", "run_requests",
           "ns_to_cycles"]
