"""Die-level scheduling for the fused MoE chain (model-only).

One token needs `layers * (topk + shared)` expert chains; each chain is the
serial w1 -> w3 -> w2 sequence. Two schedulers are compared on identical
work:

- expert-FCFS: each chain is dispatched whole to the first free engine.
- dependency-aware: within a layer, w1 and w3 are released together, w2 waits
  for both, and the layer ends with a barrier because layer n+1 consumes the
  merged output of layer n.

Both execute the exact same GEMVs, so their total MACs and interface bytes
must match; only the makespan can differ.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .model import PudParams, gemv_cost
from .rtl_ref import CycleTiming
from .shapes import ExpertTopology
from .sim import GemvRequest, _request_cycles, expert_requests


@dataclass(frozen=True)
class Chain:
    layer: int
    expert: int
    shared: bool
    requests: Tuple[GemvRequest, ...]

    @property
    def label(self) -> str:
        return "L%d.%s%d" % (self.layer, "s" if self.shared else "e",
                             self.expert)


def chains(topo: ExpertTopology) -> List[Chain]:
    topo.validate()
    out: List[Chain] = []
    for layer in range(topo.layers):
        for j in range(topo.per_layer):
            shared = j >= topo.topk
            expert = j - topo.topk if shared else j
            prefix = "L%d.%s%d." % (layer, "s" if shared else "e", expert)
            out.append(Chain(layer, expert, shared,
                             tuple(expert_requests(topo.hidden, topo.inter,
                                                   prefix))))
    return out


def _banks_per_unit(timing: CycleTiming, units: int) -> int:
    if units < 1:
        raise ValueError("units must be positive")
    if timing.banks % units != 0:
        raise ValueError("units must divide banks evenly (%d %% %d)"
                         % (timing.banks, units))
    return timing.banks // units


def _request_record(req: GemvRequest, unit: int, start: int, cycles: int,
                    cost) -> dict:
    return {"name": req.name, "unit": unit, "start_cycle": start,
            "finish_cycle": start + cycles, "cycles": cycles,
            "interface_bytes": cost.interface_bytes, "macs": cost.macs}


def _chain_record(chain: Chain, unit: int, start: int) -> dict:
    return {"chain": chain.label, "layer": chain.layer,
            "expert": chain.expert, "shared": chain.shared, "unit": unit,
            "start_cycle": start, "finish_cycle": start,
            "cycles": 0, "requests": []}


def _finish_chain(record: dict) -> None:
    starts = [r["start_cycle"] for r in record["requests"]]
    finishes = [r["finish_cycle"] for r in record["requests"]]
    record["start_cycle"] = min(starts) if starts else 0
    record["finish_cycle"] = max(finishes) if finishes else 0
    record["cycles"] = record["finish_cycle"] - record["start_cycle"]
    record["units"] = sorted({r["unit"] for r in record["requests"]})


def _summary(kind: str, units: int, banks: int, records: List[dict],
             free: List[int], busy: int, macs: int, byte_count: int) -> dict:
    makespan = max(free) if records else 0
    return {
        "scheduler": kind,
        "units": units,
        "banks_per_unit": banks,
        "chains": len(records),
        "requests": sum(len(r["requests"]) for r in records),
        "makespan_cycles": makespan,
        "busy_cycles": busy,
        "utilization": round(busy / (makespan * units), 6) if makespan else 0.0,
        "macs": macs,
        "interface_bytes": byte_count,
        "per_chain": records,
    }


def _pick(free: List[int], release: int, cycles: int) -> Tuple[int, int, int]:
    """Earliest-finish engine for a task with the given release time."""
    unit = min(range(len(free)),
               key=lambda i: (max(release, free[i]) + cycles,
                              max(release, free[i]), i))
    start = max(release, free[unit])
    return unit, start, start + cycles


def run_expert_fcfs(topo: ExpertTopology, timing: CycleTiming = CycleTiming(),
                    units: int = 1, params: Optional[PudParams] = None) -> dict:
    params = params or PudParams()
    banks = _banks_per_unit(timing, units)
    free = [0] * units
    records: List[dict] = []
    macs = byte_count = busy = 0
    for chain in chains(topo):
        unit = min(range(units), key=lambda i: (free[i], i))
        start = free[unit]
        record = _chain_record(chain, unit, start)
        cursor = start
        for req in chain.requests:
            cycles = _request_cycles(req.rows, req.cols, timing, banks)["cycles"]
            cost = gemv_cost(params, req.rows, req.cols)
            record["requests"].append(
                _request_record(req, unit, cursor, cycles, cost))
            cursor += cycles
            busy += cycles
            macs += cost.macs
            byte_count += cost.interface_bytes
        free[unit] = cursor
        _finish_chain(record)
        records.append(record)
    return _summary("expert_fcfs", units, banks, records, free, busy,
                    macs, byte_count)


def run_dependency_aware(topo: ExpertTopology,
                         timing: CycleTiming = CycleTiming(), units: int = 1,
                         params: Optional[PudParams] = None) -> dict:
    params = params or PudParams()
    banks = _banks_per_unit(timing, units)
    free = [0] * units
    records: List[dict] = []
    layer_spans: List[dict] = []
    macs = byte_count = busy = 0
    layer_start = 0

    by_layer: Dict[int, List[Chain]] = {}
    for chain in chains(topo):
        by_layer.setdefault(chain.layer, []).append(chain)

    for layer in range(topo.layers):
        layer_chains = by_layer[layer]
        records_at: Dict[str, dict] = {}
        release: Dict[str, int] = {}
        for chain in layer_chains:
            record = _chain_record(chain, -1, layer_start)
            records_at[chain.label] = record
            w1_end = w3_end = 0
            for idx in (0, 1):  # w1 and w3 share the layer input
                req = chain.requests[idx]
                cycles = _request_cycles(req.rows, req.cols, timing,
                                         banks)["cycles"]
                cost = gemv_cost(params, req.rows, req.cols)
                unit, start, finish = _pick(free, layer_start, cycles)
                free[unit] = finish
                record["requests"].append(
                    _request_record(req, unit, start, cycles, cost))
                busy += cycles
                macs += cost.macs
                byte_count += cost.interface_bytes
                if idx == 0:
                    w1_end = finish
                else:
                    w3_end = finish
            release[chain.label] = max(w1_end, w3_end)

        # w2 consumes both projections; schedule in release order.
        for chain in sorted(layer_chains,
                            key=lambda c: (release[c.label], c.expert,
                                           c.shared)):
            req = chain.requests[2]
            cycles = _request_cycles(req.rows, req.cols, timing,
                                     banks)["cycles"]
            cost = gemv_cost(params, req.rows, req.cols)
            unit, start, finish = _pick(free, release[chain.label], cycles)
            free[unit] = finish
            records_at[chain.label]["requests"].append(
                _request_record(req, unit, start, cycles, cost))
            busy += cycles
            macs += cost.macs
            byte_count += cost.interface_bytes

        for chain in layer_chains:
            _finish_chain(records_at[chain.label])
            records.append(records_at[chain.label])
        layer_finish = max(free)
        layer_spans.append({"layer": layer, "start_cycle": layer_start,
                            "finish_cycle": layer_finish,
                            "cycles": layer_finish - layer_start})
        layer_start = layer_finish

    summary = _summary("dependency_aware", units, banks, records, free, busy,
                       macs, byte_count)
    summary["layer_spans"] = layer_spans
    return summary


def compare_schedules(topo: ExpertTopology,
                      timing: CycleTiming = CycleTiming(), units: int = 1,
                      params: Optional[PudParams] = None) -> dict:
    """Run both schedulers and assert they perform identical work."""
    fcfs = run_expert_fcfs(topo, timing, units, params)
    dep = run_dependency_aware(topo, timing, units, params)
    if fcfs["macs"] != dep["macs"]:
        raise AssertionError("schedulers disagree on MACs: %d vs %d"
                             % (fcfs["macs"], dep["macs"]))
    if fcfs["interface_bytes"] != dep["interface_bytes"]:
        raise AssertionError("schedulers disagree on interface bytes: %d vs %d"
                             % (fcfs["interface_bytes"],
                                dep["interface_bytes"]))
    makespan = dep["makespan_cycles"]
    return {
        "units": units,
        "expert_fcfs": fcfs,
        "dependency_aware": dep,
        "macs_equal": True,
        "macs": fcfs["macs"],
        "interface_bytes": fcfs["interface_bytes"],
        "makespan_reduction_x": (fcfs["makespan_cycles"] / makespan
                                 if makespan else 0.0),
    }


def _layer_groups(token: Sequence[Chain]) -> Dict[int, List[Chain]]:
    out: Dict[int, List[Chain]] = {}
    for chain in token:
        out.setdefault(chain.layer, []).append(chain)
    return out


def run_legal_fcfs(topo: ExpertTopology, timing: CycleTiming = CycleTiming(),
                   units: int = 1, params: Optional[PudParams] = None,
                   tokens: Optional[List[List[Chain]]] = None) -> dict:
    """Dependency-legal FCFS: token-by-token, layer barrier, dispatch order.

    Unlike Stage 1's expert-FCFS, every w2 waits for its w1/w3 and every layer
    waits for the previous layer's merged output. This is the T6 negative
    control, not an optimistic upper bound.
    """
    params = params or PudParams()
    banks = _banks_per_unit(timing, units)
    tokens = tokens or [chains(topo)]
    free = [0] * units
    records: List[dict] = []
    macs = byte_count = busy = 0
    token_start = 0
    for tok, tchains in enumerate(tokens):
        by_layer = _layer_groups(tchains)
        layer_start = token_start
        for layer in sorted(by_layer):
            layer_chains = by_layer[layer]
            rec_at: Dict[int, dict] = {}
            for chain in layer_chains:
                rec = _chain_record(chain, -1, layer_start)
                rec["chain"] = "%s@t%d" % (chain.label, tok)
                rec["token"] = tok
                rec_at[id(chain)] = rec
            release: Dict[int, int] = {}
            for chain in layer_chains:
                ends = []
                for idx in (0, 1):
                    req = chain.requests[idx]
                    cycles = _request_cycles(req.rows, req.cols, timing,
                                             banks)["cycles"]
                    cost = gemv_cost(params, req.rows, req.cols)
                    unit, start, finish = _pick(free, layer_start, cycles)
                    free[unit] = finish
                    rec_at[id(chain)]["requests"].append(
                        _request_record(req, unit, start, cycles, cost))
                    busy += cycles
                    macs += cost.macs
                    byte_count += cost.interface_bytes
                    ends.append(finish)
                release[id(chain)] = max(ends)
            for chain in layer_chains:
                req = chain.requests[2]
                cycles = _request_cycles(req.rows, req.cols, timing,
                                         banks)["cycles"]
                cost = gemv_cost(params, req.rows, req.cols)
                unit, start, finish = _pick(free, release[id(chain)], cycles)
                free[unit] = finish
                rec_at[id(chain)]["requests"].append(
                    _request_record(req, unit, start, cycles, cost))
                busy += cycles
                macs += cost.macs
                byte_count += cost.interface_bytes
            for chain in layer_chains:
                _finish_chain(rec_at[id(chain)])
                records.append(rec_at[id(chain)])
            layer_start = max(free)
        token_start = max(free)
    summary = _summary("legal_fcfs", units, banks, records, free, busy,
                       macs, byte_count)
    summary["tokens"] = len(tokens)
    return summary


def run_token_pipeline(topo: ExpertTopology,
                       timing: CycleTiming = CycleTiming(), units: int = 1,
                       params: Optional[PudParams] = None,
                       tokens: Optional[List[List[Chain]]] = None) -> dict:
    """Dependency-legal greedy pipeline: tokens may occupy different layers.

    Dependencies are per token: layer n+1 w1/w3 wait for every chain's w2 of
    layer n; w2 waits for its own w1 and w3. Ready tasks are dispatched to the
    earliest-finishing engine, tie-broken deterministically.
    """
    params = params or PudParams()
    banks = _banks_per_unit(timing, units)
    tokens = tokens or [chains(topo)]
    free = [0] * units
    rec_at: Dict[Tuple[int, int, int], dict] = {}
    nodes: Dict[Tuple[int, int, int, int], dict] = {}
    succs: Dict[Tuple[int, int, int, int],
                List[Tuple[int, int, int, int]]] = {}
    indeg: Dict[Tuple[int, int, int, int], int] = {}
    ready_at: Dict[Tuple[int, int, int, int], int] = {}
    busy = macs = byte_count = 0

    grouped = [_layer_groups(t) for t in tokens]
    for tok, by_layer in enumerate(grouped):
        for layer, layer_chains in by_layer.items():
            for ci, chain in enumerate(layer_chains):
                rec = _chain_record(chain, -1, 0)
                rec["chain"] = "%s@t%d" % (chain.label, tok)
                rec["token"] = tok
                rec_at[(tok, layer, ci)] = rec
                for ri, req in enumerate(chain.requests):
                    key = (tok, layer, ci, ri)
                    nodes[key] = {"chain": chain, "req": req, "ri": ri}
                    indeg[key] = 0
                    ready_at[key] = 0

    for tok, by_layer in enumerate(grouped):
        layers = sorted(by_layer)
        for layer in layers:
            layer_chains = by_layer[layer]
            prev = by_layer.get(layer - 1)
            for ci, chain in enumerate(layer_chains):
                for ri in (0, 1):
                    key = (tok, layer, ci, ri)
                    if prev:
                        for pci in range(len(prev)):
                            dep = (tok, layer - 1, pci, 2)
                            succs.setdefault(dep, []).append(key)
                            indeg[key] += 1
                dep1 = (tok, layer, ci, 0)
                dep2 = (tok, layer, ci, 1)
                for dep in (dep1, dep2):
                    succs.setdefault(dep, []).append((tok, layer, ci, 2))
                    indeg[(tok, layer, ci, 2)] += 1

    heap: List[Tuple[int, int, int, int, int]] = []
    for key, deg in indeg.items():
        if deg == 0:
            heapq.heappush(heap, (0,) + key)

    scheduled = 0
    while heap:
        release, tok, layer, ci, ri = heapq.heappop(heap)
        key = (tok, layer, ci, ri)
        node = nodes[key]
        req = node["req"]
        cycles = _request_cycles(req.rows, req.cols, timing, banks)["cycles"]
        cost = gemv_cost(params, req.rows, req.cols)
        unit, start, finish = _pick(free, release, cycles)
        free[unit] = finish
        busy += cycles
        macs += cost.macs
        byte_count += cost.interface_bytes
        rec_at[(tok, layer, ci)]["requests"].append(
            _request_record(req, unit, start, cycles, cost))
        scheduled += 1
        for succ in succs.get(key, ()):
            ready_at[succ] = max(ready_at[succ], finish)
            indeg[succ] -= 1
            if indeg[succ] == 0:
                heapq.heappush(heap, (ready_at[succ],) + succ)

    if scheduled != len(nodes):
        raise AssertionError("pipeline dependency graph did not drain")

    records = []
    for rec in rec_at.values():
        _finish_chain(rec)
        records.append(rec)
    records.sort(key=lambda r: (r["token"], r["layer"], r["chain"]))
    summary = _summary("token_pipeline", units, banks, records, free, busy,
                       macs, byte_count)
    summary["tokens"] = len(tokens)
    return summary


def compare_legal_schedules(topo: ExpertTopology,
                            timing: CycleTiming = CycleTiming(), units: int = 1,
                            params: Optional[PudParams] = None,
                            tokens: Optional[List[List[Chain]]] = None,
                            min_win: float = 1.05) -> dict:
    """T6: pipeline vs dependency-legal FCFS on identical work."""
    fcfs = run_legal_fcfs(topo, timing, units, params, tokens)
    pipe = run_token_pipeline(topo, timing, units, params, tokens)
    if fcfs["macs"] != pipe["macs"]:
        raise AssertionError("legal schedulers disagree on MACs")
    if fcfs["interface_bytes"] != pipe["interface_bytes"]:
        raise AssertionError("legal schedulers disagree on interface bytes")
    ratio = (fcfs["makespan_cycles"] / pipe["makespan_cycles"]
             if pipe["makespan_cycles"] else 0.0)
    return {
        "units": units,
        "tokens": fcfs["tokens"],
        "legal_fcfs": {k: v for k, v in fcfs.items() if k != "per_chain"},
        "token_pipeline": {k: v for k, v in pipe.items() if k != "per_chain"},
        "macs_equal": True,
        "macs": fcfs["macs"],
        "interface_bytes": fcfs["interface_bytes"],
        "makespan_ratio_fcfs_over_pipeline": ratio,
        "min_win": min_win,
        "scheduling_win": ratio >= min_win,
        "result": "win" if ratio >= min_win else "null",
    }


__all__ = ["Chain", "chains", "run_expert_fcfs", "run_dependency_aware",
           "run_legal_fcfs", "run_token_pipeline", "compare_legal_schedules",
           "compare_schedules"]
