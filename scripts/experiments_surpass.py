#!/usr/bin/env python
"""Model-level same-plane experiment: PUD-MODEL dataflows vs a PAGE-style baseline.

ALL OUTPUT IS MODEL ONLY. The baseline is a per-GEMV MoE dataflow constructed
by this repository (every GEMV loads its activation and offloads its result);
it is NOT a measured result from the external PAGE paper. The thresholds
S1-S4 are pre-registered below and the verdict is computed, never chosen.

Usage:
  .venv/bin/python scripts/experiments_surpass.py \
    --config configs/v4flash.json --hw configs/pud_hw.json \
    --link-gbps 1.6,3.2,6.4,12.8 --units 4 --seed 0 \
    --out build/surpass.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from math import isfinite
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from sdq.config import ModelConfig
from sdq.pud.fusion import traffic_report
from sdq.pud.hwconfig import (DEFAULT_PATH, cycle_timing, ddr4_timing,
                              load_hw_config, pud_params)
from sdq.pud.mxfp4 import report as mxfp4_report
from sdq.pud.offload import DigitalCosts, LinkModel, latency_report
from sdq.pud.schedule import compare_schedules
from sdq.pud.shapes import ExpertTopology
from sdq.store.dequant import encode_mxfp4

SCHEMA = "pud_surpass/v1"

# Pre-registered thresholds. Do not tune after looking at the result.
S1_LAYER_FRACTION = 0.125
S1_EXPERT_FRACTION = 0.5
S2_LATENCY_FRACTION = 0.5
S3_MAX_REL_ERR = 1e-5
S3_MIN_SQNR_DB = 20.0
S3_MAX_BYTES_PER_ELEMENT = 0.53125
S4_MAKESPAN_FRACTION = 0.9


def _parse_bandwidths(text: str) -> list:
    values = [float(v) for v in text.split(",") if v.strip()]
    if not values or any(v <= 0 for v in values):
        raise SystemExit("--link-gbps needs positive comma-separated values")
    return values


def _mxfp4_evidence(seed: int) -> dict:
    rows, cols, group = 64, 256, 32
    rng = np.random.RandomState(seed)
    w = (rng.randn(rows, cols).astype(np.float32) * 0.1).reshape(-1)
    packed, scales = encode_mxfp4(w, group_size=group)
    x = rng.randn(cols).astype(np.float32)
    evidence = mxfp4_report(packed, scales, x, group=group)
    evidence["tile"] = {"rows": rows, "cols": cols, "seed": seed}
    evidence["note"] = ("synthetic packed tile; checks the arithmetic, not a "
                        "checkpoint or a circuit")
    return evidence


def _hypotheses(traffic: dict, latency: dict, mxfp4: dict,
                schedule: dict) -> dict:
    layer_fraction = traffic["layer_fused"]["fraction_of_baseline"]
    expert_fraction = traffic["expert_fused"]["fraction_of_baseline"]
    s1 = (layer_fraction <= S1_LAYER_FRACTION
          and expert_fraction <= S1_EXPERT_FRACTION)

    worst_serial = max(b["variants"]["layer_fused"]["serial_ns"]
                       / b["variants"]["page_style"]["serial_ns"]
                       for b in latency["bands"])
    worst_overlap = max(b["variants"]["layer_fused"]["overlapped_ns"]
                        / b["variants"]["page_style"]["overlapped_ns"]
                        for b in latency["bands"])
    s2 = worst_serial <= S2_LATENCY_FRACTION and worst_overlap <= S2_LATENCY_FRACTION

    sqnr = mxfp4["sqnr_db"]
    s3 = (mxfp4["max_rel_err"] <= S3_MAX_REL_ERR
          and (sqnr is None or sqnr >= S3_MIN_SQNR_DB)
          and mxfp4["bytes_per_element"] <= S3_MAX_BYTES_PER_ELEMENT + 1e-12
          and mxfp4["host_weight_bytes"] == 0)

    fcfs = schedule["expert_fcfs"]["makespan_cycles"]
    dep = schedule["dependency_aware"]["makespan_cycles"]
    dep_over_fcfs = dep / fcfs if fcfs else None
    s4 = dep_over_fcfs is not None and dep_over_fcfs <= S4_MAKESPAN_FRACTION

    return {
        "S1": {
            "claim": ("layer-fused interface traffic <= %.3fx baseline and "
                      "expert-fused <= %.3fx"
                      % (S1_LAYER_FRACTION, S1_EXPERT_FRACTION)),
            "layer_fused_fraction": layer_fraction,
            "expert_fused_fraction": expert_fraction,
            "passed": s1,
        },
        "S2": {
            "claim": ("layer-fused serial and overlapped latency <= %.1fx "
                      "baseline at every swept bandwidth"
                      % S2_LATENCY_FRACTION),
            "worst_serial_fraction": worst_serial,
            "worst_overlapped_fraction": worst_overlap,
            "passed": s2,
        },
        "S3": {
            "claim": ("MXFP4 group-scale fold matches dequant reference "
                      "within %g rel, SQNR >= %.0f dB, <= %.5f B/element, "
                      "zero host weight bytes"
                      % (S3_MAX_REL_ERR, S3_MIN_SQNR_DB,
                         S3_MAX_BYTES_PER_ELEMENT)),
            "max_rel_err": mxfp4["max_rel_err"],
            "sqnr_db": sqnr,
            "bytes_per_element": mxfp4["bytes_per_element"],
            "host_weight_bytes": mxfp4["host_weight_bytes"],
            "passed": s3,
        },
        "S4": {
            "claim": ("dependency-aware makespan <= %.1fx expert-FCFS at the "
                      "configured engine count" % S4_MAKESPAN_FRACTION),
            "dependency_over_fcfs": dep_over_fcfs,
            "required_for_verdict": False,
            "passed": s4,
        },
    }


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def build_report(config_path: str, hw_path: str, bandwidths: list,
                 units: int, seed: int) -> dict:
    config = ModelConfig.from_json(config_path)
    hw_cfg = load_hw_config(hw_path)
    params = pud_params(hw_cfg)
    timing = cycle_timing(hw_cfg)
    topo = ExpertTopology.from_config(config, bytes_in=params.bytes_in,
                                      bytes_out=params.bytes_out)

    traffic = traffic_report(topo, params)
    digital = DigitalCosts()
    links = [LinkModel(gbps) for gbps in bandwidths]
    latency = latency_report(topo, params, timing, links, digital)
    mxfp4 = _mxfp4_evidence(seed)
    schedule = compare_schedules(topo, timing, units=units, params=params)
    hypotheses = _hypotheses(traffic, latency, mxfp4, schedule)

    core_passed = (hypotheses["S1"]["passed"]
                   and hypotheses["S2"]["passed"]
                   and hypotheses["S3"]["passed"])
    verdict = "model_level_exceed" if core_passed else "negative"

    return {
        "schema": SCHEMA,
        "model_only": True,
        "generated_by": "scripts/experiments_surpass.py",
        "config": {"path": config_path, "name": config.name,
                   "expert_dtype": config.expert_dtype},
        "hw": {
            "path": hw_path,
            "cycle_timing": timing.to_dict(),
            "physical": params.to_dict(),
            "ddr4_page_compat": ddr4_timing(hw_cfg).to_dict(),
        },
        "topology": {
            "hidden": topo.hidden, "inter": topo.inter,
            "layers": topo.layers, "topk": topo.topk,
            "shared": topo.shared, "per_layer": topo.per_layer,
            "routed_chains": topo.routed_chains,
            "total_chains": topo.total_chains,
            "bytes_in": topo.bytes_in, "bytes_out": topo.bytes_out,
        },
        "traffic": traffic,
        "latency": latency,
        "mxfp4": mxfp4,
        "schedule": {
            "units": units,
            "macs_equal": schedule["macs_equal"],
            "macs": schedule["macs"],
            "interface_bytes": schedule["interface_bytes"],
            "makespan_reduction_x": schedule["makespan_reduction_x"],
            "expert_fcfs": {k: v for k, v in schedule["expert_fcfs"].items()
                            if k != "per_chain"},
            "dependency_aware": {k: v for k, v in
                                 schedule["dependency_aware"].items()
                                 if k != "per_chain"},
        },
        "digital_costs": digital.to_dict(),
        "hypotheses": hypotheses,
        "verdict": verdict,
        "caveats": [
            "MODEL_ONLY: closed-form arithmetic, not silicon measurements.",
            ("The PAGE-style baseline is constructed by this repository, not "
             "a result reported by the external PAGE paper."),
            ("No claim of reproducing or exceeding the PAGE paper's reported "
             "14.2x circuit-level result."),
            ("The baseline and both fused dataflows share the same GEMV "
             "compute time and link bandwidth; only interface bytes and "
             "on-die digital work differ."),
            ("DigitalCosts defaults are assumptions; per-bandwidth break-even "
             "thresholds are reported so they can be replaced."),
            "The sense-amp MAC and MXFP4 datapath remain black boxes.",
        ],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v4flash.json")
    ap.add_argument("--hw", default=str(DEFAULT_PATH))
    ap.add_argument("--link-gbps", default="1.6,3.2,6.4,12.8")
    ap.add_argument("--units", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="build/surpass.json")
    args = ap.parse_args(argv)

    report = _clean(build_report(args.config, args.hw,
                                 _parse_bandwidths(args.link_gbps),
                                 args.units, args.seed))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")

    h = report["hypotheses"]
    print("PUD-MODEL surpass experiment (%s, MODEL_ONLY)" % SCHEMA)
    print("  traffic: layer-fused=%.4fx expert-fused=%.4fx baseline"
          % (h["S1"]["layer_fused_fraction"],
             h["S1"]["expert_fused_fraction"]))
    print("  latency: worst serial=%.4fx overlapped=%.4fx"
          % (h["S2"]["worst_serial_fraction"],
             h["S2"]["worst_overlapped_fraction"]))
    print("  mxfp4: max_rel=%s sqnr=%s bytes/element=%.5f"
          % (h["S3"]["max_rel_err"], h["S3"]["sqnr_db"],
             h["S3"]["bytes_per_element"]))
    print("  schedule: dependency/FCFS=%s"
          % h["S4"]["dependency_over_fcfs"])
    print("  S1=%s S2=%s S3=%s S4=%s -> verdict=%s"
          % (h["S1"]["passed"], h["S2"]["passed"], h["S3"]["passed"],
             h["S4"]["passed"], report["verdict"]))
    print("  wrote %s" % out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
