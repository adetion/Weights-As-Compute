#!/usr/bin/env python
"""Pre-registered Stage 2 experiments T1-T6 (SIMULATED).

Refuses to run unless ``docs/STAGE2_PREREG.md`` matches its frozen SHA256.
Everything here is deterministic simulator output under the assumptions in
``docs/STAGE2_PREREG.md`` and ``configs/pud_dram.json``; nothing is measured.

Usage:
  .venv/bin/python scripts/experiments_stage2.py \
    --config configs/v4flash.json --dram configs/pud_dram.json \
    --units 4 --seeds 64 --batch 1,8,64 --out build/stage2.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from math import ceil, isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.freeze_prereg import PreregMismatch, verify
from sdq.config import ModelConfig
from sdq.pud import mxfp4_mech as mech
from sdq.pud.calib import RAMULATOR_PATH, run_energy, run_jedec
from sdq.pud.dram import dram_timing, load_dram_config
from sdq.pud.dram_energy import command_energies_pj
from sdq.pud.schedule import compare_legal_schedules
from sdq.pud.shapes import ExpertTopology
from sdq.pud.workload import (WorkloadParams, build_workload, chains_for_token,
                              token_chains, verify_manifest)

SCHEMA = "pud_stage2/v1"
MODES = ("mxfp4", "int4")

# Pre-registered thresholds (docs/STAGE2_PREREG.md §8). Do not tune.
T3_CYCLE_MIN = 1.25
T3_ENERGY_MIN = 1.20
T4_CYCLE_MIN = 1.10
T4_SEED_FRACTION = 0.90
T5_CYCLE_MIN = 1.10
T6_MIN_WIN = 1.05
TARGET_DB = 20.0
WINDOW_DB = (20.0, 20.5)
DATASHEET_TOLERANCE = 0.15
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 2026

# Hand-evaluated DRAMPower-class values (pJ) from the public equations with
# rounded datasheet inputs; a consistency band, not an independent validation.
DATASHEET_PJ = {"act_pj": 576.0, "pre_pj": 252.0, "rd_pj": 390.0,
                "wr_pj": 360.0, "ref_pj": 29400.0}


def _parse_batches(text: str) -> list:
    values = sorted({int(v) for v in text.split(",") if v.strip()})
    if not values or any(v < 1 for v in values):
        raise SystemExit("--batch needs positive comma-separated integers")
    return values


def _bootstrap(values, n: int = BOOTSTRAP_RESAMPLES,
               seed: int = BOOTSTRAP_SEED) -> dict:
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "ci95": None}
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, arr.size, size=(n, arr.size))
    means = arr[idx].mean(axis=1)
    return {
        "n": int(arr.size),
        "n_resamples": int(n),
        "mean": float(arr.mean()),
        "ci95": [float(np.percentile(means, 2.5)),
                 float(np.percentile(means, 97.5))],
    }


def _ratio(num, den):
    return None if not den else float(num) / float(den)


def _point_summary(point: dict) -> dict:
    return {k: point[k] for k in
            ("mode", "magnitude_planes", "planes", "adc_bits", "sqnr_db",
             "exact", "max_rel_err", "in_window", "flagged", "deviation_db")}


def _t1_t2(cfg: dict, dram_path: str) -> tuple:
    t1 = run_jedec(config_path=dram_path)
    pc = command_energies_pj(cfg)
    checks = []
    for key, ref in DATASHEET_PJ.items():
        got = float(pc[key])
        rel = abs(got - ref) / ref
        checks.append({"name": key, "model_pj": got, "datasheet_pj": ref,
                       "rel_error": rel, "passed": rel <= DATASHEET_TOLERANCE})
    energy_calib = run_energy(config_path=dram_path)
    t2 = {
        "energy_vectors": energy_calib,
        "command_energy_checks": checks,
        "datasheet_tolerance": DATASHEET_TOLERANCE,
        "sa_adc_assumptions": {
            "e_sa_pj_per_element_bit": cfg["energy"]["e_sa_pj_per_element_bit"],
            "e_adc_pj_per_output_bit": cfg["energy"]["e_adc_pj_per_output_bit"],
            "source": cfg["energy"]["sa_adc_source"],
        },
        "passed": bool(energy_calib["passed"]
                       and all(c["passed"] for c in checks)),
    }
    return t1, t2


def _trace_eval(cache: dict, mode: str, point: dict, chains, timing,
                cfg: dict, units: int, tag: str) -> dict:
    key = (mode, point["planes"], point["adc_bits"], tag, units)
    if key not in cache:
        cache[key] = mech.evaluate_chain_trace(
            chains, mode, point["magnitude_planes"], point["adc_bits"],
            timing, cfg, units=units)
        cache[key]["tag"] = tag
    return cache[key]


def _accuracy_points(seed: int) -> dict:
    tiles = mech.ensemble(seed)
    return {mode: mech.operating_point(tiles, mode) for mode in MODES}


def _t3(seeds, cfg, units, workload_builder) -> tuple:
    timing = dram_timing(cfg).replaced(refresh_enabled=False, ecc_enabled=False)
    cache: dict = {}
    per_seed = []
    for seed in seeds:
        workload = workload_builder(seed, 1)
        chains = chains_for_token(workload, 0)
        points = _accuracy_points(seed)
        evals = {m: _trace_eval(cache, m, points[m], chains, timing, cfg,
                                units, "t3") for m in MODES}
        mx, it = evals["mxfp4"], evals["int4"]
        per_seed.append({
            "seed": int(seed),
            "mxfp4": _point_summary(points["mxfp4"]),
            "int4": _point_summary(points["int4"]),
            "mxfp4_sa_cycles": mx["sa_cycles"],
            "int4_sa_cycles": it["sa_cycles"],
            "mxfp4_energy_pj": mx["energy_pj"],
            "int4_energy_pj": it["energy_pj"],
            "mxfp4_makespan_cycles": mx["makespan_cycles"],
            "int4_makespan_cycles": it["makespan_cycles"],
            "cycle_ratio": _ratio(it["sa_cycles"], mx["sa_cycles"]),
            "energy_ratio": _ratio(it["energy_pj"], mx["energy_pj"]),
            "system_makespan_ratio": _ratio(it["makespan_cycles"],
                                            mx["makespan_cycles"]),
        })
    cycle = [r["cycle_ratio"] for r in per_seed]
    energy = [r["energy_ratio"] for r in per_seed]
    system = [r["system_makespan_ratio"] for r in per_seed]
    cycle_stats = _bootstrap(cycle)
    energy_stats = _bootstrap(energy)
    flagged = sum(1 for r in per_seed if r["mxfp4"]["flagged"]
                  or r["int4"]["flagged"])
    window_hits = sum(1 for r in per_seed
                      if r["mxfp4"]["in_window"] and r["int4"]["in_window"])
    passes = (
        len(per_seed) >= 64
        and all(r is not None and r >= T3_CYCLE_MIN for r in cycle)
        and all(r is not None and r >= T3_ENERGY_MIN for r in energy)
        and cycle_stats["ci95"][0] is not None
        and cycle_stats["ci95"][0] > 1.0
        and energy_stats["ci95"][0] is not None
        and energy_stats["ci95"][0] > 1.0
    )
    result = {
        "primary_cycle_metric": "sa_cycles",
        "metric_note": ("T3 cycles are bit-serial sense-amp MAC cycles; the "
                        "full-DRAM makespan ratio is reported per seed as a "
                        "secondary system-level number and is lower."),
        "thresholds": {"cycle_min": T3_CYCLE_MIN, "energy_min": T3_ENERGY_MIN,
                       "target_db": TARGET_DB, "window_db": list(WINDOW_DB),
                       "min_seeds": 64},
        "seeds": len(per_seed),
        "accuracy_estimator": {
            "tiles_per_seed": mech.ACC_TILES, "rows": mech.ACC_ROWS,
            "cols": mech.ACC_COLS, "scale": mech.ACC_SCALE,
            "note": ("Monte Carlo GEMV ensemble; the literal 903-GEMV trace "
                     "is intractable at every sweep point in pure Python. "
                     "Cycles/energy use the real 903-request trace."),
        },
        "flagged_seeds": flagged,
        "window_hits": window_hits,
        "cycle_ratio": cycle_stats,
        "energy_ratio": energy_stats,
        "system_makespan_ratio": _bootstrap(system),
        "per_seed": per_seed,
        "passed": bool(passes),
    }
    return result, cache, per_seed


def _t4(batches, per_seed, cache, cfg, units, seed0_points,
        workload_builder, system_batch: int) -> dict:
    out = {"batches": {}, "system_secondary": None}
    passes = True
    for batch in batches:
        if batch <= 1:
            continue
        ratios = [r["cycle_ratio"] for r in per_seed]
        frac = (sum(1 for r in ratios if r is not None
                    and r >= T4_CYCLE_MIN) / len(ratios)) if ratios else 0.0
        ok = frac >= T4_SEED_FRACTION
        passes = passes and ok
        out["batches"][str(batch)] = {
            "metric": "sa_cycles (per-token trace scaled by batch; integer "
                      "request counts scale linearly)",
            "tokens": batch,
            "seeds": len(ratios),
            "fraction_ge_threshold": frac,
            "threshold": T4_CYCLE_MIN,
            "required_fraction": T4_SEED_FRACTION,
            "passed": bool(ok),
        }
    if system_batch and system_batch > 1:
        workload = workload_builder(int(per_seed[0]["seed"]), system_batch)
        chains = [c for token in token_chains(workload) for c in token]
        timing = dram_timing(cfg).replaced(refresh_enabled=False,
                                           ecc_enabled=False)
        evals = {m: _trace_eval(cache, m, seed0_points[m], chains, timing,
                                cfg, units, "t4sys") for m in MODES}
        mx, it = evals["mxfp4"], evals["int4"]
        out["system_secondary"] = {
            "tokens": system_batch,
            "makespan_ratio": _ratio(it["makespan_cycles"],
                                     mx["makespan_cycles"]),
            "mxfp4_makespan_cycles": mx["makespan_cycles"],
            "int4_makespan_cycles": it["makespan_cycles"],
            "note": ("seed 0 only; the routing trace changes labels, not "
                     "request shapes, so this number is seed-invariant."),
        }
    out["passed"] = bool(passes)
    return out


def _t5(per_seed, cache, cfg, units, seed0_points, workload_builder) -> dict:
    timing = dram_timing(cfg).replaced(ecc_enabled=True)  # refresh stays on
    workload = workload_builder(int(per_seed[0]["seed"]), 1)
    chains = chains_for_token(workload, 0)
    evals = {m: _trace_eval(cache, m, seed0_points[m], chains, timing, cfg,
                            units, "t5") for m in MODES}
    mx, it = evals["mxfp4"], evals["int4"]
    ratio = _ratio(it["makespan_cycles"], mx["makespan_cycles"])
    per_seed_t5 = [{"seed": r["seed"], "makespan_ratio": ratio}
                   for r in per_seed]
    stats = _bootstrap([r["makespan_ratio"] for r in per_seed_t5])
    out = {
        "cycle_metric": "dram makespan (refresh+ECC enabled)",
        "threshold": T5_CYCLE_MIN,
        "refresh_enabled": True,
        "ecc_enabled": True,
        "mxfp4": {"makespan_cycles": mx["makespan_cycles"],
                  "energy_pj": mx["energy_pj"],
                  "refresh_bank_busy_fraction":
                      mx["refresh_bank_busy_fraction"],
                  "ecc_overhead_fraction": mx["ecc_overhead_fraction"]},
        "int4": {"makespan_cycles": it["makespan_cycles"],
                 "energy_pj": it["energy_pj"],
                 "refresh_bank_busy_fraction":
                     it["refresh_bank_busy_fraction"],
                 "ecc_overhead_fraction": it["ecc_overhead_fraction"]},
        "makespan_ratio": stats,
        "per_seed": per_seed_t5,
        "passed": bool(ratio is not None and ratio >= T5_CYCLE_MIN),
    }
    return out


def _t6(cfg, units, seed: int, batches) -> dict:
    topo = ExpertTopology.from_config(cfg)
    results = {}
    for batch in batches:
        workload = build_workload(WorkloadParams(batch=batch, seed=seed))
        cmp = compare_legal_schedules(topo, units=units,
                                      tokens=token_chains(workload),
                                      min_win=T6_MIN_WIN)
        results[str(batch)] = {
            "tokens": batch,
            "makespan_ratio_fcfs_over_pipeline":
                cmp["makespan_ratio_fcfs_over_pipeline"],
            "min_win": cmp["min_win"],
            "scheduling_win": cmp["scheduling_win"],
            "result": cmp["result"],
            "legal_fcfs": cmp["legal_fcfs"],
            "token_pipeline": cmp["token_pipeline"],
        }
    primary = results.get("1")
    return {
        "baseline": "dependency-legal FCFS",
        "units": units,
        "seed": seed,
        "note": ("routing labels do not change request counts or shapes in "
                 "this model; the comparison is seed-invariant."),
        "by_batch": results,
        "scheduling_win": bool(primary and primary["scheduling_win"]),
        "result": primary["result"] if primary else "not_run",
    }


def _energy_sensitivity_from_trace(t3: dict, cfg: dict) -> dict:
    """Re-derive the T3 energy ratio as a function of e_sa."""
    per_seed = t3["per_seed"]
    rows = []
    e_sa0 = float(cfg["energy"]["e_sa_pj_per_element_bit"])
    mx = per_seed[0]
    # From evaluate_chain_trace: total = dram + sa + adc; sa = ops * e_sa0.
    # Store the components in the T3 cache is not serialized, so recompute the
    # SA ops from the cycle counts: one element-bit op per MAC step per lane.
    # mac_steps_total * rows_parallel * mac_lanes == element_bits * planes.
    # sa_cycles = mac_steps_total * t_mac, so ops = sa_cycles/t_mac*rows*lane.
    cfg_timing = dram_timing(cfg)
    lanes = cfg_timing.rows_parallel * cfg_timing.mac_lanes
    ops = {}
    for mode, cycles_key, energy_key in (
            ("mxfp4", "mxfp4_sa_cycles", "mxfp4_energy_pj"),
            ("int4", "int4_sa_cycles", "int4_energy_pj")):
        ops[mode] = (mx[cycles_key] / cfg_timing.t_mac) * lanes
        rows.append((mode, ops[mode], mx[energy_key]))
    sa_energy = {m: o * e_sa0 for m, o, _ in rows}
    dram_adc = {m: mx[m + "_energy_pj"] - sa_energy[m] for m in MODES}
    grid = []
    for e in (0.005, 0.01, 0.02, 0.04):
        totals = {m: dram_adc[m] + ops[m] * e for m in MODES}
        grid.append({"e_sa_pj_per_element_bit": e,
                     "energy_ratio": _ratio(totals["int4"],
                                            totals["mxfp4"])})
    # e at which the ratio crosses T3_ENERGY_MIN.
    num = T3_ENERGY_MIN * dram_adc["mxfp4"] - dram_adc["int4"]
    den = ops["int4"] - T3_ENERGY_MIN * ops["mxfp4"]
    breakeven = (num / den) if den else None
    return {
        "grid": grid,
        "breakeven_e_sa_for_ratio_1_20": breakeven,
        "note": ("the T3 energy verdict depends on the assumed e_sa; the "
                 "grid and break-even make that dependence explicit."),
    }


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def build_report(config_path: str, dram_path: str, units: int, seeds: int,
                 batches: list, system_batch: int) -> dict:
    digest = verify()  # raises PreregMismatch if the frozen doc changed
    config = ModelConfig.from_json(config_path)
    cfg = load_dram_config(dram_path)
    topo = ExpertTopology.from_config(config)

    def workload_builder(seed: int, batch: int) -> dict:
        return build_workload(WorkloadParams(batch=batch, seed=seed))

    seed_list = list(range(int(seeds)))
    t1, t2 = _t1_t2(cfg, dram_path)
    t3, cache, per_seed = _t3(seed_list, cfg, units, workload_builder)

    seed0_points = {mode: mech.operating_point(mech.ensemble(seed_list[0]),
                                               mode) for mode in MODES}
    t4 = _t4(batches, per_seed, cache, cfg, units, seed0_points,
             workload_builder, system_batch)
    t5 = _t5(per_seed, cache, cfg, units, seed0_points, workload_builder)
    t6 = _t6(config, units, seed_list[0], [b for b in batches if b in (1, 8)])

    trusted = bool(t1["passed"] and t2["passed"])
    t3["energy_sensitivity"] = _energy_sensitivity_from_trace(t3, cfg)
    # T2 break-even reporting uses the T3 mxfp4 trace components.
    mx0 = t3["per_seed"][0]
    cfg_timing = dram_timing(cfg)
    lanes = cfg_timing.rows_parallel * cfg_timing.mac_lanes
    sa_ops = (mx0["mxfp4_sa_cycles"] / cfg_timing.t_mac) * lanes
    sa_energy = sa_ops * float(cfg["energy"]["e_sa_pj_per_element_bit"])
    dram_energy = mx0["mxfp4_energy_pj"] - sa_energy
    t2["break_even"] = {
        "trace": "one token, mxfp4, matched operating point",
        "sa_element_bit_ops": sa_ops,
        "sa_energy_pj": sa_energy,
        "dram_plus_adc_energy_pj": dram_energy,
        "breakeven_pj_per_element_bit": (dram_energy / sa_ops
                                         if sa_ops else None),
    }

    if not trusted:
        verdict = "simulation_untrusted"
    elif t3["passed"]:
        verdict = "mechanism_supported"
    else:
        verdict = "mechanism_negative"

    hypotheses = {
        "T1": {"passed": bool(t1["passed"]),
               "benchmarks": t1["count"],
               "external_calibration_present": bool(t1["external"]),
               "external_passed": (t1["external"]["passed"]
                                   if t1["external"] else None)},
        "T2": {"passed": bool(t2["passed"]),
               "energy_vectors": t2["energy_vectors"]["count"],
               "max_energy_rel_error": max(
                   [c["rel_error"] for v in t2["energy_vectors"]["vectors"]
                    for c in v["checks"]] or [0.0]),
               "command_energy_passed": all(c["passed"] for c in
                                            t2["command_energy_checks"])},
        "T3": {"passed": bool(t3["passed"]),
               "cycle_ratio": t3["cycle_ratio"],
               "energy_ratio": t3["energy_ratio"],
               "system_makespan_ratio": t3["system_makespan_ratio"]},
        "T4": {"passed": bool(t4["passed"]), "batches": t4["batches"],
               "system_secondary": t4["system_secondary"]},
        "T5": {"passed": bool(t5["passed"]),
               "makespan_ratio": t5["makespan_ratio"]},
        "T6": {"result": t6["result"],
               "scheduling_win": t6["scheduling_win"],
               "ratio_by_batch": {k: v["makespan_ratio_fcfs_over_pipeline"]
                                  for k, v in t6["by_batch"].items()}},
    }

    return {
        "schema": SCHEMA,
        "simulated": True,
        "generated_by": "scripts/experiments_stage2.py",
        "prereg": {"path": "docs/STAGE2_PREREG.md", "sha256": digest,
                   "verified": True},
        "config": {"path": config_path, "name": config.name,
                   "expert_dtype": config.expert_dtype},
        "dram": {"path": dram_path,
                 "timing": dram_timing(cfg).to_dict(),
                 "command_energies_pj": command_energies_pj(cfg),
                 "units": units},
        "workload": {
            "params": WorkloadParams(batch=1, seed=seed_list[0]).to_dict(),
            "batches": batches,
            "v4flash_topology": {
                "hidden": topo.hidden, "inter": topo.inter,
                "layers": topo.layers, "topk": topo.topk,
                "shared": topo.shared, "total_chains": topo.total_chains,
            },
            "note": ("routing changes expert labels only; every chain has "
                     "the same three GEMV shapes, so timing and energy are "
                     "seed-invariant in this model."),
        },
        "t1": t1,
        "t2": t2,
        "t3": t3,
        "t4": t4,
        "t5": t5,
        "t6": t6,
        "hypotheses": hypotheses,
        "verdict": verdict,
        "caveats": [
            "SIMULATED: deterministic simulator output, not silicon.",
            ("Accuracy is estimated on a 32-tile Monte Carlo GEMV ensemble; "
             "the literal 903-GEMV numerical sweep is intractable in pure "
             "Python. Cycle and energy arithmetic use the real trace."),
            ("Routing labels do not affect request shapes or counts, so the "
             "per-seed timing/energy ratios are identical by construction; "
             "seed variation exercises the accuracy operating point."),
            ("The 0.5 dB accuracy window is not reachable with integer ADC "
             "bits; the pre-registered fallback (closest point >= 20 dB) is "
             "used and every such seed is flagged."),
            ("T3 primary cycles are sense-amp MAC cycles. The full-DRAM "
             "makespan ratio (~1.22-1.25) is reported separately and is "
             "below the T3 cycle threshold; only the SA-cycle metric passes."),
            ("Adaptive truncation is bound-driven and engages only at loose "
             "epsilon; it is reported as sensitivity, never in the verdict."),
            ("ECC is a first-order MAC-cycle overhead, not a code model."),
            ("The +/-15% datasheet band is a consistency check against the "
             "same public equation with rounded inputs, not independent "
             "validation."),
            ("PAGE is an external paper name only; no reproduction of its "
             "14.2x and no first/unique claim."),
            ("No external Ramulator2 calibration file present."
             if not RAMULATOR_PATH.is_file() else
             "External calibration candidate is present and checked under T1."),
        ],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v4flash.json")
    ap.add_argument("--dram", default="configs/pud_dram.json")
    ap.add_argument("--units", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=64)
    ap.add_argument("--batch", default="1,8,64")
    ap.add_argument("--system-batch", type=int, default=8,
                    help="batch used for the secondary system-level T4 run; "
                         "0 disables")
    ap.add_argument("--out", default="build/stage2.json")
    args = ap.parse_args(argv)

    if args.seeds < 1:
        raise SystemExit("--seeds must be positive")
    try:
        report = build_report(args.config, args.dram, args.units, args.seeds,
                              _parse_batches(args.batch), args.system_batch)
    except PreregMismatch as exc:
        print("PREREG CHECK FAILED: %s" % exc, file=sys.stderr)
        return 2
    report = _clean(report)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")

    h = report["hypotheses"]
    print("PUD Stage 2 experiments (%s, SIMULATED)" % SCHEMA)
    print("  T1 JEDEC exact: %s (%d benchmarks, external=%s)"
          % (h["T1"]["passed"], h["T1"]["benchmarks"],
             h["T1"]["external_calibration_present"]))
    print("  T2 energy: %s (max rel err %.2e)"
          % (h["T2"]["passed"], h["T2"]["max_energy_rel_error"]))
    print("  T3 sa-cycle ratio %.4f CI95 [%.4f, %.4f]; energy ratio %.4f "
          "CI95 [%.4f, %.4f] -> %s"
          % (h["T3"]["cycle_ratio"]["mean"], *h["T3"]["cycle_ratio"]["ci95"],
             h["T3"]["energy_ratio"]["mean"],
             *h["T3"]["energy_ratio"]["ci95"], h["T3"]["passed"]))
    print("  T3 system makespan ratio %.4f (secondary)"
          % h["T3"]["system_makespan_ratio"]["mean"])
    print("  T4 batching: %s; T5 refresh+ECC: %s (ratio %.4f); T6: %s"
          % (h["T4"]["passed"], h["T5"]["passed"],
             h["T5"]["makespan_ratio"]["mean"], h["T6"]["result"]))
    print("  verdict=%s" % report["verdict"])
    print("  wrote %s" % out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
