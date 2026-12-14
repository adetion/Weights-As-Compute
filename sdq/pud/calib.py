"""Calibration checks for the Stage 2 DRAM timing and energy simulators.

T1: exact equality against the hand-derived JEDEC microbenchmarks in
``docs/calib_jedec.json``. If ``docs/calib_ramulator.json`` exists, its cycle
numbers are compared as an optional external calibration (<=2%); absence is
recorded, never treated as a pass.

T2: relative error <= 1e-9 against the closed-form energy vectors in
``docs/calib_energy.json``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .dram import (dram_timing, load_dram_config, run_commands)
from .dram_energy import energy_from_counts

ROOT = Path(__file__).resolve().parents[2]
JEDEC_PATH = ROOT / "docs" / "calib_jedec.json"
ENERGY_PATH = ROOT / "docs" / "calib_energy.json"
RAMULATOR_PATH = ROOT / "docs" / "calib_ramulator.json"
EXTERNAL_TOLERANCE = 0.02


def _load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def run_jedec(path: Optional[Path] = None,
              external_path: Optional[Path] = None,
              config_path: Optional[str] = None) -> dict:
    data = _load(path or JEDEC_PATH)
    cfg = load_dram_config(config_path)
    timing = dram_timing(cfg)
    rows = []
    for bench in data["benchmarks"]:
        t = timing.replaced(**bench.get("timing_overrides", {}))
        offsets = None
        if "first_refresh" in bench:
            offsets = [int(bench["first_refresh"])] * t.banks
        result = run_commands(bench["commands"], t,
                              first_refresh_offsets=offsets)
        actual = result["finish_cycles"]
        expected = int(bench["expected_finish"])
        rows.append({
            "name": bench["name"],
            "expected_cycles": expected,
            "actual_cycles": actual,
            "passed": actual == expected,
            "derivation": bench.get("derivation", ""),
        })
    passed = all(r["passed"] for r in rows)

    external = None
    ext_path = external_path or RAMULATOR_PATH
    if ext_path.is_file():
        ext = _load(ext_path)
        by_name = {r["name"]: r["actual_cycles"] for r in rows}
        checks = []
        for entry in ext.get("benchmarks", []):
            name = entry["name"]
            if name not in by_name:
                checks.append({"name": name, "status": "missing_local"})
                continue
            ref = float(entry["cycles"])
            err = abs(by_name[name] - ref) / ref if ref else float("inf")
            checks.append({"name": name, "cycles": by_name[name],
                           "external_cycles": ref,
                           "relative_error": err,
                           "passed": err <= EXTERNAL_TOLERANCE})
        external = {
            "path": str(ext_path),
            "tolerance": EXTERNAL_TOLERANCE,
            "checks": checks,
            "passed": bool(checks) and all(c.get("passed", False)
                                           for c in checks),
        }
    return {
        "benchmarks": rows,
        "count": len(rows),
        "passed": passed and len(rows) >= 12,
        "external": external,
        "status": "SIMULATED",
    }


def run_energy(path: Optional[Path] = None,
               config_path: Optional[str] = None) -> dict:
    data = _load(path or ENERGY_PATH)
    cfg = load_dram_config(config_path)
    tol = float(data.get("tolerance_rel", 1e-9))
    rows = []
    for vec in data["vectors"]:
        got = energy_from_counts(vec["counts"], vec["makespan_cycles"],
                                 vec["sa_element_bit_ops"],
                                 vec["adc_bit_ops"], cfg)
        checks = []
        for key, expected in vec["expected"].items():
            actual = float(got[key])
            denom = abs(expected) if expected else 1.0
            rel = abs(actual - expected) / denom
            checks.append({"field": key, "expected": expected,
                           "actual": actual, "rel_error": rel,
                           "passed": rel <= tol})
        rows.append({"name": vec["name"], "checks": checks,
                     "passed": all(c["passed"] for c in checks)})
    return {
        "vectors": rows,
        "count": len(rows),
        "tolerance_rel": tol,
        "passed": len(rows) >= 8 and all(r["passed"] for r in rows),
        "status": "SIMULATED",
    }


__all__ = ["ROOT", "JEDEC_PATH", "ENERGY_PATH", "RAMULATOR_PATH",
           "EXTERNAL_TOLERANCE", "run_jedec", "run_energy"]
