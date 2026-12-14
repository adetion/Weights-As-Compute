"""Assert the digital RTL parameter block matches configs/pud_hw.json.

This is the model<->hardware single-source guard: if someone edits one side
without the other, this test fails. It also checks that PudParams and
CycleTiming load from the same file without drift.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from sdq.pud.hwconfig import (
    CYCLE_TO_RTL,
    INTERFACE_TO_RTL,
    cycle_timing,
    load_hw_config,
    pud_params,
)

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "rtl" / "pud_pkg.sv"

_PARAM_RE = re.compile(r"localparam\s+int\s+(\w+)\s*=\s*(\d+)\s*;")


def _rtl_params() -> dict:
    text = PKG.read_text(encoding="utf-8")
    return {name: int(value) for name, value in _PARAM_RE.findall(text)}


def test_rtl_cycle_timing_matches_config():
    cfg = load_hw_config()
    rtl = _rtl_params()
    for json_key, sv_name in CYCLE_TO_RTL.items():
        assert sv_name in rtl, "missing %s in pud_pkg.sv" % sv_name
        assert rtl[sv_name] == int(cfg["cycle_timing"][json_key]), (
            "%s: rtl=%d json=%d" % (sv_name, rtl[sv_name],
                                    int(cfg["cycle_timing"][json_key])))


def test_rtl_interface_matches_config():
    cfg = load_hw_config()
    rtl = _rtl_params()
    for json_key, sv_name in INTERFACE_TO_RTL.items():
        assert sv_name in rtl, "missing %s in pud_pkg.sv" % sv_name
        assert rtl[sv_name] == int(cfg["interface"][json_key])


def test_model_and_cycle_timing_load_from_same_file():
    cfg = load_hw_config()
    timing = cycle_timing(cfg)
    params = pud_params(cfg)
    assert timing.banks == params.banks == cfg["cycle_timing"]["banks"]
    assert timing.mac_lanes == params.mac_lanes == cfg["cycle_timing"]["mac_lanes"]
    assert timing.rows_parallel == params.rows_parallel


def test_derived_rows_per_group():
    cfg = load_hw_config()
    rtl = _rtl_params()
    assert rtl["ROWS_PARALLEL"] * rtl["BANKS"] == 256


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
