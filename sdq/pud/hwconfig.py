"""Loader for the shared PUD hardware configuration (configs/pud_hw.json).

This file is the single source of truth for both the digital RTL parameter
block (rtl/pud_pkg.sv) and the analytical model (PudParams). Keeping one
loader here means the model and the hardware cannot silently drift.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .model import PudParams
from .rtl_ref import CycleTiming

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "pud_hw.json"

# Mappings from the JSON keys to the SystemVerilog parameter identifiers that
# tests/test_pud_params.py parses out of rtl/pud_pkg.sv.
CYCLE_TO_RTL = {
    "banks": "BANKS",
    "rows_parallel": "ROWS_PARALLEL",
    "mac_lanes": "MAC_LANES",
    "t_rcd": "T_RCD",
    "t_mac": "T_MAC",
    "t_rp": "T_RP",
}
INTERFACE_TO_RTL = {
    "csr_addr_bits": "CSR_ADDR_BITS",
    "csr_data_bits": "CSR_DATA_BITS",
    "act_stream_bits": "ACT_W",
    "result_stream_bits": "RES_W",
    "engines": "MAX_ENGINES",
}


def load_hw_config(path: Optional[str] = None) -> dict:
    with open(path or DEFAULT_PATH, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if cfg.get("schema") != "pud_hw/v1":
        raise ValueError("unsupported pud_hw schema: %r" % (cfg.get("schema"),))
    return cfg


def cycle_timing(cfg: Optional[dict] = None) -> CycleTiming:
    cfg = cfg or load_hw_config()
    return CycleTiming(**cfg["cycle_timing"])


def pud_params(cfg: Optional[dict] = None) -> PudParams:
    """PudParams from the physical block of the shared hardware config."""
    cfg = cfg or load_hw_config()
    params = PudParams.from_dict(cfg["physical"])
    return params


@dataclass(frozen=True)
class Ddr4Timing:
    """COTS DDR4 parameters compatible with the PAGE paper's Table 1.

    MODEL_ONLY: used for same-plane timing sensitivity arithmetic, not a
    datasheet for any part. tRCD is an explicit assumption because the paper's
    Table 1 omits it.
    """

    banks_per_chip: int = 16
    chips: int = 1
    io: int = 8
    rows_per_bank: int = 32768
    cols_per_row: int = 8192
    t_ras_ns: float = 32.0
    t_ras_short_ns: float = 6.0
    t_rp_ns: float = 14.0
    t_rpv_ns: float = 1.5
    t_rcd_ns: float = 15.0
    t_rcd_ns_source: str = "assumption (PAGE Table 1 omits tRCD)"

    def validate(self) -> None:
        for name in ("banks_per_chip", "chips", "io", "rows_per_bank",
                     "cols_per_row"):
            if int(getattr(self, name)) <= 0:
                raise ValueError("%s must be positive" % name)
        for name in ("t_ras_ns", "t_ras_short_ns", "t_rp_ns", "t_rpv_ns",
                     "t_rcd_ns"):
            if float(getattr(self, name)) <= 0:
                raise ValueError("%s must be positive" % name)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["status"] = "MODEL_ONLY"
        return d


def ddr4_timing(cfg: Optional[dict] = None) -> Ddr4Timing:
    cfg = cfg or load_hw_config()
    timing = Ddr4Timing(**cfg["ddr4_page_compat"])
    timing.validate()
    return timing


__all__ = [
    "DEFAULT_PATH",
    "CYCLE_TO_RTL",
    "INTERFACE_TO_RTL",
    "Ddr4Timing",
    "load_hw_config",
    "cycle_timing",
    "pud_params",
    "ddr4_timing",
]
