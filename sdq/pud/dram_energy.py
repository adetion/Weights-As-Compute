"""DRAMPower-style command energy + parameterized sense-amp/ADC energy.

STATUS: SIMULATED / first-order. The command terms follow the standard
DRAMPower decomposition (ACT, PRE, RD, WR, REF, background) applied to the
assumed IDD/VDD block in ``configs/pud_dram.json``. The SA/ADC terms are
explicit assumptions, not device physics. Every number is reproducible from
the equations below; none is a measurement.

Equations (pJ, with currents in mA, volts in V, time in ns; mA*V*ns = pJ):

  E_act = (IDD0  - IDD3N) * VDD * tRAS
  E_pre = (IDD0  - IDD3N) * VDD * tRP
  E_rd  = (IDD4R - IDD3N) * VDD * (BL/2) * tCK
  E_wr  = (IDD4W - IDD3N) * VDD * (BL/2) * tCK
  E_ref = (IDD5B - IDD3N) * VDD * tRFC
  E_bg  = IDD3N * VDD * makespan
  E_sa  = element_bit_ops * e_sa_pj_per_element_bit
  E_adc = adc_bit_ops * e_adc_pj_per_output_bit
"""
from __future__ import annotations

from typing import Optional

from .dram import DramTiming, dram_timing, load_dram_config


def _timing_ns(cfg: dict) -> dict:
    return cfg["timing_ns"]


def command_energies_pj(cfg: dict) -> dict:
    """Per-command energies from the documented equations."""
    e = cfg["energy"]
    ns = _timing_ns(cfg)
    tck = float(cfg["tck_ns"])
    vdd = float(e["vdd_v"])
    idd0 = float(e["idd0_ma"])
    idd3n = float(e["idd3n_ma"])
    idd4r = float(e["idd4r_ma"])
    idd4w = float(e["idd4w_ma"])
    idd5b = float(e["idd5b_ma"])
    burst_ns = (float(cfg["timing_cycles"]["burst_length"]) / 2.0) * tck
    return {
        "act_pj": (idd0 - idd3n) * vdd * float(ns["t_ras"]),
        "pre_pj": (idd0 - idd3n) * vdd * float(ns["t_rp"]),
        "rd_pj": (idd4r - idd3n) * vdd * burst_ns,
        "wr_pj": (idd4w - idd3n) * vdd * burst_ns,
        "ref_pj": (idd5b - idd3n) * vdd * float(ns["t_rfc"]),
        "background_pj_per_ns": idd3n * vdd,
        "sa_pj_per_element_bit": float(e["e_sa_pj_per_element_bit"]),
        "adc_pj_per_output_bit": float(e["e_adc_pj_per_output_bit"]),
        "tck_ns": tck,
        "vdd_v": vdd,
    }


def energy_from_counts(counts: dict, makespan_cycles: int,
                       sa_element_bit_ops: float, adc_bit_ops: float,
                       cfg: dict) -> dict:
    """Total energy from command counts and SA/ADC operation counts."""
    pc = command_energies_pj(cfg)
    acts = int(counts.get("act", 0))
    pres = int(counts.get("pre", 0))
    rds = int(counts.get("rd", 0))
    wrs = int(counts.get("wr", 0))
    refs = int(counts.get("ref", 0))
    e_act = acts * pc["act_pj"]
    e_pre = pres * pc["pre_pj"]
    e_rd = rds * pc["rd_pj"]
    e_wr = wrs * pc["wr_pj"]
    e_ref = refs * pc["ref_pj"]
    makespan_ns = int(makespan_cycles) * pc["tck_ns"]
    e_bg = pc["background_pj_per_ns"] * makespan_ns
    e_sa = float(sa_element_bit_ops) * pc["sa_pj_per_element_bit"]
    e_adc = float(adc_bit_ops) * pc["adc_pj_per_output_bit"]
    cmd_bg = e_act + e_pre + e_rd + e_wr + e_ref + e_bg
    total = cmd_bg + e_sa + e_adc
    sa_break_even = (cmd_bg / sa_element_bit_ops) if sa_element_bit_ops else None
    return {
        "act_pj": e_act,
        "pre_pj": e_pre,
        "rd_pj": e_rd,
        "wr_pj": e_wr,
        "ref_pj": e_ref,
        "background_pj": e_bg,
        "sa_pj": e_sa,
        "adc_pj": e_adc,
        "dram_pj": cmd_bg,
        "total_pj": total,
        "sa_breakeven_pj_per_element_bit": sa_break_even,
        "per_command_pj": {k: pc[k] for k in
                           ("act_pj", "pre_pj", "rd_pj", "wr_pj", "ref_pj")},
        "assumptions": {
            "sa_pj_per_element_bit": pc["sa_pj_per_element_bit"],
            "adc_pj_per_output_bit": pc["adc_pj_per_output_bit"],
            "source": "assumption; sense-amp physics is not modeled",
        },
    }


def energy_report(sim_result: dict, cfg: Optional[dict] = None,
                  timing: Optional[DramTiming] = None) -> dict:
    """Energy for a ``dram.run_requests`` result, including SA/ADC."""
    cfg = cfg or load_dram_config()
    timing = timing or dram_timing(cfg)
    counts = sim_result["counts"]
    sa_ops = 0.0
    adc_ops = 0.0
    for req in sim_result["per_request"]:
        # mac_steps_total already includes the plane passes (bit-serial
        # schedules pass planes * base steps), so do not scale again here.
        sa_ops += (req["mac_steps_total"] * timing.rows_parallel
                   * timing.mac_lanes)
        adc_ops += req["rows"] * req["adc_bits"]
    report = energy_from_counts(counts, sim_result["makespan_cycles"],
                                sa_ops, adc_ops, cfg)
    report["sa_element_bit_ops"] = sa_ops
    report["adc_bit_ops"] = adc_ops
    report["makespan_cycles"] = sim_result["makespan_cycles"]
    report["counts"] = dict(counts)
    return report


__all__ = ["command_energies_pj", "energy_from_counts", "energy_report"]
