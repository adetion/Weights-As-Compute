import pytest

from sdq.pud.dram import DramRequest, dram_timing, load_dram_config, run_requests
from sdq.pud.dram_energy import (command_energies_pj, energy_from_counts,
                                 energy_report)

CFG = load_dram_config()
NO_REFRESH = dram_timing(CFG).replaced(refresh_enabled=False)


def test_per_command_energies_match_documented_equations():
    pc = command_energies_pj(CFG)
    assert pc["act_pj"] == pytest.approx(576.0)
    assert pc["pre_pj"] == pytest.approx(252.0)
    assert pc["rd_pj"] == pytest.approx(390.0)
    assert pc["wr_pj"] == pytest.approx(360.0)
    assert pc["ref_pj"] == pytest.approx(29400.0)
    assert pc["background_pj_per_ns"] == pytest.approx(36.0)


def test_energy_from_counts_matches_manual_vector():
    out = energy_from_counts({"act": 10, "pre": 10}, 1000, 0, 0, CFG)
    assert out["act_pj"] == pytest.approx(5760.0)
    assert out["pre_pj"] == pytest.approx(2520.0)
    assert out["background_pj"] == pytest.approx(22500.0)
    assert out["total_pj"] == pytest.approx(30780.0)


def test_sa_energy_scales_with_planes():
    one = energy_from_counts({}, 0, 51200, 0, CFG)
    four = energy_from_counts({}, 0, 204800, 0, CFG)
    assert four["sa_pj"] == pytest.approx(4 * one["sa_pj"])


def test_adc_energy_scales_with_bits():
    out = energy_from_counts({}, 0, 0, 4096 * 8, CFG)
    assert out["adc_pj"] == pytest.approx(4096 * 8 * 0.02)


def test_break_even_reconstructs_dram_energy():
    out = energy_from_counts({"act": 10, "pre": 10}, 1000, 51200, 0, CFG)
    assert (out["sa_breakeven_pj_per_element_bit"] * 51200
            == pytest.approx(out["dram_pj"]))


def test_energy_report_sums_components():
    reqs = [DramRequest("w1", 2048, 4096, planes=3, adc_bits=4),
            DramRequest("w2", 4096, 2048, planes=3, adc_bits=4)]
    sim = run_requests(reqs, NO_REFRESH, units=4)
    report = energy_report(sim, CFG)
    assert report["total_pj"] == pytest.approx(
        report["dram_pj"] + report["sa_pj"] + report["adc_pj"])
    assert report["sa_pj"] > 0 and report["adc_pj"] > 0
    assert report["sa_element_bit_ops"] > 0
    assert report["adc_bit_ops"] == sum(r["rows"] * 4
                                        for r in sim["per_request"])


def test_energy_report_accepts_refresh_and_ecc():
    cfg = load_dram_config()
    timing = dram_timing(cfg)
    sim = run_requests([DramRequest("w1", 2048, 4096)], timing, units=1)
    report = energy_report(sim, cfg)
    assert report["ref_pj"] > 0
    assert report["counts"]["ref"] > 0
    assert report["total_pj"] > 0
