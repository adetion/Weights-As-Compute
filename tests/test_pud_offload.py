"""Hand-checkable latency arithmetic for the offload model."""
import pytest

from sdq.pud.hwconfig import pud_params
from sdq.pud.offload import (DigitalCosts, LinkModel, break_even,
                             compute_ns, digital_ns, digital_ops,
                             latency_report)
from sdq.pud.rtl_ref import CycleTiming
from sdq.pud.shapes import ExpertTopology


def _topo():
    return ExpertTopology(hidden=8, inter=4, layers=1, topk=1, shared=1)


def test_link_model_units():
    link = LinkModel(1.6)
    assert link.bytes_per_ns == 1.6
    assert link.io_ns(160) == pytest.approx(100.0)
    with pytest.raises(ValueError):
        LinkModel(0)
    with pytest.raises(ValueError):
        link.io_ns(-1)


def test_compute_time_is_shared_across_dataflows():
    topo = _topo()
    timing = CycleTiming()
    # 3 GEMVs of 9 cycles each, 2 chains, 1.6 GHz
    assert compute_ns(topo, timing, 1.6) == pytest.approx(2 * 27 / 1.6)


def test_digital_ops_by_dataflow():
    topo = _topo()
    assert digital_ops(topo, "page_style") == 0
    assert digital_ops(topo, "expert_fused") == 16
    assert digital_ops(topo, "layer_fused") == 32
    with pytest.raises(ValueError):
        digital_ops(topo, "bogus")
    assert digital_ns(topo, DigitalCosts(t_ns_per_op=0.5),
                      "layer_fused") == pytest.approx(16.0)


def test_latency_report_exact_small_case():
    topo = _topo()
    params = pud_params()
    report = latency_report(topo, params, CycleTiming(),
                            [LinkModel(1.6)], DigitalCosts())
    band = report["bands"][0]
    page = band["variants"]["page_style"]
    expert = band["variants"]["expert_fused"]
    layer = band["variants"]["layer_fused"]
    compute = 33.75

    assert page["interface_bytes"] == 208
    assert expert["interface_bytes"] == 96
    assert layer["interface_bytes"] == 56
    assert page["io_ns"] == pytest.approx(208 / 1.6)
    assert page["serial_ns"] == pytest.approx(compute + 130.0)
    assert page["overlapped_ns"] == pytest.approx(130.0)
    assert expert["digital_ns"] == pytest.approx(1.6)
    assert layer["digital_ns"] == pytest.approx(3.2)
    assert layer["overlapped_ns"] == pytest.approx(max(compute, 35.0) + 3.2)
    assert layer["serial_reduction_x"] > 1.0


def test_break_even_thresholds():
    topo = _topo()
    params = pud_params()
    out = break_even(topo, params, LinkModel(1.6), 208, 56, "layer_fused")
    assert out["saved_interface_bytes"] == 152
    assert out["saved_io_ns"] == pytest.approx(95.0)
    assert out["digital_ops"] == 32
    assert out["t_ns_per_op_max"] == pytest.approx(95.0 / 32)
    assert out["e_pj_per_op_max"] == pytest.approx(152 * 20.0 / 32)
