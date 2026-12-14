"""Exact arithmetic for the three MoE interface-traffic dataflows."""
import pytest

from sdq.config import ModelConfig
from sdq.pud.fusion import (expert_fused_traffic, layer_fused_traffic,
                            page_style_traffic, traffic_report)
from sdq.pud.hwconfig import pud_params
from sdq.pud.model import expert_cost
from sdq.pud.shapes import ExpertTopology


def _v4_topo():
    cfg = ModelConfig.from_json("configs/v4flash.json")
    return ExpertTopology.from_config(cfg)


def test_topology_from_v4flash():
    topo = _v4_topo()
    assert (topo.hidden, topo.inter, topo.layers) == (4096, 2048, 43)
    assert (topo.topk, topo.shared) == (6, 1)
    assert topo.per_layer == 7
    assert topo.routed_chains == 258
    assert topo.shared_chains == 43
    assert topo.total_chains == 301


def test_page_style_equals_per_gemv_expert_cost():
    topo = _v4_topo()
    params = pud_params()
    traffic = page_style_traffic(topo, params)
    per = expert_cost(params, topo.hidden, topo.inter)["total"]
    assert traffic["per_expert_bytes"] == per["interface_bytes"] == 53248
    assert traffic["total_bytes"] == 53248 * 301 == 16027648


def test_expert_fused_is_activation_in_plus_w2_out():
    topo = _v4_topo()
    params = pud_params()
    traffic = expert_fused_traffic(topo, params)
    activation_in = topo.hidden * topo.bytes_in
    w2_out = topo.hidden * topo.bytes_out
    assert traffic["per_expert_bytes"] == activation_in + w2_out == 24576
    assert traffic["total_bytes"] == 24576 * 301 == 7397376


def test_layer_fused_adds_routing_weights_once_per_layer():
    topo = _v4_topo()
    params = pud_params()
    traffic = layer_fused_traffic(topo, params)
    expected = 4096 * 2 + 4096 * 4 + 7 * 4
    assert traffic["per_layer_bytes"] == expected == 24604
    assert traffic["total_bytes"] == 24604 * 43 == 1057972


def test_traffic_report_ratios():
    topo = _v4_topo()
    report = traffic_report(topo, pud_params())
    base = report["page_style"]["total_bytes"]
    expert = report["expert_fused"]
    layer = report["layer_fused"]
    assert expert["fraction_of_baseline"] == pytest.approx(7397376 / base)
    assert expert["fraction_of_baseline"] < 0.5
    assert layer["fraction_of_baseline"] == pytest.approx(1057972 / base)
    assert layer["fraction_of_baseline"] < 0.125
    assert layer["reduction_x"] == pytest.approx(base / 1057972)


def test_weights_never_cross_interface():
    """Page-style traffic depends only on shape, never on weight residency."""
    params = pud_params()
    small = ExpertTopology(hidden=8, inter=4, layers=1, topk=1, shared=1)
    traffic = page_style_traffic(small, params)
    # w1/w3: 8*2 in + 4*4 out; w2: 4*2 in + 8*4 out
    assert traffic["per_expert_bytes"] == 2 * (16 + 16) + (8 + 32) == 104
    assert traffic["total_bytes"] == 208
    assert expert_fused_traffic(small, params)["total_bytes"] == 2 * 48
    assert layer_fused_traffic(small, params)["total_bytes"] == 48 + 8


def test_topology_validation():
    with pytest.raises(ValueError):
        ExpertTopology(hidden=0, inter=4, layers=1, topk=1).validate()
    with pytest.raises(ValueError):
        ExpertTopology(hidden=8, inter=4, layers=1, topk=0, shared=0).validate()
    with pytest.raises(ValueError):
        ExpertTopology(hidden=8, inter=4, layers=1, topk=-1).validate()
