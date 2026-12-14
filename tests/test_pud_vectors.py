"""Verify docs/pud_vectors.json against the model/rtl_ref oracle.

The committed vectors must equal what the shared config, rtl_ref and model
recompute today. If anyone edits the config or the cycle arithmetic without
regenerating (scripts/gen_pud_vectors.py), this fails. No simulation runs.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sdq.pud.fusion import expert_fused_traffic, layer_fused_traffic
from sdq.pud.hwconfig import cycle_timing, load_hw_config, pud_params
from sdq.pud.model import expert_cost, gemv_cost
from sdq.pud.protocol import PudCommand, make_act_gemv, make_fused_expert_gemv
from sdq.pud.rtl_ref import request_cycles
from sdq.pud.shapes import ExpertTopology

ROOT = Path(__file__).resolve().parents[1]
VECTORS = ROOT / "docs" / "pud_vectors.json"


def _load():
    return json.loads(VECTORS.read_text(encoding="utf-8"))


def test_schema_and_count():
    data = _load()
    assert data["schema"] == "pud_vectors/v1"
    assert len(data["vectors"]) >= 5


def test_committed_cycle_timing_matches_config():
    data = _load()
    timing = cycle_timing(load_hw_config())
    assert data["cycle_timing"] == timing.to_dict()


@pytest.mark.parametrize("case", _load()["vectors"],
                         ids=lambda c: c["name"])
def test_vector_matches_oracle(case):
    timing = cycle_timing(load_hw_config())
    params = pud_params(load_hw_config())
    cmd = case["command"]
    cyc = request_cycles(cmd["rows"], cmd["cols"], timing)
    cost = gemv_cost(params, cmd["rows"], cmd["cols"])
    exp = case["expected"]

    assert exp["groups"] == cyc["groups"]
    assert exp["mac_steps"] == cyc["mac_steps"]
    assert exp["per_group"] == cyc["per_group"]
    assert exp["cycles"] == cyc["cycles"]
    assert exp["mac_en_cycles"] == cyc["groups"] * cyc["mac_steps"]
    assert exp["interface_bytes"] == cost.interface_bytes
    assert exp["macs"] == cost.macs
    assert exp["energy_pj"] == pytest.approx(cost.energy_pj)


@pytest.mark.parametrize("case", _load()["vectors"],
                         ids=lambda c: c["name"])
def test_case_command_roundtrips(case):
    cmd = PudCommand.from_dict(case["command"])
    assert PudCommand.decode(cmd.encode()) == cmd
    # The same command must be reproducible from the make_act_gemv helper.
    assert cmd == make_act_gemv(cmd.rows, cmd.cols, cmd.weight_handle,
                                cmd.act_addr, cmd.out_addr, cmd.user)


def test_known_reference_cases():
    by_name = {c["name"]: c for c in _load()["vectors"]}
    assert by_name["tiny_64x256"]["expected"]["cycles"] == 12
    assert by_name["ref_4096x2048"]["expected"]["cycles"] == 640


def test_fused_schema_and_count():
    fused = _load()["fused_vectors"]
    assert len(fused) >= 2
    for case in fused:
        assert case["command"]["opcode"] == 9
        assert case["command"]["flags"] == 3  # ACCUMULATE | ROUTING_WEIGHTS


@pytest.mark.parametrize("case", _load()["fused_vectors"],
                         ids=lambda c: c["name"])
def test_fused_vector_matches_oracle(case):
    timing = cycle_timing(load_hw_config())
    params = pud_params(load_hw_config())
    t = case["topology"]
    topo = ExpertTopology(hidden=t["hidden"], inter=t["inter"],
                          layers=t["layers"], topk=t["topk"],
                          shared=t["shared"], bytes_in=t["bytes_in"],
                          bytes_out=t["bytes_out"])
    exp = case["expected"]

    engine_cycles = sum(request_cycles(rows, cols, timing)["cycles"]
                        for _, rows, cols in topo.gemvs)
    expert = expert_cost(params, topo.hidden, topo.inter)
    per_expert = expert_fused_traffic(topo, params)
    per_layer = layer_fused_traffic(topo, params)

    assert exp["engine_cycles"] == engine_cycles
    assert exp["activation_bytes"] == topo.hidden * topo.bytes_in
    assert exp["result_bytes"] == topo.hidden * topo.bytes_out
    assert exp["interface_bytes_per_expert"] == per_expert["per_expert_bytes"]
    assert exp["interface_bytes_total"] == per_expert["total_bytes"]
    assert exp["macs_per_expert"] == expert["total"]["macs"]
    assert exp["layer_output_bytes"] == per_layer["per_layer_bytes"]
    assert exp["routing_weight_bytes_per_layer"] == topo.per_layer * 4
    assert exp["chains"] == topo.total_chains


@pytest.mark.parametrize("case", _load()["fused_vectors"],
                         ids=lambda c: c["name"])
def test_fused_command_roundtrips(case):
    cmd = PudCommand.from_dict(case["command"])
    assert PudCommand.decode(cmd.encode()) == cmd
    assert cmd == make_fused_expert_gemv(
        cmd.rows, cmd.cols, cmd.weight_handle, cmd.act_addr, cmd.out_addr,
        cmd.user)


def test_fused_reference_case():
    by_name = {c["name"]: c for c in _load()["fused_vectors"]}
    v4 = by_name["v4flash_expert"]["expected"]
    assert v4["interface_bytes_per_expert"] == 24576
    assert v4["interface_bytes_total"] == 7397376
    assert v4["engine_cycles"] == 1792
    assert v4["macs_per_expert"] == 25165824
    assert v4["routing_weight_bytes_per_layer"] == 28
    assert v4["chains"] == 301


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
