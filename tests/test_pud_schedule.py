"""Equal-work assertions and dependency legality for the two schedulers."""
import pytest

from sdq.config import ModelConfig
from sdq.pud.rtl_ref import CycleTiming
from sdq.pud.schedule import (Chain, chains, compare_legal_schedules,
                              compare_schedules, run_dependency_aware,
                              run_expert_fcfs, run_legal_fcfs,
                              run_token_pipeline)
from sdq.pud.shapes import ExpertTopology


def _topo():
    return ExpertTopology(hidden=256, inter=128, layers=2, topk=2, shared=1)


def test_chain_inventory():
    topo = _topo()
    cs = chains(topo)
    assert len(cs) == topo.total_chains == 6
    assert all(isinstance(c, Chain) for c in cs)
    routed = [c for c in cs if not c.shared]
    shared = [c for c in cs if c.shared]
    assert len(routed) == 4 and len(shared) == 2
    assert [r.name[-2:] for r in cs[0].requests] == ["w1", "w3", "w2"]
    assert [len(c.requests) for c in cs] == [3] * 6


def test_units_must_divide_banks():
    with pytest.raises(ValueError):
        run_expert_fcfs(_topo(), units=3)
    with pytest.raises(ValueError):
        run_dependency_aware(_topo(), units=0)


def test_fcfs_is_deterministic_and_contiguous():
    a = run_expert_fcfs(_topo(), units=2)
    b = run_expert_fcfs(_topo(), units=2)
    assert a == b
    for chain in a["per_chain"]:
        reqs = chain["requests"]
        assert len({r["unit"] for r in reqs}) == 1
        for prev, nxt in zip(reqs, reqs[1:]):
            assert nxt["start_cycle"] == prev["finish_cycle"]


def test_dependency_ordering_and_layer_barrier():
    topo = _topo()
    dep = run_dependency_aware(topo, units=2)
    for chain in dep["per_chain"]:
        w1, w3, w2 = chain["requests"]
        assert w2["start_cycle"] >= w1["finish_cycle"]
        assert w2["start_cycle"] >= w3["finish_cycle"]
    spans = dep["layer_spans"]
    assert [s["layer"] for s in spans] == [0, 1]
    for chain in dep["per_chain"]:
        if chain["layer"] == 1:
            assert chain["start_cycle"] >= spans[0]["finish_cycle"]


@pytest.mark.parametrize("units", [1, 2, 4])
def test_identical_work_across_schedulers(units):
    topo = _topo()
    cmp = compare_schedules(topo, units=units)
    assert cmp["macs_equal"] is True
    assert cmp["macs"] == 6 * 3 * 256 * 128
    assert cmp["interface_bytes"] == cmp["expert_fcfs"]["interface_bytes"]
    for name in ("expert_fcfs", "dependency_aware"):
        s = cmp[name]
        assert s["utilization"] <= 1.0
        assert s["makespan_cycles"] >= s["busy_cycles"] / units


def test_single_engine_serializes_everything():
    topo = _topo()
    timing = CycleTiming()
    fcfs = run_expert_fcfs(topo, timing, units=1)
    dep = run_dependency_aware(topo, timing, units=1)
    assert fcfs["makespan_cycles"] == dep["makespan_cycles"] == 6 * 34


def test_v4flash_scale_is_balanced_work():
    cfg = ModelConfig.from_json("configs/v4flash.json")
    topo = ExpertTopology.from_config(cfg)
    cmp = compare_schedules(topo, units=4)
    assert cmp["macs_equal"] is True
    assert cmp["macs"] == 301 * 3 * 4096 * 2048
    assert cmp["expert_fcfs"]["chains"] == 301
    assert cmp["dependency_aware"]["layer_spans"][-1]["layer"] == 42


def test_legal_fcfs_respects_w2_and_layer_dependencies():
    topo = _topo()
    out = run_legal_fcfs(topo, units=2)
    chains_by = {r["chain"]: r for r in out["per_chain"]}
    for rec in chains_by.values():
        reqs = rec["requests"]
        assert len(reqs) == 3
        w1, w3, w2 = reqs
        assert w2["start_cycle"] >= max(w1["finish_cycle"],
                                        w3["finish_cycle"])
    for layer in range(1, topo.layers):
        prev_end = max(r["finish_cycle"] for r in out["per_chain"]
                       if r["layer"] == layer - 1)
        next_start = min(r["start_cycle"] for r in out["per_chain"]
                         if r["layer"] == layer)
        assert next_start >= prev_end


def test_legal_fcfs_and_pipeline_do_identical_work():
    topo = _topo()
    cmp = compare_legal_schedules(topo, units=2)
    assert cmp["macs_equal"] is True
    assert cmp["legal_fcfs"]["macs"] == cmp["token_pipeline"]["macs"]
    assert (cmp["legal_fcfs"]["interface_bytes"]
            == cmp["token_pipeline"]["interface_bytes"])


def test_single_token_has_no_scheduling_win():
    topo = _topo()
    cmp = compare_legal_schedules(topo, units=2)
    assert cmp["makespan_ratio_fcfs_over_pipeline"] == 1.0
    assert cmp["scheduling_win"] is False
    assert cmp["result"] == "null"


def test_pipeline_never_worse_than_legal_fcfs_with_two_tokens():
    topo = _topo()
    tokens = [chains(topo), chains(topo)]
    cmp = compare_legal_schedules(topo, units=2, tokens=tokens)
    assert cmp["tokens"] == 2
    assert cmp["makespan_ratio_fcfs_over_pipeline"] >= 1.0


def test_pipeline_dependency_order_with_two_tokens():
    topo = _topo()
    tokens = [chains(topo), chains(topo)]
    out = run_token_pipeline(topo, units=2, tokens=tokens)
    for tok in range(2):
        recs = [r for r in out["per_chain"] if r["token"] == tok]
        for layer in range(1, topo.layers):
            prev_end = max(r["finish_cycle"] for r in recs
                           if r["layer"] == layer - 1)
            next_start = min(r["start_cycle"] for r in recs
                             if r["layer"] == layer)
            assert next_start >= prev_end
