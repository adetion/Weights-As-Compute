import pytest

from sdq.pud.dram import (DramRequest, DramSimulator, dram_timing,
                          load_dram_config, ns_to_cycles, run_commands,
                          run_requests)

CFG = load_dram_config()
TIMING = dram_timing(CFG)
NO_REFRESH = TIMING.replaced(refresh_enabled=False)


def _expert_requests():
    return [DramRequest("w1", 2048, 4096), DramRequest("w3", 2048, 4096),
            DramRequest("w2", 4096, 2048)]


def test_ns_to_cycles_rounds_up():
    assert ns_to_cycles(15.0, 0.625) == 24
    assert ns_to_cycles(14.0, 0.625) == 23
    assert ns_to_cycles(32.0, 0.625) == 52
    with pytest.raises(ValueError):
        ns_to_cycles(-1.0, 0.625)


def test_act_pre_command_benchmark():
    out = run_commands([["act", 0, 0], ["pre", 0]], NO_REFRESH)
    assert out["finish_cycles"] == 75
    assert out["counts"]["act"] == 1 and out["counts"]["pre"] == 1


def test_mac_steps_extend_past_tras():
    out = run_commands([["act", 0, 0], ["mac", 0, 32], ["pre", 0]], NO_REFRESH)
    assert out["finish_cycles"] == 111


def test_row_conflict_requires_precharge():
    sim = DramSimulator(NO_REFRESH)
    sim.act(0, 0)
    with pytest.raises(ValueError):
        sim.act(0, 1)
    sim.pre(0)
    sim.act(0, 1)


def test_mac_requires_active_bank():
    sim = DramSimulator(NO_REFRESH)
    with pytest.raises(ValueError):
        sim.mac(0, 1)


def test_expert_request_counts_are_balanced():
    result = run_requests(_expert_requests(), NO_REFRESH, units=1)
    counts = result["counts"]
    assert counts["act"] == counts["pre"] == 1024
    assert counts["mac_steps"] == 64 * 8 * 32 + 64 * 8 * 32 + 32 * 16 * 32
    assert counts["ref"] == 0
    assert result["refresh_count"] == 0
    assert 0 <= result["refresh_bank_busy_fraction"] <= 1


def test_mac_steps_override_is_honored():
    req = DramRequest("tile", 4096, 2048, mac_steps=8, planes=2)
    result = run_requests([req], NO_REFRESH, units=1)
    per = result["per_request"][0]
    assert per["mac_steps"] == 8
    assert per["mac_steps_total"] == 8 * 16 * 32
    assert per["planes"] == 2


def test_requests_are_deterministic():
    a = run_requests(_expert_requests(), TIMING, units=4)
    b = run_requests(_expert_requests(), TIMING, units=4)
    assert a == b


def test_refresh_enabled_increases_makespan_and_counts():
    off = run_requests(_expert_requests(), NO_REFRESH, units=1)
    on = run_requests(_expert_requests(), TIMING, units=1)
    assert off["counts"]["ref"] == 0
    assert on["counts"]["ref"] > 0
    assert on["makespan_cycles"] >= off["makespan_cycles"]
    assert on["refresh_count"] > 0


def test_ecc_adds_mac_cycles():
    base = run_requests(_expert_requests(), NO_REFRESH, units=1)
    ecc = run_requests(_expert_requests(),
                       NO_REFRESH.replaced(ecc_enabled=True), units=1)
    assert base["counts"]["ecc_extra_cycles"] == 0
    assert ecc["counts"]["ecc_extra_cycles"] > 0
    assert ecc["makespan_cycles"] > base["makespan_cycles"]
    assert ecc["ecc_overhead_fraction"] > 0


def test_units_must_divide_banks():
    with pytest.raises(ValueError):
        run_requests(_expert_requests(), NO_REFRESH, units=3)
    with pytest.raises(ValueError):
        run_requests(_expert_requests(), NO_REFRESH, units=0)


def test_fcfs_assigns_ties_in_order():
    result = run_requests(_expert_requests(), NO_REFRESH, units=4)
    assert [r["unit"] for r in result["per_request"]] == [0, 1, 2]


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        run_requests(_expert_requests(), NO_REFRESH, units=1, policy="sjf")
