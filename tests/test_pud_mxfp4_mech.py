import numpy as np
import pytest

from sdq.pud import mxfp4_mech as mech
from sdq.pud.bitplane import (mac_planes, quantize_int4, quantize_mxfp4,
                              truncate_int4, truncate_mxfp4)
from sdq.pud.dram import dram_timing, load_dram_config
from sdq.pud.schedule import chains
from sdq.pud.shapes import ExpertTopology

CFG = load_dram_config()
NO_REFRESH = dram_timing(CFG).replaced(refresh_enabled=False)


def _topo():
    return ExpertTopology(hidden=256, inter=128, layers=1, topk=1, shared=0)


def test_ensemble_is_deterministic_and_seeded():
    a = mech.ensemble(0, tiles=3, rows=32, cols=64)
    b = mech.ensemble(0, tiles=3, rows=32, cols=64)
    c = mech.ensemble(1, tiles=3, rows=32, cols=64)
    assert len(a) == 3
    assert all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1])
               for x, y in zip(a, b))
    assert not np.array_equal(a[0][0], c[0][0])
    assert a[0][0].shape == (32, 64) and a[0][1].shape == (64,)


def test_trace_points_cover_grid():
    tiles = mech.ensemble(0, tiles=2, rows=32, cols=64)
    pts = mech.trace_points(tiles, "mxfp4", adc_bits_range=(3, 4))
    assert len(pts) == 3 * 2
    assert {(p["magnitude_planes"], p["adc_bits"]) for p in pts} == {
        (p, b) for p in (3, 2, 1) for b in (3, 4)}
    for p in pts:
        assert p["planes"] == mac_planes("mxfp4", p["magnitude_planes"])


def test_full_planes_are_exact_without_adc():
    tiles = mech.ensemble(0, tiles=2, rows=32, cols=64)
    for mode in ("mxfp4", "int4"):
        pts = mech.trace_points(tiles, mode, adc_bits_range=(32,))
        full = [p for p in pts if p["magnitude_planes"] == 3][0]
        assert full["exact"] is True and full["sqnr_db"] is None
        low = [p for p in pts if p["magnitude_planes"] == 1][0]
        assert low["sqnr_db"] is not None


def test_sqnr_rises_with_adc_bits_and_falls_with_truncation():
    tiles = mech.ensemble(0, tiles=2, rows=32, cols=64)
    pts = {(p["magnitude_planes"], p["adc_bits"]): p["sqnr_db"]
           for p in mech.trace_points(tiles, "mxfp4", adc_bits_range=(3, 4, 5))}
    assert pts[(3, 3)] < pts[(3, 4)] < pts[(3, 5)]
    assert pts[(1, 5)] < pts[(2, 5)] < pts[(3, 5)]


def test_operating_point_uses_flagged_fallback():
    tiles = mech.ensemble(0, tiles=8)
    for mode in ("mxfp4", "int4"):
        sel = mech.operating_point(tiles, mode)
        assert sel["magnitude_planes"] == 3
        assert sel["adc_bits"] in (4, 5, 6)
        if sel["in_window"]:
            assert 20.0 <= sel["sqnr_db"] <= 20.5
        else:
            assert sel["flagged"] is True
            assert sel["sqnr_db"] >= 20.0
            assert sel["deviation_db"] > 0.0


def test_matched_point_has_four_thirds_plane_ratio():
    tiles = mech.ensemble(0, tiles=8)
    mx = mech.operating_point(tiles, "mxfp4")
    it = mech.operating_point(tiles, "int4")
    assert mx["planes"] == 3 and it["planes"] == 4
    assert it["planes"] / mx["planes"] == pytest.approx(4.0 / 3.0)
    assert mx["adc_bits"] == it["adc_bits"]
    assert abs(mx["sqnr_db"] - it["sqnr_db"]) < 1.0


def test_operating_point_is_seed_deterministic():
    a = mech.operating_point(mech.ensemble(7, tiles=4), "mxfp4")
    b = mech.operating_point(mech.ensemble(7, tiles=4), "mxfp4")
    assert a == b


def test_chain_requests_fold_planes_into_mac_steps():
    cs = chains(_topo())
    mx = mech.chain_requests(cs, "mxfp4", 3, 5, NO_REFRESH)
    it = mech.chain_requests(cs, "int4", 3, 5, NO_REFRESH)
    assert len(mx) == len(it) == 3 * len(cs)
    for a, b in zip(mx, it):
        base = -(-a.cols // NO_REFRESH.mac_lanes)
        assert a.steps(NO_REFRESH) == base * 3
        assert b.steps(NO_REFRESH) == base * 4
        assert a.planes == 3 and b.planes == 4


def test_chain_trace_sa_ratio_is_four_thirds():
    cs = chains(_topo())
    mx = mech.evaluate_chain_trace(cs, "mxfp4", 3, 5, NO_REFRESH, CFG, units=1)
    it = mech.evaluate_chain_trace(cs, "int4", 3, 5, NO_REFRESH, CFG, units=1)
    assert it["sa_cycles"] / mx["sa_cycles"] == pytest.approx(4.0 / 3.0)
    assert mx["energy_pj"] > 0 and it["energy_pj"] > mx["energy_pj"]
    again = mech.evaluate_chain_trace(cs, "mxfp4", 3, 5, NO_REFRESH, CFG,
                                      units=1)
    assert again == mx


def test_adaptive_zero_epsilon_matches_full_planes():
    w, x = mech.tile_for(0, 0)
    for mode, qfun in (("mxfp4", quantize_mxfp4), ("int4", quantize_int4)):
        plan = mech.adaptive_plane_plan(w, x, mode, 0.0)
        assert plan["skipped_fraction"] == 0.0
        assert plan["adaptive_plane_passes"] == plan["fixed_plane_passes"]
        res = mech.adaptive_gemv_sqnr(w, x, mode, 0.0, 32)
        assert res["exact"] is True
        assert res["plane_passes"] == res["fixed_plane_passes"]


def test_plane_passes_are_monotone_in_epsilon():
    w, x = mech.tile_for(0, 0)
    for mode in ("mxfp4", "int4"):
        passes = [mech.adaptive_plane_plan(w, x, mode, e)["adaptive_plane_passes"]
                  for e in (0.0, 1.0, 2.0, 4.0)]
        assert passes == sorted(passes, reverse=True)


def test_adaptive_sqnr_is_monotone_in_epsilon():
    tiles = mech.ensemble(0, tiles=2, rows=64, cols=128)
    for mode in ("mxfp4", "int4"):
        pts = mech.adaptive_trace_points(tiles, mode, (0.0, 1.0, 2.0),
                                         adc_bits=5)
        sq = [p["sqnr_db"] for p in pts]
        assert sq[0] >= sq[1] >= sq[2]


def test_residual_bound_holds_per_group():
    rng = np.random.RandomState(5)
    for mode, qfun, tfun in (("mxfp4", quantize_mxfp4, truncate_mxfp4),
                             ("int4", quantize_int4, truncate_int4)):
        for trial in range(4):
            w = rng.randn(1, 32) * 0.1
            x = rng.randn(1, 32)
            w_deq, codes = qfun(w)
            x_deq, _ = qfun(x)
            full = tfun(codes, 3) @ x_deq[0]
            scale = float(codes["scales"][0, 0])
            x_abs = float(np.abs(x_deq[0]).sum())
            for planes in (2, 1):
                err = abs(float(tfun(codes, planes) @ x_deq[0] - full))
                bound = mech.residual_bound(mode, planes, scale, x_abs)
                assert err <= bound + 1e-12


def test_adaptive_skips_tiny_groups():
    w = np.zeros((2, 32))
    x = np.full(32, 1e-6)
    plan = mech.adaptive_plane_plan(w, x, "mxfp4", 1e-3)
    assert plan["skipped_fraction"] == 1.0
    assert plan["adaptive_plane_passes"] == 0
    assert plan["plane_pass_ratio"] is None
    res = mech.adaptive_gemv_sqnr(w, x, "mxfp4", 1e-3, 32)
    assert res["plane_passes"] == 0
    assert res["sqnr_db"] is None


def test_plane_weight_tables_are_intrinsic():
    assert mech.plane_weight("mxfp4", 2) == 2.0
    assert mech.plane_weight("mxfp4", 1) == 4.0
    assert mech.plane_weight("int4", 2) == 1.0
    assert mech.plane_weight("int4", 1) == 3.0
    with pytest.raises(ValueError):
        mech.plane_weight("mxfp4", 3)
    assert mech.max_code("mxfp4") == 6.0
    assert mech.max_code("int4") == 7.0
    with pytest.raises(ValueError):
        mech.max_code("fp8")


def test_unknown_mode_rejected():
    w, x = mech.tile_for(0, 0)
    with pytest.raises(ValueError):
        mech.trace_points([(w, x)], "fp8")
    with pytest.raises(ValueError):
        mech.adaptive_plane_plan(w, x, "fp8", 0.0)
