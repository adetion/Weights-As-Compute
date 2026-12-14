import numpy as np
import pytest

from sdq.pud.bitplane import (E2M1_VALUES, adc_quantize, gemv_sqnr, mac_planes,
                              quantize_int4, quantize_mxfp4,
                              select_operating_point, sweep_operating_point,
                              tile, truncate_int4, truncate_mxfp4)


def _slow_mxfp4(x, group=32):
    """Unvectorized reference: one block at a time, documented semantics."""
    x = np.asarray(x, dtype=np.float64)
    flat = x.reshape(-1, x.shape[-1])
    sign = np.where(flat < 0, -1.0, 1.0)
    mag = np.abs(flat)
    nblk = flat.shape[1] // group
    scales = np.empty((flat.shape[0], nblk))
    codes = np.empty(flat.shape, dtype=np.int64)
    for r in range(flat.shape[0]):
        for g in range(nblk):
            blk = mag[r, g * group:(g + 1) * group]
            top = float(blk.max())
            s = 1.0 if top <= 0 else 2.0 ** np.floor(np.log2(top / 6.0))
            scales[r, g] = s
            codes[r, g * group:(g + 1) * group] = np.abs(
                (blk / s)[:, None] - E2M1_VALUES[None, :]).argmin(axis=-1)
    deq = sign * E2M1_VALUES[codes] * np.repeat(scales, group, axis=1)
    return deq.reshape(x.shape), codes.reshape(x.shape), scales


def _slow_int4(x, group=32):
    x = np.asarray(x, dtype=np.float64)
    flat = x.reshape(-1, x.shape[-1])
    nblk = flat.shape[1] // group
    scales = np.empty((flat.shape[0], nblk))
    q = np.empty(flat.shape, dtype=np.int64)
    for r in range(flat.shape[0]):
        for g in range(nblk):
            blk = flat[r, g * group:(g + 1) * group]
            s = max(float(np.abs(blk).max()) / 7.0, 1e-30)
            scales[r, g] = s
            q[r, g * group:(g + 1) * group] = np.clip(
                np.round(blk / s), -7, 7).astype(np.int64)
    return q, scales


def test_mxfp4_matches_scalar_reference():
    rng = np.random.RandomState(0)
    x = rng.randn(3, 64) * 0.1
    deq, codes = quantize_mxfp4(x)
    ref_deq, ref_codes, ref_scales = _slow_mxfp4(x)
    assert np.array_equal(codes["mag"], ref_codes)
    assert np.allclose(codes["scales"], ref_scales)
    assert np.allclose(deq, ref_deq)


def test_int4_matches_scalar_reference():
    rng = np.random.RandomState(1)
    x = rng.randn(4, 96) * 0.2
    deq, codes = quantize_int4(x)
    ref_q, ref_scales = _slow_int4(x)
    assert np.array_equal(codes["q"], ref_q)
    assert np.allclose(codes["scales"], ref_scales)
    assert np.allclose(deq, codes["q"] * np.repeat(codes["scales"], 32, axis=1))


def test_mxfp4_scale_is_power_of_two_and_covers_block():
    rng = np.random.RandomState(2)
    x = rng.randn(2, 64) * 0.3
    deq, codes = quantize_mxfp4(x)
    ratios = codes["scales"] / 2.0 ** np.round(np.log2(codes["scales"]))
    assert np.allclose(ratios, 1.0)
    blocks = deq.reshape(2, 2, 32)
    maxes = np.abs(blocks).max(axis=-1)
    assert np.all(maxes <= codes["scales"] * 6.0 + 1e-12)


def test_mxfp4_codebook_round_trip_is_exact():
    s = 0.25
    block = s * np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] * 4,
                         dtype=np.float64)
    x = np.vstack([block, -block])
    deq, _ = quantize_mxfp4(x)
    assert np.allclose(deq, x)


def test_int4_round_trip_is_exact():
    s = 0.125
    q = np.array([-7, -4, -1, 0, 1, 3, 7, 6] * 4, dtype=np.float64)
    x = (s * q).reshape(1, -1)
    deq, _ = quantize_int4(x)
    assert np.allclose(deq, x)


def test_truncation_is_monotone():
    rng = np.random.RandomState(3)
    w = rng.randn(8, 64) * 0.1
    for qfun, tfun in ((quantize_mxfp4, truncate_mxfp4),
                       (quantize_int4, truncate_int4)):
        deq, codes = qfun(w)
        errs = [np.sum((tfun(codes, p) - deq) ** 2) for p in (3, 2, 1)]
        assert errs[0] == pytest.approx(0.0)
        assert errs[2] >= errs[1] >= errs[0]


def test_mac_planes_counts_int4_sign_plane():
    assert [mac_planes("mxfp4", p) for p in (3, 2, 1, 0)] == [3, 2, 1, 0]
    assert [mac_planes("int4", p) for p in (3, 2, 1, 0)] == [4, 3, 2, 0]
    with pytest.raises(ValueError):
        mac_planes("fp8", 3)


def test_adc_quantize_edge_cases():
    y = np.array([0.3, -0.2, 0.1])
    assert np.array_equal(adc_quantize(y, 32), y)
    assert np.array_equal(adc_quantize(np.zeros(3), 4), np.zeros(3))
    with pytest.raises(ValueError):
        adc_quantize(y, 0)


def test_gemv_is_exact_at_full_planes_without_adc():
    w, x = tile(0)
    for mode in ("mxfp4", "int4"):
        res = gemv_sqnr(w, x, mode, 3, 32)
        assert res["exact"] is True
        assert res["sqnr_db"] is None
        assert res["error_energy"] == 0.0
        assert res["signal_energy"] > 0.0


def test_adc_bits_improve_sqnr_monotonically():
    w, x = tile(1)
    sq = [gemv_sqnr(w, x, "mxfp4", 3, b)["sqnr_db"] for b in (3, 4, 5, 6)]
    assert all(a < b for a, b in zip(sq, sq[1:]))


def test_plane_truncation_lowers_sqnr():
    w, x = tile(2)
    sq = [gemv_sqnr(w, x, "int4", p, 16)["sqnr_db"] for p in (3, 2, 1)]
    assert sq[0] > sq[1] > sq[2]


def _point(planes, bits, sqnr):
    return {"planes": planes, "adc_bits": bits, "sqnr_db": sqnr}


def test_select_operating_point_minimizes_planes_then_bits():
    pts = [_point(4, 4, 20.2), _point(3, 8, 21.0), _point(3, 5, 20.1),
           _point(2, 6, 20.3)]
    sel = select_operating_point(pts)
    assert (sel["planes"], sel["adc_bits"]) == (2, 6)
    assert sel["in_window"] and not sel["flagged"]


def test_select_operating_point_tie_breaks_on_adc_bits():
    pts = [_point(3, 6, 20.2), _point(3, 5, 20.1)]
    sel = select_operating_point(pts)
    assert (sel["planes"], sel["adc_bits"]) == (3, 5)


def test_select_operating_point_falls_back_above_window():
    pts = [_point(3, 4, 19.0), _point(3, 5, 25.0), _point(3, 6, 31.0)]
    sel = select_operating_point(pts)
    assert sel["in_window"] is False and sel["flagged"] is True
    assert sel["sqnr_db"] == 25.0
    assert sel["deviation_db"] == pytest.approx(5.0)


def test_select_operating_point_reports_best_below():
    pts = [_point(3, 3, 13.0), _point(3, 4, 19.0)]
    sel = select_operating_point(pts)
    assert sel["flagged"] is True
    assert sel["sqnr_db"] == 19.0
    assert sel["deviation_db"] == pytest.approx(-1.0)


def test_select_operating_point_handles_exact_point():
    sel = select_operating_point([_point(3, 32, None)])
    assert sel["flagged"] is True
    assert sel["sqnr_db"] is None
    assert sel["deviation_db"] is None


def test_sweep_operating_point_is_deterministic():
    w, x = tile(4)
    a = sweep_operating_point(w, x, "mxfp4")
    b = sweep_operating_point(w, x, "mxfp4")
    assert a == b
    for key in ("mode", "magnitude_planes", "planes", "adc_bits", "sqnr_db",
                "in_window", "flagged", "deviation_db"):
        assert key in a


def test_tile_is_seeded():
    a = tile(5)
    b = tile(5)
    c = tile(6)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])


def test_invalid_shapes_and_planes_rejected():
    with pytest.raises(ValueError):
        quantize_mxfp4(np.zeros((1, 33)))
    with pytest.raises(ValueError):
        quantize_int4(np.zeros((1, 33)))
    _, codes = quantize_mxfp4(np.zeros((1, 32)))
    with pytest.raises(ValueError):
        truncate_mxfp4(codes, 4)
    _, qcodes = quantize_int4(np.zeros((1, 32)))
    with pytest.raises(ValueError):
        truncate_int4(qcodes, 4)
