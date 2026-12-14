"""MXFP4 group-scale dataflow: correctness against the dequant reference."""
import numpy as np
import pytest

from sdq.pud.mxfp4 import group_scale_gemv, reference_gemv, report
from sdq.store.dequant import (dequant_mxfp4, encode_mxfp4, pack_fp4,
                               unpack_fp4)


def _quantized(rows, cols, seed=0, group=32):
    rng = np.random.RandomState(seed)
    w = rng.randn(rows, cols).astype(np.float32) * 0.1
    packed, scales = encode_mxfp4(w.reshape(-1), group_size=group)
    assert packed.size == rows * cols // 2
    assert scales.size == rows * cols // group
    x = rng.randn(cols).astype(np.float32)
    return w, packed, scales, x


def test_group_scale_matches_dequant_reference():
    rows, cols = 4, 64
    w, packed, scales, x = _quantized(rows, cols, seed=3)
    ref = dequant_mxfp4(packed, scales, (rows, cols)).astype(np.float64) @ x
    got = reference_gemv(packed, scales, x)
    np.testing.assert_allclose(got, ref, rtol=0, atol=0)

    folded = group_scale_gemv(packed, scales, x)
    np.testing.assert_allclose(folded, ref, rtol=1e-12, atol=1e-12)


def test_report_quality_and_storage():
    rows, cols = 8, 128
    w, packed, scales, x = _quantized(rows, cols, seed=11)
    r = report(packed, scales, x)
    assert r["numerics"] == "digital_reference"
    assert r["rows"] == rows and r["cols"] == cols and r["group"] == 32
    assert r["max_rel_err"] <= 1e-10
    assert r["sqnr_db"] >= 20.0
    assert r["bytes_per_element"] == pytest.approx(0.53125)
    assert r["host_weight_bytes"] == 0


def test_scale_folding_is_associative_for_unit_scales():
    """With E8M0 scale 1 everywhere the folded sum is a plain dot product."""
    rows, cols = 2, 64
    rng = np.random.RandomState(5)
    codes = rng.randint(0, 16, size=rows * cols).astype(np.uint8)
    packed = pack_fp4(codes)
    scales = np.full(rows * cols // 32, 127, dtype=np.uint8)
    x = rng.randn(cols)
    w = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])[codes]
    expected = w.reshape(rows, cols) @ x
    np.testing.assert_allclose(group_scale_gemv(packed, scales, x), expected,
                               rtol=1e-12, atol=1e-12)


def test_rejects_odd_shapes_and_bad_scales():
    rows, cols = 2, 48  # not a multiple of 32
    _, packed, scales, x = _quantized(rows, 64, seed=1)
    with pytest.raises(ValueError):
        group_scale_gemv(packed, scales, x[:48])
    with pytest.raises(ValueError):
        group_scale_gemv(packed, scales, x, group=63)
    with pytest.raises(ValueError):
        group_scale_gemv(packed, scales[:-1], x)
    with pytest.raises(ValueError):
        group_scale_gemv(packed, scales, x[:-1])
    nan_scales = scales.copy()
    nan_scales[0] = 255
    with pytest.raises(ValueError):
        group_scale_gemv(packed, nan_scales, x)


def test_unpack_roundtrip_sanity():
    codes = np.arange(16, dtype=np.uint8)
    np.testing.assert_array_equal(unpack_fp4(pack_fp4(codes)), codes)
