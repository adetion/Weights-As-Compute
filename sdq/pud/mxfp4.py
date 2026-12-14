"""MXFP4-native PUD GEMV dataflow (model-only digital reference).

The PAGE paper evaluates INT4/INT8 dense GEMV. This module models the digital
*reference* of an MXFP4 variant (E2M1 weights, one E8M0 scale per 32 elements):
accumulate each group, then fold the per-group scales. It checks that the
arithmetic a PUD MXFP4 datapath must perform is numerically sound and reports
its storage overhead. It does not model sense amplifiers and makes no
silicon claim.
"""
from __future__ import annotations

from math import log10

import numpy as np

from ..store.dequant import E2M1_TABLE, e8m0_to_float, unpack_fp4


def _check(packed: np.ndarray, scales: np.ndarray, x: np.ndarray,
           group: int) -> dict:
    x = np.ascontiguousarray(x, dtype=np.float64).reshape(-1)
    if x.size == 0:
        raise ValueError("activation vector must be non-empty")
    if group <= 0 or group % 2 != 0:
        raise ValueError("group must be a positive even integer")
    codes = unpack_fp4(packed)
    n = codes.size
    cols = x.size
    if n % cols != 0:
        raise ValueError("packed weights do not form whole rows of the activation")
    if cols % group != 0:
        raise ValueError("columns must be a multiple of the group size")
    sf = e8m0_to_float(scales)
    if sf.size * group != n:
        raise ValueError("scale count does not cover elements")
    if np.any(np.isnan(sf)):
        raise ValueError("E8M0 scale byte 255 encodes NaN")
    return {"x": x, "codes": codes, "rows": n // cols, "cols": cols,
            "scales": sf.astype(np.float64), "groups_per_row": cols // group}


def group_scale_gemv(packed: np.ndarray, scales: np.ndarray,
                     x: np.ndarray, group: int = 32) -> np.ndarray:
    """Grouped accumulation: dot inside each group, then scale and fold."""
    ctx = _check(packed, scales, x, group)
    rows, cols = ctx["rows"], ctx["cols"]
    gpr = ctx["groups_per_row"]
    w = E2M1_TABLE[ctx["codes"]].astype(np.float64).reshape(rows, gpr, group)
    xg = ctx["x"].reshape(1, gpr, group)
    partial = (w * xg).sum(axis=2)
    return (partial * ctx["scales"].reshape(rows, gpr)).sum(axis=1)


def reference_gemv(packed: np.ndarray, scales: np.ndarray,
                   x: np.ndarray, group: int = 32) -> np.ndarray:
    """Dequantize to float64, then a plain matrix-vector product."""
    ctx = _check(packed, scales, x, group)
    rows, cols = ctx["rows"], ctx["cols"]
    w = (E2M1_TABLE[ctx["codes"]].astype(np.float64)
         * np.repeat(ctx["scales"], group)).reshape(rows, cols)
    return w @ ctx["x"]


def report(packed: np.ndarray, scales: np.ndarray, x: np.ndarray,
           group: int = 32) -> dict:
    ctx = _check(packed, scales, x, group)
    got = group_scale_gemv(packed, scales, x, group)
    ref = reference_gemv(packed, scales, x, group)
    diff = np.abs(got - ref)
    denom = np.maximum(np.abs(ref), 1e-12)
    signal = float(np.sum(ref * ref))
    error = float(np.sum((got - ref) ** 2))
    sqnr = float("inf") if error == 0.0 else 10.0 * log10(signal / error)
    elements = int(ctx["codes"].size)
    return {
        "numerics": "digital_reference",
        "group": group,
        "rows": int(ctx["rows"]),
        "cols": int(ctx["cols"]),
        "elements": elements,
        "weight_bytes": int(packed.size + scales.size),
        "bytes_per_element": (packed.size + scales.size) / elements,
        "host_weight_bytes": 0,
        "max_abs_err": float(diff.max()) if diff.size else 0.0,
        "max_rel_err": float((diff / denom).max()) if diff.size else 0.0,
        "sqnr_db": sqnr,
    }


__all__ = ["group_scale_gemv", "reference_gemv", "report"]
