"""E2M1/E8M0 and INT4 bit-plane arithmetic + accuracy sweeps (Stage 2).

STATUS: SIMULATED. The SQNR is computed in float64 against each format's own
full-precision *dequantized* reference (the Stage 1 S3 reference). Bit-plane
truncation and ADC quantization are the accuracy knobs; the SA/noise physics
is not modeled.

Format assumptions (pre-registered in docs/STAGE2_PREREG.md and restated in
docs/PUD_SIM.md):

- MXFP4: sign + 3 magnitude bits per element (E2M1), one E8M0 scale per 32
  elements. The sign is applied by the sense-amp sign path and costs no extra
  MAC step.
- INT4: per-32-element group scale, two's-complement 4-bit codes. Bit-serial
  processing includes the sign plane, so full precision costs 4 MAC steps.
"""
from __future__ import annotations

from math import inf
from typing import Tuple

import numpy as np

E2M1_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
GROUP = 32


def quantize_mxfp4(x: np.ndarray,
                   group: int = GROUP) -> Tuple[np.ndarray, dict]:
    """Quantize the last axis in groups; return (dequantized, codes).

    Vectorized over all groups: the E8M0 scale is the largest power of two
    whose value times the max E2M1 code (6.0) still bounds the block maximum;
    codes are nearest E2M1 neighbors.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] % group:
        raise ValueError("last axis must be a multiple of %d" % group)
    flat = x.reshape(-1, x.shape[-1])
    sign = np.where(flat < 0, -1.0, 1.0)
    mag = np.abs(flat)
    blocks = mag.reshape(flat.shape[0], flat.shape[1] // group, group)
    maxabs = blocks.max(axis=-1)
    ratio = np.where(maxabs > 0, maxabs / 6.0, 1.0)
    scales = np.where(maxabs > 0, 2.0 ** np.floor(np.log2(ratio)), 1.0)
    scaled = blocks / scales[..., None]
    idx = np.abs(scaled[..., None] - E2M1_VALUES).argmin(axis=-1)
    mag_codes = idx.reshape(flat.shape)
    deq = _mxfp4_dequant(sign, mag_codes, scales, group)
    return deq.reshape(x.shape), {"sign": sign, "mag": mag_codes,
                                  "scales": scales}


def _mxfp4_dequant(sign: np.ndarray, mag_codes: np.ndarray,
                   scales: np.ndarray, group: int) -> np.ndarray:
    mag = E2M1_VALUES[mag_codes]
    scale_cols = np.repeat(scales, group, axis=1)
    return sign * mag * scale_cols


def quantize_int4(x: np.ndarray, group: int = GROUP) -> Tuple[np.ndarray, dict]:
    """INT4 with one scale per group; vectorized blockwise."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] % group:
        raise ValueError("last axis must be a multiple of %d" % group)
    flat = x.reshape(-1, x.shape[-1])
    blocks = flat.reshape(flat.shape[0], flat.shape[1] // group, group)
    maxabs = np.maximum(blocks.max(axis=-1), -blocks.min(axis=-1))
    scales = np.maximum(maxabs / 7.0, 1e-30)
    q = np.clip(np.round(blocks / scales[..., None]), -7, 7).astype(np.int64)
    q = q.reshape(flat.shape)
    deq = _int4_dequant(q, scales, group)
    return deq.reshape(x.shape), {"q": q, "scales": scales}


def _int4_dequant(q: np.ndarray, scales: np.ndarray, group: int) -> np.ndarray:
    return q * np.repeat(scales, group, axis=1)


def truncate_mxfp4(codes: dict, planes: int, group: int = GROUP) -> np.ndarray:
    """Keep the top ``planes`` of 3 magnitude code bits."""
    if not 0 <= planes <= 3:
        raise ValueError("mxfp4 planes must be in [0, 3]")
    mag = codes["mag"]
    mask = 0b111 if planes == 3 else ((0b111 << (3 - planes)) & 0b111
                                      if planes else 0)
    mag_t = mag & mask
    return _mxfp4_dequant(codes["sign"], mag_t, codes["scales"], group)


def truncate_int4(codes: dict, planes: int, group: int = GROUP) -> np.ndarray:
    """Keep the top ``planes`` of 3 magnitude bits (sign plane is separate)."""
    if not 0 <= planes <= 3:
        raise ValueError("int4 magnitude planes must be in [0, 3]")
    q = codes["q"]
    if planes < 3:
        step = 2 ** (3 - planes) if planes else 8
        q = np.sign(q) * (np.abs(q) // step) * step
    return _int4_dequant(q, codes["scales"], group)


def mac_planes(mode: str, magnitude_planes: int) -> int:
    """MAC steps per column block: INT4's sign plane is counted, MXFP4's is not."""
    if mode == "mxfp4":
        return 0 if magnitude_planes == 0 else magnitude_planes
    if mode == "int4":
        return 0 if magnitude_planes == 0 else magnitude_planes + 1
    raise ValueError("unknown mode %r" % (mode,))


def adc_quantize(y: np.ndarray, bits: int) -> np.ndarray:
    if bits >= 32:
        return y.copy()
    if bits < 1:
        raise ValueError("adc bits must be >= 1")
    levels = 1 << bits
    peak = float(np.abs(y).max())
    if peak == 0:
        return y.copy()
    step = 2.0 * peak / levels
    q = np.clip(np.round(y / step), -levels / 2, levels / 2 - 1)
    return q * step


def gemv_sqnr(w: np.ndarray, x: np.ndarray, mode: str,
              magnitude_planes: int, adc_bits: int,
              group: int = GROUP) -> dict:
    """SQNR of one quantized GEMV against its full dequantized reference."""
    w = np.atleast_2d(np.asarray(w, dtype=np.float64))
    x = np.asarray(x, dtype=np.float64).reshape(1, -1)
    qfun = quantize_mxfp4 if mode == "mxfp4" else quantize_int4
    w_deq, w_codes = qfun(w, group)
    x_deq, _ = qfun(x, group)
    if mode == "mxfp4":
        w_used = truncate_mxfp4(w_codes, magnitude_planes, group)
    else:
        w_used = truncate_int4(w_codes, magnitude_planes, group)
    ref = w_deq @ x_deq[0]
    y = w_used @ x_deq[0]
    y_adc = adc_quantize(y, adc_bits)
    err = y_adc - ref
    denom = float(np.sum(err ** 2))
    num = float(np.sum(ref ** 2))
    sqnr = inf if denom == 0 else 10.0 * np.log10(num / denom)
    peak = float(np.abs(ref).max()) or 1.0
    return {
        "mode": mode,
        "magnitude_planes": int(magnitude_planes),
        "planes": mac_planes(mode, magnitude_planes),
        "adc_bits": int(adc_bits),
        "sqnr_db": None if not np.isfinite(sqnr) else float(sqnr),
        "exact": denom == 0,
        "max_rel_err": float(np.abs(err).max() / peak),
        "signal_energy": num,
        "error_energy": denom,
    }


def select_operating_point(points, target_db: float = 20.0,
                           window: Tuple[float, float] = (20.0, 20.5)) -> dict:
    """Choose the minimum-cycle point whose SQNR is inside ``window``.

    ``points`` is an iterable of result dicts carrying ``planes``,
    ``adc_bits``, and ``sqnr_db`` (``None`` means exact). Cycles depend only
    on planes; ADC bits break ties toward lower energy. If the window is
    empty, the closest point at or above ``target_db`` is returned and
    flagged; if every point is below the target, the best such point is
    returned and flagged.
    """
    best_in_window = None
    closest_above = None
    best_below = None
    for res in points:
        sq = res["sqnr_db"]
        value = inf if sq is None else sq
        if window[0] <= value <= window[1]:
            if best_in_window is None or ((res["planes"], res["adc_bits"])
                                          < (best_in_window["planes"],
                                             best_in_window["adc_bits"])):
                best_in_window = res
        if value >= target_db:
            if closest_above is None or value < closest_above[0]:
                closest_above = (value, res)
        if best_below is None or value > best_below[0]:
            best_below = (value, res)
    if best_in_window is not None:
        out = dict(best_in_window)
        out["in_window"] = True
        out["flagged"] = False
        out["deviation_db"] = 0.0
        return out
    if closest_above is not None:
        out = dict(closest_above[1])
        out["in_window"] = False
        out["flagged"] = True
        out["deviation_db"] = (None if out["sqnr_db"] is None
                               else out["sqnr_db"] - target_db)
        return out
    out = dict(best_below[1])
    out["in_window"] = False
    out["flagged"] = True
    out["deviation_db"] = (None if out["sqnr_db"] is None
                           else out["sqnr_db"] - target_db)
    return out


def sweep_operating_point(w: np.ndarray, x: np.ndarray, mode: str,
                          target_db: float = 20.0,
                          window: Tuple[float, float] = (20.0, 20.5),
                          adc_bits_range=range(2, 17),
                          group: int = GROUP) -> dict:
    """Minimum-cycle single-GEMV point landing in [target, target+0.5] dB."""
    points = []
    for mag_planes in (3, 2, 1):
        for adc_bits in adc_bits_range:
            points.append(gemv_sqnr(w, x, mode, mag_planes, adc_bits, group))
    return select_operating_point(points, target_db, window)


def tile(seed: int, rows: int = 64, cols: int = 256,
         scale: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    w = rng.randn(rows, cols).astype(np.float64) * scale
    x = rng.randn(cols).astype(np.float64)
    return w, x


__all__ = ["E2M1_VALUES", "GROUP", "quantize_mxfp4", "quantize_int4",
           "truncate_mxfp4", "truncate_int4", "mac_planes", "adc_quantize",
           "gemv_sqnr", "select_operating_point", "sweep_operating_point",
           "tile"]
